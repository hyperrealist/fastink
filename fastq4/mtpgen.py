"""Exact MTP decode for Qwen4 with an acceptance-driven switch to plain decode (fastq4).

Pieces (bench/2026-12-09-q4-mtpr2, R2b and R3):
- prefill: stock mlx-vlm (stream_generate with max_tokens = 0, so it stops after the prompt's last step) through
  fastq4's installs; the MTP head (models/qwen4-mtp) takes the target's mixer inputs chunk by chunk as the prompt
  goes through (R3's CapMixer prefill mode). Its first token is the argmax of the logprobs, as stock greedy takes it.
- MTP mode: R2b/R3's pipelined exact k = 1 rounds. The verify [t, d] is T = 2 rows equal to one-token steps
  (fastq4/verify.py), rolled back to its mid row on a reject; the head step is branch-agnostic T = 2; the inputs
  that depend on tokens not yet known come through gates (fastq4/mtploop.py); the verify is committed in layer
  chunks. The head's draft is the argmax over lm_head rows < 131,072 plus the 33 added tokens (R3 "allow": the same
  drafts as the full lm_head, checked bit for bit by selftest()).
- plain mode: one-token gated steps (mtploop gates with one row), pipelined one step ahead as fastq4/generate.py's
  gated decode is. Every CATCHUP plain tokens the head takes their mixer inputs in one asynchronous forward, so it
  stays current and its drafts give a per-position acceptance estimate while MTP is off.
- switch (policy "switch"): the last WINDOW outcomes (MTP rounds: accepted or not; plain mode: the head's draft for
  each position equal to the token or not). With a full window MTP goes off below THETA_OFF (decided at a round's
  start) and back on above THETA_ON (decided before the next plain step is built). Policy "flip" switches every
  FLIP tokens (an exactness test of the transitions), "mtp" never switches, "plain" never uses the head.

Exactness: every emitted token and its logprob row equal stock one-token greedy decode (mlx-vlm 0.8.3, bf16 KV) in
every mode and across switches. The drafts change only the speed.

End state: the cache holds prompt + tokens[:-1] (the last emitted token is not fed), PLE slot 3 holds the last two
fed tokens, and the head cache holds the head entries q < head_next (entry q pairs token q + 1 with the target's mixer
input at q; head_next = the cache offset when flush_head). The caller passes a fresh cache and head cache today
(multi-turn reuse comes with the server). generate() = prefill() then decode(); fork() keeps the prefilled caches
(verify.snapshot) and rewind() restores them, so several decodes can start from one prefill (benches at long context).

usage (after the installs, in this order: enginex, kvprealloc, embedhost (+ evict), pfsched, idxtail, verify, mtp,
mtploop; then the head: load_drafter(HEAD, kind="mtp"), head.bind(model)):
    g = mtpgen.MTPGen(model, proc, ctl, emb, head)
    assert all(g.selftest().values())
    kvprealloc.plan(len(ids) + max_tokens + 64, first=49152); cache = make_prompt_cache(lm); hc = head.make_cache()
    r = g.generate(ids, cache, hc, max_tokens=512, policy="switch")   # r["tokens"], r["stats"]
    # or: pre = g.fork(g.prefill(ids, cache, hc)); r1 = g.decode(pre, 512, "mtp"); g.rewind(pre); r2 = g.decode(pre, ...)
"""
import hashlib
import time
from collections import deque

import mlx.core as mx
import numpy as np
from mlx_vlm.generate.common import wired_limit
from mlx_vlm.generate.dispatch import stream_generate
from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.speculative.common import generation_stream

from . import fused, idxtail, mtp, mtploop, verify
from . import prefill as fpre
from .gate import Gate

ADDED = tuple(range(248044, 248077))   # the added tokens (special and chat tokens)
CUT = 131072                             # draft rows: ids < CUT plus ADDED
EOS = (248046, 248044)
POLICIES = ("mtp", "switch", "plain", "flip")
WINDOW, THETA_OFF, THETA_ON, CATCHUP, FLIP = 32, 0.70, 0.80, 16, 8
CHUNKS = (8, 20)                         # the verify's commit chunks (layer boundaries)
EARLY = False                            # early verify (bench/2026-12-11-q4-mtphost): see MTPGen.decode
PREBUILD = False                         # prebuilt reject verify (bench/2026-12-11-q4-mtphost): see MTPGen.decode


def _logprobs(lg):
    return lg - mx.logsumexp(lg, axis=-1, keepdims=True)


def _u16(a):
    return a.view(mx.uint16) if a.dtype == mx.bfloat16 else a


def row_hashes(lpu):
    """sha256[:16] of each logprob row's bytes (the same as hashing stock's per-token logprobs array)."""
    a = np.array(lpu)
    a = a.reshape(-1, a.shape[-1])
    return [hashlib.sha256(a[i].tobytes()).hexdigest()[:16] for i in range(a.shape[0])]


def _status(a, what):
    s = int(a.item())
    if s == 0:
        raise RuntimeError(f"gate timed out: {what} (its rows were wrong)")
    return s - 1


def _bits_eq(a, b):
    if a.dtype == mx.bfloat16:
        a, b = a.view(mx.uint16), b.view(mx.uint16)
    return bool(mx.all(a == b).item())


class MTPGen:
    def __init__(self, model, proc, ctl, emb, head, *, chunks=CHUNKS, window=WINDOW, theta_off=THETA_OFF,
                 theta_on=THETA_ON, catchup=CATCHUP, flip=FLIP, eos=EOS):
        self.model, self.proc, self.ctl, self.emb, self.head = model, proc, ctl, emb, head
        self.lm = lm = model.language_model
        self.NL = len(lm.model.layers)
        ple = [i for i, l in enumerate(lm.model.layers) if "ple" in l]
        if len(ple) != 1:
            raise RuntimeError(f"expected one PLE layer, found {ple}")
        self.PLE = ple[0]
        self.chunks = list(chunks)
        self.W, self.theta_off, self.theta_on, self.C, self.F = window, theta_off, theta_on, catchup, flip
        self.eos = frozenset(eos)
        lmh = lm.lm_head
        if getattr(lmh, "biases", None) is None:
            raise RuntimeError("the allow-row head expects an affine-quantized lm_head")
        self._HQ = dict(group_size=lmh.group_size, bits=lmh.bits, mode=getattr(lmh, "mode", "affine"))
        self._ADD = mx.array(ADDED, dtype=mx.uint32)
        self._HS = (lmh.weight[:CUT], lmh.scales[:CUT], lmh.biases[:CUT])
        self._HA = tuple(mx.take(a, self._ADD, axis=0) for a in (lmh.weight, lmh.scales, lmh.biases))
        mx.eval(self._HS, self._HA)
        tbl = emb._fq_table
        self.eg, self.ng = mtploop.EmbedRowsGate(tbl, 2), mtploop.RowsGate(32)    # verify rows
        # early verify (self.early): the next verify's first chunk is committed before the current verify's tokens
        # are known, so two verifies' gates can be pending at once; with early on, builds alternate two gate sets
        self.vgs = [(self.eg, self.ng), (mtploop.EmbedRowsGate(tbl, 2), mtploop.RowsGate(32))]
        self._vi = 0
        self.early = EARLY
        # prebuilt reject verify (self.prebuild): the reject branch's verify is built before the tokens are known,
        # next to the accept branch's; only one of the two is committed (not with early: one gate set is enough)
        self.prebuild = PREBUILD
        self.hg = mtploop.EmbedRowsGate(tbl, 2)                                   # head step rows
        self.eg1, self.ng1 = mtploop.EmbedRowsGate(tbl, 1), mtploop.RowsGate(16)  # plain step rows
        self.D2 = mx.array([[0, 0]], dtype=mx.int32)
        self.D1 = mx.array([[0]], dtype=mx.int32)
        self.CAP = {"mode": None}
        self._patch_mixer()

    # ---- the target's mixer input (the head's hidden input) --------------------------------------------------------
    def _patch_mixer(self):
        obj = self.lm.model.hyper_connection_mixer
        if getattr(type(obj), "_fq_mtpgen", False):
            raise RuntimeError("fastq4.mtpgen: the mixer is already patched (one MTPGen per model)")
        gen = self
        C = self.CAP

        class CapMixer(type(obj)):
            _fq_mtpgen = True

            def __call__(self, h):
                m = C["mode"]
                if m is None or h.ndim != 3 or h.shape[0] != 1:
                    return super().__call__(h)
                if m == "fwd":
                    C["h"] = h
                    return super().__call__(h)
                # "prefill": head chunks as the prompt goes through; the prompt's last one-token step is kept
                if h.shape[1] == 1 and C["pos"] >= len(C["ids"]) - 1:
                    o = super().__call__(h)
                    C["H1"].append(h)
                    return o
                mx.eval(h)
                o = super().__call__(h)
                gen._head_chunk(h)
                return o

        obj.__class__ = CapMixer

    def _head_chunk(self, h):
        C = self.CAP
        T = h.shape[1]
        s = C["pos"]
        e = s + T - 1
        ids = C["ids"]
        if s == 0:
            t_ids, hid, p = ids[1:e + 1], h[:, :-1], 0
        elif T == 1:
            t_ids, hid, p = ids[s:s + 1], C["carry"], s - 1
        else:
            t_ids, hid, p = ids[s:e + 1], mx.concatenate([C["carry"], h[:, :-1]], axis=1), s - 1
        if t_ids:
            self.head._next_position = int(p)
            self.head._forward_hidden(self.embed(t_ids), hid, mx.array([t_ids], dtype=mx.int32), C["hc"])
            mx.eval([c.state for c in C["hc"]])
        fused._pending[0] = None
        C["carry"] = h[:, -1:]
        C["pos"] = e + 1

    # ---- helpers -----------------------------------------------------------------------------------------------------
    def embed(self, ids):
        return self.emb._deq(*self.emb._fq_table.rows(np.asarray([ids], dtype=np.int64)))

    def ng_ids(self, h0, h1, u, v):
        return self.ctl.host.ids_decode(h0, h1, u) + self.ctl.host.ids_decode(h1, u, v)

    def head_draft(self, h):
        """h (1, T, D) -> (T,) drafts: the argmax over ids < CUT plus the added tokens."""
        w, sc, bi = self._HS
        lg = mx.concatenate([mx.quantized_matmul(h, w, sc, bi, transpose=True, **self._HQ),
                             mx.quantized_matmul(h, *self._HA, transpose=True, **self._HQ)], axis=-1)[0]
        i = mx.argmax(lg, axis=-1)
        return mx.where(i < CUT, i, mx.take(self._ADD, mx.clip(i - CUT, 0, len(ADDED) - 1)))

    def selftest(self):
        """The draft rows equal the full lm_head's bit for bit; the gates' rows equal the host lookups.
        Keys ending in _info are informational; ok(res) checks the others."""
        lmh = self.lm.lm_head
        res = {}
        for T in (1, 2, 16):
            h = (mx.random.normal((1, T, lmh.weight.shape[1] * 32 // lmh.bits)) * 2).astype(mx.bfloat16)
            full = lmh(h)
            a = mx.quantized_matmul(h, *self._HS, transpose=True, **self._HQ)
            b = mx.quantized_matmul(h, *self._HA, transpose=True, **self._HQ)
            # T <= 2 (the rounds' drafts) must match; T = 16 (catch-up, the estimate only) is reported: another
            # matmul kernel serves 16 rows, and its sums need not match the full lm_head's bit for bit
            res[f"head_rows_T{T}" + ("_info" if T > 2 else "")] = \
                _bits_eq(a, full[..., :CUT]) and _bits_eq(b, mx.take(full, self._ADD, axis=-1))
        for name, g, toks in (("verify_embed", self.eg, [1234, 248045]), ("head_embed", self.hg, [77, 248044]),
                              ("plain_embed", self.eg1, [4321]), ("verify_embed_b", self.vgs[1][0], [99, 248076])):
            s = Gate.claim()
            g.fill(s, toks)
            g.publish(s)
            p, sc, bi, st = g.lookup(s)
            a = self.emb._deq(p, sc, bi)
            mx.eval(a, st)
            res[name] = _bits_eq(a, self.embed(toks)) and int(st.item()) > 0
        for name, g, ids in (("verify_ngram", self.ng, self.ng_ids(11, 12, 13, 14)),
                             ("plain_ngram", self.ng1, self.ctl.host.ids_decode(11, 12, 13)),
                             ("verify_ngram_b", self.vgs[1][1], self.ng_ids(21, 22, 23, 24))):
            s = Gate.claim()
            host = np.zeros((g.R, 20), np.uint32)
            self.ctl.reader.read(ids, host)
            self.ctl.reader.read(ids, g.slot(s))
            g.publish(s)
            vals, st = g.lookup(s)
            ref = mx.dequantize(mx.array(host[:, :16]), mx.view(mx.array(host[:, 16:18]), mx.bfloat16),
                                mx.view(mx.array(host[:, 18:20]), mx.bfloat16), group_size=32, bits=4)
            mx.eval(vals, st, ref)
            res[name] = _bits_eq(vals, ref) and int(st.item()) > 0
        # the early path's host pieces (CPU only): fill_row row by row equals fill, two 16-row reads equal one 32-row
        g = self.vgs[1][0]
        s = Gate.claim()
        g.fill(s, [31337, 248050])
        a = g.slot(s).copy()
        g.slot(s)[:] = 0
        g.fill_row(s, 0, 31337)
        g.fill_row(s, 1, 248050)
        res["fill_row"] = bool(np.array_equal(a, g.slot(s)))
        g.slot(s)[:] = 0
        host = self.ctl.host
        one = np.zeros((32, 20), np.uint32)
        two = np.zeros((32, 20), np.uint32)
        self.ctl.reader.read(self.ng_ids(41, 42, 43, 44), one)
        self.ctl.reader.read(host.ids_decode(41, 42, 43), two[:16])
        self.ctl.reader.read(host.ids_decode(42, 43, 44), two[16:])
        res["split_read"] = bool(np.array_equal(one, two)) and bool(one.any())
        return res

    @staticmethod
    def ok(res):
        return all(v for k, v in res.items() if not k.endswith("_info"))

    # ---- graph builders (not committed) ------------------------------------------------------------------------------
    def build_verify(self, cache, P_, after=None):
        """Verify [u, v] at P_ with gated rows (u, v not known yet), mid capture and a per-layer record.
        after: arrays the verify must run after (a released early chunk, whose in-place writes no graph orders)."""
        off = verify.offset_of(cache)
        if off != P_:
            raise RuntimeError(f"verify built at offset {off}, expected {P_}")
        gi = 0
        if self.early:
            self._vi ^= 1
            gi = self._vi
        eg, ng = self.vgs[gi]
        es, gs = Gate.claim(), Gate.claim()
        rec = []
        C = self.CAP
        C["mode"] = "fwd"
        try:
            with mx.stream(generation_stream):
                with verify.rows(2), mtp.capture() as cp, mtploop.gated(eg, es, ng, gs, 2, after) as st, \
                        mtploop.record(rec):
                    o = self.lm(self.D2, cache=cache, logits_to_keep=2)
                lp = _logprobs(o.logits[0])
                y = mx.argmax(lp, axis=-1)
                lpu = _u16(lp)
            est, nst = st["emb_status"], st["ng_status"]
        finally:
            C["mode"] = None
            fpre._S.set_cfg(False)
            fused._pending[0] = None
        H = C.pop("h")
        if len(rec) != self.NL:
            raise RuntimeError(f"recorded {len(rec)} layers, expected {self.NL}")
        return {"kind": "v", "P": P_, "es": es, "gs": gs, "gi": gi, "ch": mtploop.chunks(rec, self.chunks), "cp": cp,
                "H": H, "lpu": lpu, "y": y, "est": est, "nst": nst, "mids": cp.mids(cache, 0), "fb": cp.gdn_fallbacks}

    def build_plain(self, cache, P_):
        """One-token step at P_ with gated rows (its token not known yet)."""
        off = verify.offset_of(cache)
        if off != P_:
            raise RuntimeError(f"plain step built at offset {off}, expected {P_}")
        es, gs = Gate.claim(), Gate.claim()
        C = self.CAP
        C["mode"] = "fwd"
        try:
            with mx.stream(generation_stream):
                with mtploop.gated(self.eg1, es, self.ng1, gs, 1) as st:
                    o = self.lm(self.D1, cache=cache, logits_to_keep=1)
                lp = _logprobs(o.logits[0])
                y = mx.argmax(lp, axis=-1)
                lpu = _u16(lp)
            est, nst = st["emb_status"], st["ng_status"]
        finally:
            C["mode"] = None
            fpre._S.set_cfg(False)
            fused._pending[0] = None
        return {"kind": "p", "P": P_, "es": es, "gs": gs, "H": C.pop("h"), "lpu": lpu, "y": y, "est": est,
                "nst": nst}

    def build_head(self, H, P_, hc):
        """The branch-agnostic T = 2 head step on the verify's mixer inputs H; its two embedding rows are gated."""
        hs = Gate.claim()
        self.head._next_position = int(P_)
        with mx.stream(generation_stream):
            with verify.rows(2), mtp.capture() as hcp:
                p, sc, bi, hst = self.hg.lookup(hs)
                lh, _ = self.head._forward_hidden(self.emb._deq(p, sc, bi), H, self.D2, hc)
            dd = self.head_draft(lh[:, -2:, :])
        fused._pending[0] = None
        return {"hs": hs, "dd": dd, "hst": hst, "cp": hcp, "hm": hcp.mids(hc, 0)}

    def head_entries(self, toks, hid, q0, hc, sync):
        """Head entries q0.. (toks[i] with hid[:, i]) in one forward -> (T,) drafts (row i drafts token q0 + i + 2)."""
        self.head._next_position = int(q0)
        with mx.stream(generation_stream):
            lh, _ = self.head._forward_hidden(self.embed(toks), hid, mx.array([toks], dtype=mx.int32), hc)
            dr = self.head_draft(lh)
        fused._pending[0] = None
        fpre._S.set_cfg(False)
        (mx.eval if sync else mx.async_eval)(dr, [c.state for c in hc])
        return dr

    # ---- commits -----------------------------------------------------------------------------------------------------
    @staticmethod
    def commit_first(v):
        mx.async_eval(v["ch"][0], v["est"])

    @staticmethod
    def commit_rest(v):
        for c in v["ch"][1:]:
            mx.async_eval(c)
        mx.async_eval(v["y"], v["lpu"], v["H"], v["cp"].arrays(), v["nst"])
        v["ch"] = None

    @staticmethod
    def commit_plain(v):
        mx.async_eval(v["y"], v["lpu"], v["H"], v["est"], v["nst"])

    def publish_verify(self, v, seq, u, d):
        P_ = v["P"]
        eg, ng = self.vgs[v["gi"]]
        eg.fill(v["es"], [u, d])
        eg.publish(v["es"])
        self.ctl.reader.read(self.ng_ids(seq[P_ - 2], seq[P_ - 1], u, d), ng.slot(v["gs"]))
        ng.publish(v["gs"])

    def publish_split(self, v, seq, u, dd):
        """An early verify's rows, split (bench/2026-12-11-q4-mtphost F3): row u and its 16 n-gram rows while the
        head runs, then the head's draft dB (dd's second row), its row, the embedding publish (the chunk runs layer
        0) and its 16 n-gram rows. The same bytes as publish_verify(v, seq, u, dB). Returns (dA, dB)."""
        P_ = v["P"]
        eg, ng = self.vgs[v["gi"]]
        es, gs = v["es"], v["gs"]
        host, rd = self.ctl.host, self.ctl.reader
        rows = ng.slot(gs)
        eg.fill_row(es, 0, u)
        rd.read(host.ids_decode(seq[P_ - 2], seq[P_ - 1], u), rows[:16])
        dA, dB = dd.tolist()
        eg.fill_row(es, 1, dB)
        eg.publish(es)
        rd.read(host.ids_decode(seq[P_ - 1], u, dB), rows[16:])
        ng.publish(gs)
        return dA, dB

    def hold(self, unpub, v):
        """v's gates are committed and not published yet: decode's finally releases them after an error."""
        eg, ng = self.vgs[v["gi"]]
        unpub["verify"] = (eg, v["es"])
        unpub["ngram"] = (ng, v["gs"])

    def drop(self, unpub, v):
        """Release an early verify that will not be used: its first chunk runs on zero rows (garbage) at rows the
        restored cache does not read before they are written again. Returns the arrays a rebuild must follow."""
        eg, ng = self.vgs[v["gi"]]
        eg.release(v["es"])
        ng.release(v["gs"])
        del unpub["verify"], unpub["ngram"]
        return v["ch"][0] + [v["est"]]

    def publish_plain(self, v, seq, u):
        P_ = v["P"]
        self.eg1.fill(v["es"], [u])
        self.eg1.publish(v["es"])
        self.ctl.reader.read(self.ctl.host.ids_decode(seq[P_ - 2], seq[P_ - 1], u), self.ng1.slot(v["gs"]))
        self.ng1.publish(v["gs"])

    # ---- generation --------------------------------------------------------------------------------------------------
    def generate(self, ids, cache, hc=None, max_tokens=256, policy="switch", hash=False, on_tokens=None,
                 flush_head=True):
        if policy not in POLICIES:
            raise ValueError(f"policy {policy!r} not in {POLICIES}")
        pre = self.prefill(ids, cache, hc, use_head=policy != "plain")
        return self.decode(pre, max_tokens, policy, hash=hash, on_tokens=on_tokens, flush_head=flush_head)

    def prefill(self, ids, cache, hc=None, use_head=True, start=0):
        """Stock prefill, the head fed alongside (use_head). Returns the prefilled state for decode(). To decode from
        it more than once: fork(pre) before the first decode, rewind(pre) before each later one.
        start: the cache already holds ids[:start] (fastq4/prefix_store.restore); only ids[start:] are fed, with the
        whole prompt's RoPE positions (prefix_store.resume_kwargs). A resumed prefill runs without the head (its state is
        not checkpointed)."""
        ids = [int(x) for x in ids]
        N = len(ids)
        if N < 3:
            raise ValueError("need a prompt of at least 3 tokens")
        if start:
            if use_head:
                raise ValueError("a resumed prefill (start > 0) runs with use_head=False")
            if verify.offset_of(cache) != start or not 0 < start < N:
                raise RuntimeError(f"resume at {start}: cache at {verify.offset_of(cache)}, prompt {N}")
        if use_head and hc is None:
            hc = self.head.make_cache()
        C = self.CAP
        t_start = time.perf_counter()
        stash = {}

        def sampler(lp):
            stash["lp"] = lp
            return mx.argmax(lp, axis=-1)

        if use_head:
            C.update(mode="prefill", pos=0, ids=ids, carry=None, H1=[], hc=hc)
        try:
            kw = {}
            if start:
                from . import prefix_store
                kw = prefix_store.resume_kwargs(self.model, ids)
            for _ in stream_generate(self.model, self.proc, "", input_ids=mx.array([ids[start:]]), prompt_cache=cache,
                                     max_tokens=0, sampler=sampler, **kw):
                pass
        finally:
            C["mode"] = None
        lp0 = stash.pop("lp")
        y0 = mx.argmax(lp0, axis=-1)
        mx.eval(y0, lp0)
        y0 = int(y0.item())
        t_ready = time.perf_counter()
        self._check_prefilled(cache, ids)
        pend, hq = [], None          # head entries not yet given to the head: (token, hidden (1, 1, D))
        if use_head:
            H1, pos = C.pop("H1"), C["pos"]
            if pos not in (N - 1, N) or len(H1) != N - pos:
                raise RuntimeError(f"prefill capture does not line up (pos {pos}, {len(H1)} one-token rows)")
            hid = mx.concatenate([C.pop("carry")] + H1, axis=1)
            seq = ids + [y0]
            pend = [(seq[q + 1], hid[:, i:i + 1]) for i, q in enumerate(range(pos - 1, N))]
            mx.eval([h for _, h in pend])
            hq = pos - 1
            del hid, H1
        C.pop("carry", None)
        C.pop("hc", None)
        C.pop("ids", None)
        return {"ids": ids, "N": N, "cache": cache, "hc": hc if use_head else None, "use_head": use_head, "y0": y0,
                "lp0": lp0, "pend": pend, "hq": hq, "ttft_s": t_ready - t_start, "snap": None, "used": False}

    def _check_prefilled(self, cache, ids):
        N = len(ids)
        if verify.offset_of(cache) != N:
            raise RuntimeError(f"prefill left the cache at {verify.offset_of(cache)}, expected {N}")
        ple_c = cache[self.PLE]
        if not isinstance(ple_c, ArraysCache) or np.array(ple_c[3]).reshape(-1)[-2:].tolist() != ids[-2:]:
            raise RuntimeError("the PLE token history after prefill is not the prompt's last two tokens")
        return ple_c

    @staticmethod
    def fork(pre):
        """Keep the prefilled caches so decode() can start from them again (verify.snapshot: the caches' in-place
        buffers are written only at rows >= the offset, so a restore gives back the prefill's state)."""
        if pre["used"]:
            raise RuntimeError("fork() before the first decode()")
        mx.synchronize()
        pre["snap"] = (verify.snapshot(pre["cache"]),
                       verify.snapshot(pre["hc"]) if pre["hc"] is not None else None)
        return pre

    @staticmethod
    def rewind(pre):
        if pre["snap"] is None:
            raise RuntimeError("rewind() needs fork() before the first decode()")
        mx.synchronize()
        c, h = pre["snap"]
        verify.restore(c)
        if h is not None:
            verify.restore(h)
        pre["used"] = False
        return pre

    def decode(self, pre, max_tokens=256, policy="switch", hash=False, on_tokens=None, flush_head=True):
        """Decode from prefill()'s state (fresh, or rewound). The cache and head cache are pre["cache"], pre["hc"]."""
        if policy not in POLICIES:
            raise ValueError(f"policy {policy!r} not in {POLICIES}")
        if max_tokens < 1:
            raise ValueError("max_tokens >= 1")
        if pre["used"]:
            raise RuntimeError("this prefilled state was decoded from: fork() it first and rewind() it before each decode")
        use_head = policy != "plain"
        if use_head and not pre["use_head"]:
            raise RuntimeError(f"policy {policy!r} needs a prefill that fed the head (use_head=True)")
        if self.early and self.prebuild:
            raise ValueError("early and prebuild together are not supported (the garbage chunk would be exposed)")
        pre["used"] = True
        ids, N, cache, hc = pre["ids"], pre["N"], pre["cache"], pre["hc"]
        C = self.CAP
        S = {"rounds": 0, "accepts": 0, "rejects": 0, "plain_steps": 0, "switches": 0, "catchups": 0,
             "catchup_rows": 0, "gdn_fallbacks": 0, "tok": {"mtp": 0, "plain": 0}, "sec": {"mtp": 0.0, "plain": 0.0},
             "spin_max": {"v_emb": 0, "v_ng": 0, "head": 0, "p_emb": 0, "p_ng": 0}, "switch_log": [],
             "est_checks": 0, "est_hits": 0, "early": 0, "garbage": 0, "spin_sum": {"v_emb": 0, "v_ng": 0},
             "prebuilt": 0, "prebuilt_used": 0}
        ple_c = self._check_prefilled(cache, ids)
        seq = ids + [pre["y0"]]
        hashes = row_hashes(_u16(pre["lp0"])) if hash else None
        t_first = t_last = time.perf_counter()
        if on_tokens is not None:
            on_tokens(seq[N:])

        win = deque(maxlen=self.W)
        pend = list(pre["pend"]) if use_head else []
        hq = pre["hq"] if use_head else None   # the next head entry's position
        outs = []                    # catch-up drafts in flight: (q0, drafts, plain step index at commit)
        waiting = {}                 # position -> draft, for positions not emitted yet

        def emit(new):
            nonlocal t_last
            n0 = len(seq) - N
            seq.extend(new)
            if (len(seq) - N) // 256 > n0 // 256:
                mx.clear_cache()        # as stock generate_step does every 256 tokens
            t_last = time.perf_counter()
            for k in range(len(seq) - len(new), len(seq)):
                d = waiting.pop(k, None)
                if d is not None:
                    win.append(d == seq[k])
            if on_tokens is not None:
                on_tokens(new)

        def done():
            return len(seq) - N >= max_tokens or seq[-1] in self.eos

        def resolve(q0, dr):
            for i, d in enumerate(dr.tolist()):
                p = q0 + i + 2
                if p < len(seq):
                    win.append(d == seq[p])
                    S["est_checks"] += 1
                    S["est_hits"] += d == seq[p]
                else:
                    waiting[p] = d

        def rate():
            return sum(win) / len(win) if len(win) == self.W else None

        def flush(sync):
            nonlocal hq
            if not pend:
                return
            toks = [t for t, _ in pend]
            hid = mx.concatenate([h for _, h in pend], axis=1)
            dr = self.head_entries(toks, hid, hq, hc, sync)
            outs.append((hq, dr, S["plain_steps"]))
            S["catchups"] += 1
            S["catchup_rows"] += len(toks)
            hq += len(toks)
            pend.clear()
            return dr

        mode = "plain" if policy == "plain" else "mtp"
        since = 0                    # tokens emitted since the last switch (policy "flip")
        unpub = {}
        cur = None
        t_mode = time.perf_counter()
        n_mode = len(seq)
        idxtail._S["gen"] += 1
        try:
            with wired_limit(self.model, [generation_stream]):
                if not done():
                    P = N
                    if mode == "mtp":
                        dr = flush(True)
                        outs.pop()
                        d = int(dr[-1].item())
                        cur = self.build_verify(cache, P)
                        self.publish_verify(cur, seq, seq[P], d)
                        self.commit_first(cur)
                        self.commit_rest(cur)
                        cur["d"] = d
                    else:
                        cur = self.build_plain(cache, P)
                        self.publish_plain(cur, seq, seq[P])
                        self.commit_plain(cur)
                while cur is not None:
                    P = cur["P"]
                    if mode == "mtp":
                        r = rate()
                        off = (policy == "switch" and r is not None and r < self.theta_off) or \
                              (policy == "flip" and since >= self.F)
                        snap = verify.snapshot(cache)
                        hh = None
                        early = False
                        after = None
                        nbR = sR = None      # the reject branch's verify, prebuilt (self.prebuild), and its state
                        if not off:
                            hh = self.build_head(cur["H"], P, hc)
                            mx.async_eval(hh["dd"], [c.state for c in hc], hh["cp"].arrays(), hh["hst"])
                            unpub["head"] = (self.hg, hh["hs"])
                            nb = self.build_verify(cache, P + 2)
                            if self.early:      # its first chunk goes in now, behind the head (gated on hs)
                                self.commit_first(nb)
                                self.hold(unpub, nb)
                                early = True
                                S["early"] += 1
                            if self.prebuild:   # the reject branch from the mid row, then back to the accept branch
                                sA = verify.snapshot(cache)
                                verify.restore(cur["mids"])
                                nbR = self.build_verify(cache, P + 1)
                                sR = verify.snapshot(cache)
                                verify.restore(sA)
                                del sA
                                S["prebuilt"] += 1
                        else:
                            nb = self.build_plain(cache, P + 2)
                        y1, y2 = cur["y"].tolist()
                        if hh is not None:
                            self.hg.fill(hh["hs"], [y1, y2])
                            self.hg.publish(hh["hs"])
                            del unpub["head"]
                        sm = S["spin_max"]
                        a, b = _status(cur["est"], "verify embedding"), _status(cur["nst"], "verify n-gram")
                        sm["v_emb"], sm["v_ng"] = max(sm["v_emb"], a), max(sm["v_ng"], b)
                        S["spin_sum"]["v_emb"] += a
                        S["spin_sum"]["v_ng"] += b
                        S["gdn_fallbacks"] += cur["fb"]
                        S["rounds"] += 1
                        accept = y1 == cur["d"]
                        win.append(accept)
                        S["accepts" if accept else "rejects"] += 1
                        if accept and y1 not in self.eos and len(seq) - N + 2 <= max_tokens:
                            new, Pn = [y1, y2], P + 2
                            if hh is None:
                                pend += [(y1, cur["H"][:, :1]), (y2, cur["H"][:, 1:2])]
                            else:
                                hq = P + 2
                        else:            # a reject, or an accept that stops after y1: back to the mid row
                            if early:
                                after = self.drop(unpub, nb)
                                S["garbage"] += 1
                            new, Pn, nb = [y1], P + 1, None
                            if nbR is not None:      # the prebuilt verify and the state its build left
                                verify.restore(sR)
                                nb = nbR
                                S["prebuilt_used"] += 1
                            else:
                                verify.restore(cur["mids"])
                            if hh is None:
                                pend.append((y1, cur["H"][:, :1]))
                            else:
                                verify.restore(hh["hm"])
                                hq = P + 1
                        emit(new)
                        since += len(new)
                        if done():
                            if early and nb is not None:     # accepted, and the early verify is not needed
                                self.drop(unpub, nb)
                                S["garbage"] += 1
                            if hh is not None:
                                hh["dd"].tolist()
                                S["spin_max"]["head"] = max(S["spin_max"]["head"], _status(hh["hst"], "head"))
                            if len(new) == 2:
                                verify.restore(snap)     # undo the accept branch's build
                            elif nbR is not None:
                                verify.restore(cur["mids"])     # undo the prebuilt reject verify's build
                            if hash:
                                hashes += row_hashes(cur["lpu"])[:len(new)]
                            break
                        u = seq[Pn]
                        if not off:
                            if early and nb is not None:    # accepted: the early verify's chunk is in, rows split
                                dA, dB = self.publish_split(nb, seq, u, hh["dd"])
                                v = dB
                            else:
                                if nb is None:
                                    nb = self.build_verify(cache, Pn, after)
                                self.commit_first(nb)
                                self.hold(unpub, nb)
                                dA, dB = hh["dd"].tolist()
                                v = dB if len(new) == 2 else dA
                                self.publish_verify(nb, seq, u, v)
                            del unpub["verify"], unpub["ngram"]
                            S["spin_max"]["head"] = max(S["spin_max"]["head"], _status(hh["hst"], "head"))
                            self.commit_rest(nb)
                            nb["d"] = v
                        else:
                            if nb is None:
                                nb = self.build_plain(cache, Pn)
                            self.publish_plain(nb, seq, u)
                            self.commit_plain(nb)
                        if hash:
                            hashes += row_hashes(cur["lpu"])[:len(new)]
                        if off:
                            now = time.perf_counter()
                            S["sec"]["mtp"] += now - t_mode
                            S["tok"]["mtp"] += len(seq) - n_mode
                            t_mode, n_mode = now, len(seq)
                            S["switches"] += 1
                            S["switch_log"].append(["off", len(seq) - N, r])
                            mode, since = "plain", 0
                        cur = nb
                        continue

                    # ---- plain mode: cur is a one-token step at P ----
                    r = rate()
                    on = use_head and ((policy == "switch" and r is not None and r > self.theta_on) or
                                       (policy == "flip" and since >= self.F))
                    last = len(seq) - N + 1 >= max_tokens
                    nb = snap = None
                    if not on and not last:
                        snap = verify.snapshot(cache)
                        nb = self.build_plain(cache, P + 1)
                        self.commit_plain(nb)
                        unpub["pe"] = (self.eg1, nb["es"])
                        unpub["pn"] = (self.ng1, nb["gs"])
                    y = int(cur["y"].item())
                    sm = S["spin_max"]
                    sm["p_emb"] = max(sm["p_emb"], _status(cur["est"], "plain embedding"))
                    sm["p_ng"] = max(sm["p_ng"], _status(cur["nst"], "plain n-gram"))
                    S["plain_steps"] += 1
                    emit([y])
                    since += 1
                    if use_head:
                        pend.append((y, cur["H"]))
                    if nb is not None:   # published with the real token even at the end (then rolled back)
                        self.publish_plain(nb, seq, y)
                        del unpub["pe"], unpub["pn"]
                    if hash:
                        hashes += row_hashes(cur["lpu"])
                    if done():
                        if nb is not None:
                            verify.restore(snap)
                        break
                    while outs and outs[0][2] <= S["plain_steps"] - 2:   # done on the GPU by now
                        q0, dr, _ = outs.pop(0)
                        resolve(q0, dr)
                    if on:
                        dr = flush(True)
                        q0, dr, _ = outs.pop()
                        for q0_, dr_, _ in outs:
                            resolve(q0_, dr_)
                        outs.clear()
                        resolve(q0, dr[:-1])    # the last row drafts P + 2: this round's outcome counts it
                        d = int(dr[-1].item())
                        nb = self.build_verify(cache, P + 1)
                        self.publish_verify(nb, seq, seq[P + 1], d)
                        self.commit_first(nb)
                        self.commit_rest(nb)
                        nb["d"] = d
                        now = time.perf_counter()
                        S["sec"]["plain"] += now - t_mode
                        S["tok"]["plain"] += len(seq) - n_mode
                        t_mode, n_mode = now, len(seq)
                        S["switches"] += 1
                        S["switch_log"].append(["on", len(seq) - N, r])
                        mode, since = "mtp", 0
                    elif use_head and len(pend) >= self.C:
                        flush(False)
                    cur = nb
        finally:
            for g, s in unpub.values():     # only after an error: release the GPU (those outputs are discarded)
                g.release(s)
            idxtail._S["gen"] -= 1
            C["mode"] = None
        now = time.perf_counter()
        S["sec"][mode] += now - t_mode
        S["tok"][mode] += len(seq) - n_mode
        F = len(seq) - 1                  # fed positions: prompt + tokens[:-1]
        ple_c[3] = mx.array([seq[F - 2:F]], dtype=mx.int64)
        if use_head and flush_head:     # entries q <= F - 1 exist (h_q for every fed q, token q + 1 emitted)
            flush(True)
            for q0, dr, _ in outs:
                resolve(q0, dr)
            outs.clear()
            if hq != F:
                raise RuntimeError(f"the head ended at entry {hq}, expected {F}")
        mx.synchronize()
        if verify.offset_of(cache) != F:
            raise RuntimeError(f"the cache ended at {verify.offset_of(cache)}, expected {F}")
        toks = seq[N:]
        S["est"] = round(S["est_hits"] / S["est_checks"], 4) if S["est_checks"] else None
        S["accept_rate"] = round(S["accepts"] / S["rounds"], 4) if S["rounds"] else None
        return {"tokens": toks, "hashes": hashes, "stats": S, "fed": F, "head_next": hq if use_head else None,
                "ttft_s": pre["ttft_s"], "decode_s": t_last - t_first,
                "decode_tps": (len(toks) - 1) / (t_last - t_first) if len(toks) > 1 and t_last > t_first else None}
