"""One conversation's cache across requests: in-memory rollback points, no KV on disk (release Phase 2, ELASTIC.md).

A request is the whole prompt so far as token ids (the chat template's rendering). The session keeps the ids its cache
holds (`fed`) and up to `keep` snapshots of the cache at earlier points, and plans each request:

- live: the cache's ids are a proper prefix of the request: feed the rest onto the cache;
- restore: else the deepest snapshot whose position is at most the common prefix (and leaves at least one token to
  feed): roll the cache back to it, feed the rest;
- fresh: else a new cache.

Snapshots are taken while a request runs, with no extra model call:
- at the prompt end N (the first sampler call: the prompt's last token has just been fed);
- at each `mark` (an int or a list), if given: a prefill chunk boundary placed there (mlx-vlm's checkpoint lengths).
  A server passes the start of the generation prompt (a retry shares the prompt up to there, and N needs one token
  fed after it) and the end of the leading system turns (`pin`: kept when deeper snapshots push the others out, so
  a new conversation with the same system prompt and tools resumes there).

What a snapshot holds. The GDN and PLE states, the indexer's tail and the offsets, by reference (mlx arrays are not
written in place there: each step makes new ones; a snapshot pins about 62 MB, mostly the 30 GDN recurrent states).
For the in-place buffers (attention K/V: kvprealloc, kvplace; the indexer's block keys: qsaidx) it holds only the
offset and the block count: those buffers are written only at rows >= the offset, and grown or detached by copying the
rows below it, so the rows under a snapshot's offset stay what they were, provided nothing was fed after a restore to
an earlier point. A restore therefore drops the snapshots past its position.

Exactness reference: the same calls on a fresh cache (the same feed schedule: chunk boundaries, the prefill/decode
split). A request that resumes at p feeds ids[p:] in one call with the whole prompt's RoPE positions
(prefix_store.resume_kwargs), so its reference is a fresh cache fed ids[:p] by the earlier calls, then ids[p:].

Fed tokens: mlx-vlm feeds each sampled token before yielding it, and an EOS is fed but not yielded; so the cache holds
the prompt plus the first (sampler calls - 1) sampled tokens. The hook counts the calls; the cache offset is checked.

Sampling: greedy by default; `sample(logprobs, offset)` replaces it on the plain path (the server's position-keyed
sampler: the same seed and position give the same token). The MTP head is used only for greedy requests.

Gears: R-S (the MTP head, mtpgen) only on a fresh request in v1 (the head's state is not snapshotted); every other
request decodes plainly through stream_generate (the gated decode with R, offload2 with O). With offload2, the run that
a request's last prompt token starts is ended after the request, and the session keeps the routed ids of its last
2,048 positions (fastq4/warmhist.py): a request that prefills fewer starts its decode with the pool warmed from them
(speed only; Q4_WARMHIST=0 turns it off).

usage:
    s = Session(model, proc, g=S.g)              # R gear (g: stack's mtpgen, or None for plain only); O: off=S.off
    r = s.generate(ids, 512, mark=len(history_ids))
    r["tokens"], r["finish"], r["path"], r["start"]
"""
import contextlib
import gc
import os
import time

import mlx.core as mx
from mlx_vlm.generate.dispatch import stream_generate
from mlx_vlm.models import cache as cache_mod
from mlx_vlm.models.qwen4_exp import language as LANG

from fastq4 import kvplace, kvprealloc, prefix_store, verify, warmhist

KEEP = 4
PINS = 2        # pinned snapshots kept besides the `keep` deepest (the newest pins)
EOS = (248046, 248044)
# Plain decode feeds every emitted token, the EOS included (stock generate_step builds the next step before it checks
# the token); mtpgen leaves its last token unfed. FEED_LAST feeds it after an MTP request with stock decode's own
# one-token step, so the cache after the request, and the next request's feed schedule (its chunk boundaries), are the
# plain gear's: a conversation's tokens then do not depend on whether its first request ran in R-S (rel-mtpfeed).
FEED_LAST = os.environ.get("Q4_MTP_FEED", "1") != "0"
_BIG = {"keys", "values", "index_block_keys", "_fq_ix", "_fq_own"}
_SKIP = _BIG | set(prefix_store.TRANSIENT)
STATS = {"snapshots": 0, "restores": 0, "live": 0, "fresh": 0, "reserve_layers": 0, "fed_last": 0}


# ---- snapshots -------------------------------------------------------------------------------------------------------

def take(cache):
    """The cache's state at its current offset (see the module doc). Reads only __dict__ (no state getters)."""
    snap = []
    for c in verify.leaves(cache):
        d = c.__dict__
        if type(c) is LANG.QSAKVCache:
            bk = d.get("index_block_keys")
            meta = {"kv": d.get("keys") is not None, "nb": None if bk is None else int(bk.shape[2])}
            snap.append((c, {k: verify._cp(v) for k, v in d.items() if k not in _SKIP}, meta))
        else:
            snap.append((c, verify._cp(d), None))
    STATS["snapshots"] += 1
    return snap


def put(snap):
    """Roll the cache back to `snap`, keeping the current in-place buffers (their rows under the offset are the
    snapshot's). The next call's kernels see an owned K/V buffer at the offset (no copy) and copy the indexer buffers
    once (qsaidx with no ownership record)."""
    mx.synchronize()
    for c, small, meta in snap:
        d = c.__dict__
        new = verify._cp(small)
        if meta is not None:
            off = new["offset"]
            if meta["kv"]:
                k, v = d.get("keys"), d.get("values")
                if k is None or v is None or k.shape[2] < off or v.shape[2] < off:
                    raise RuntimeError(f"restore at {off}: the K/V buffer is gone or shorter")
                new["keys"], new["values"] = k, v
                new["_fq_own"] = (k, v, off)
            else:
                new["keys"] = new["values"] = None
            nb = meta["nb"]
            if nb is None:
                new["index_block_keys"] = None
            else:
                bk = d.get("index_block_keys")
                if bk is None or bk.shape[2] < nb:
                    raise RuntimeError(f"restore at {off}: the block keys are gone or shorter than {nb}")
                new["index_block_keys"] = bk if bk.shape[2] == nb else bk[:, :, :nb]
            new["_fq_ix"] = None
        d.clear()
        d.update(new)
    STATS["restores"] += 1


def _arrays(x, out):
    if isinstance(x, mx.array):
        out[id(x)] = x
    elif isinstance(x, dict):
        for v in x.values():
            _arrays(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _arrays(v, out)


def lcp(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


# ---- the session -----------------------------------------------------------------------------------------------------

class Session:
    def __init__(self, model, proc, g=None, off=None, keep=KEEP, kv_first=None, snap_end=True):
        self.model, self.proc, self.g, self.off = model, proc, g, off
        if kv_first is None:
            from fastq4 import stack
            kv_first = stack.KVFIRST
        self.keep, self.kv_first, self.snap_end = int(keep), kv_first, snap_end
        self.cache = None
        self.fed = []           # the token ids the cache holds
        self.snaps = []         # [(position, snapshot)], ascending position
        self.pins = set()       # positions of pinned snapshots
        self.lp_hook = None     # tests: lp_hook(logprobs, cache offset) at every plain sampler call (lazy array)
        self.ring = None        # offload2: the routed ids of the conversation's last positions (warmhist)
        self.attach_off(off)

    def attach_off(self, off):
        """Use offload2 device `off` from the next request on (fastq4/elastic.py's R to O switch keeps the cache)."""
        self.off = off
        if off is not None and self.ring is None and os.environ.get("Q4_WARMHIST", "1") != "0":
            warmhist.install()
            self.ring = warmhist.Ring()

    # -- bookkeeping
    def reset(self):
        self.cache, self.fed, self.snaps, self.pins = None, [], [], set()
        if self.ring is not None:
            self.ring.clear()
        gc.collect()
        mx.clear_cache()

    def _new_cache(self):
        self.reset()
        self.cache = cache_mod.make_prompt_cache(self.model.language_model)

    def _add(self, pos, snap, pin=False):
        self.snaps = [x for x in self.snaps if x[0] != pos] + [(pos, snap)]
        self.snaps.sort(key=lambda x: x[0])
        if pin:
            self.pins.add(pos)
        self.pins = set(sorted(self.pins & {x[0] for x in self.snaps})[-PINS:])
        free = [x[0] for x in self.snaps if x[0] not in self.pins]
        drop = set(free[:-self.keep]) if self.keep > 0 else set(free)
        self.snaps = [x for x in self.snaps if x[0] not in drop]

    def snap_bytes(self):
        """Bytes of the arrays the snapshots hold that the live cache does not (what rollback costs in memory)."""
        held, live = {}, {}
        for _, s in self.snaps:
            for _, small, _ in s:
                _arrays(small, held)
        if self.cache is not None:
            for c in verify.leaves(self.cache):
                _arrays(c.__dict__, live)
        return sum(a.nbytes for k, a in held.items() if k not in live)

    def reserve(self, rows):
        """Grow every attention K/V buffer to hold `rows` tokens (plus kvprealloc's margin), one layer at a time, so
        growth costs one layer's old buffer at once instead of all layers' inside a prefill chunk, and decode does not
        grow in kvplace's small steps. Returns the layers grown."""
        if self.cache is None:
            return 0
        n, cap = 0, kvprealloc._cap(int(rows))
        mx.synchronize()
        for c in verify.leaves(self.cache):
            if type(c) is not LANG.QSAKVCache or c.keys is None or c.keys.shape[2] >= rows:
                continue
            d = c.__dict__
            for k in prefix_store.TRANSIENT:      # views and ordering tokens that pin the old buffer
                d.pop(k, None)
            off = c.offset
            k = kvplace.copy_rows(c.keys, off, cap, c.keys)
            v = kvplace.copy_rows(c.values, off, cap, c.keys)
            mx.eval(k, v)
            c.keys, c.values = k, v
            c._fq_own = (k, v, off)
            n += 1
        if n:
            mx.clear_cache()
        STATS["reserve_layers"] += n
        return n

    def plan(self, ids):
        """(path, start, snapshot or None) for the request `ids` against the current cache."""
        N = len(ids)
        if self.cache is None:
            return "fresh", 0, None
        l = lcp(ids, self.fed)
        if l == len(self.fed) and l < N:
            return "live", l, None
        lim = min(l, N - 1)
        for pos, s in reversed(self.snaps):
            if pos <= lim:
                return "restore", pos, s
        return "fresh", 0, None

    # -- one request
    def generate(self, ids, max_tokens, mark=None, on_token=None, head=True, reserve=True, pin=None, sample=None,
                 room=None):
        """Continuation of the prompt `ids` (a list of ints), up to max_tokens tokens (an EOS stops it and is not
        returned); greedy unless `sample`. on_token(t) gets each token; returning False stops early. head: use the
        MTP head (mtpgen, policy switch) when the request is fresh, greedy, and the session has one. mark: snapshot
        position(s) inside the prompt; pin: mark(s) kept when deeper snapshots push the others out. room: K/V rows
        reserved for the reply (default max_tokens); a longer reply grows the buffers as it decodes."""
        ids = [int(x) for x in ids]
        N = len(ids)
        if N < 3 or max_tokens < 0:
            raise ValueError("need a prompt of at least 3 tokens and max_tokens >= 0 (0: prefill only)")
        t0 = time.perf_counter()
        path, p, snap = self.plan(ids)
        if path == "fresh":
            self._new_cache()
        elif path == "restore":
            put(snap)
            self.fed = self.fed[:p]
            self.snaps = [x for x in self.snaps if x[0] <= p]
            self.pins = {x for x in self.pins if x <= p}
        if (verify.offset_of(self.cache) or 0) != p:
            raise RuntimeError(f"{path} at {p}: the cache is at {verify.offset_of(self.cache)}")
        if path != "restore":
            STATS[path] += 1
        if self.ring is not None:
            self.off.warm_hist = self.ring.upto(p)
        if self.off is not None and p > 0 and hasattr(self.off, "_ltok"):
            # rt8's previous token for a request that feeds one token (no prefill call sets it): this
            # conversation's, not the last call's, which may be another slot's (speed only)
            self.off._ltok = mx.array([ids[p - 1]], dtype=mx.int32)
        runs0 = warmhist.STATS["runs"]
        R = max_tokens if room is None else min(max_tokens, int(room))
        kvprealloc.plan(N + R + 64, first=self.kv_first if path == "fresh" else None)
        grown = self.reserve(N + R + 64) if reserve and path != "fresh" else 0
        t1 = time.perf_counter()
        as_list = lambda x: [] if x is None else [x] if isinstance(x, int) else list(x)  # noqa: E731
        pins = {int(m) for m in as_list(pin)}
        cps = sorted({int(m) - p for m in as_list(mark) + sorted(pins) if p < int(m) < N})

        def at_mark(processed, cache):
            self._add(p + processed, take(cache), pin=p + processed in pins)

        use_head = head and sample is None and path == "fresh" and self.g is not None and max_tokens > 0
        try:
            with contextlib.ExitStack() as es:
                if cps:
                    es.enter_context(prefix_store.checkpoints(at_mark, cps))
                if use_head:
                    r = self._mtp(ids, max_tokens, on_token, es)
                else:
                    r = self._plain(ids, p, max_tokens, on_token, sample)
        except BaseException:
            self.reset()        # the cache's state is unknown after an error
            raise
        finally:
            if self.off is not None and self.off.running:
                self.off.end_run()
        F = verify.offset_of(self.cache)
        if F != len(r["fed"]):
            self.reset()
            raise RuntimeError(f"the cache ended at {F}, the session counted {len(r['fed'])} fed tokens")
        self.fed = r["fed"]
        hist = None
        if self.ring is not None:
            self.off.warm_hist = None
            if warmhist.STATS["runs"] > runs0:
                hist = self.off.run_info.get("hist_added")
                self.ring.after_run(self.off, len(self.fed))
        t_end = time.perf_counter()
        tt = r["t_tok"]
        return {"tokens": r["tokens"], "finish": r["finish"], "path": path, "start": p, "fed": len(self.fed),
                "prefill_tokens": N - p, "kv_grown_layers": grown, "plan_s": round(t1 - t0, 4),
                "ttft_s": round(tt[0] - t0, 4) if tt else None,
                "decode_tps": (len(tt) - 1) / (tt[-1] - tt[0]) if len(tt) > 1 and tt[-1] > tt[0] else None,
                "total_s": round(t_end - t0, 4), "snapshots": [x[0] for x in self.snaps],
                "mtp": r.get("mtp"), "hist_added": hist}

    def _plain(self, ids, p, max_tokens, on_token, sample=None):
        N = len(ids)
        outs, toks, t_tok, finish = [], [], [], None

        def sampler(lp):
            off = verify.offset_of(self.cache) if sample is not None or self.lp_hook is not None else None
            # greedy: mlx-vlm's sampler (make_sampler(temp=0))
            y = mx.argmax(lp, axis=-1) if sample is None else sample(lp, off)
            if not outs and self.snap_end:
                self._add(N, take(self.cache))     # the prompt's last token has just been fed
            if self.lp_hook is not None:
                self.lp_hook(lp, off)
            outs.append(y)
            return y

        kw = prefix_store.resume_kwargs(self.model, ids) if p > 0 else {}
        gen = stream_generate(self.model, self.proc, "", input_ids=mx.array([ids[p:]]), prompt_cache=self.cache,
                              max_tokens=max_tokens, sampler=sampler, **kw)
        with contextlib.closing(gen):
            for r in gen:
                if r.token is not None and len(toks) < r.generation_tokens:
                    if getattr(r, "finish_reason", None) == "stop" and int(r.token) in EOS:
                        # stream_generate's last result repeats the stop token (fed, never yielded before): not
                        # returned and not passed to on_token, as _mtp does (rel-mtpfeed run1, case E)
                        finish = "stop"
                        continue
                    toks.append(int(r.token))
                    t_tok.append(time.perf_counter())
                    if on_token is not None and on_token(toks[-1]) is False:
                        finish = "client"
                        break
                finish = getattr(r, "finish_reason", None) or finish
        mx.synchronize()
        fed_dec = [int(y.item()) for y in outs[:-1]]
        if fed_dec[:len(toks)] != toks:
            raise RuntimeError("the sampled tokens and the yielded tokens differ")
        return {"tokens": toks, "finish": finish or "length", "fed": ids + fed_dec, "t_tok": t_tok}

    def _feed1(self, t):
        """Feed token t at the cache's offset as stock decode's step does (mlx-vlm generate_step's _step: the language
        model on the sampled token, shape (1, 1) uint32, logits_to_keep=1, on generation_stream); the output is
        discarded."""
        from mlx_vlm.speculative.common import generation_stream
        with mx.stream(generation_stream):
            o = self.model.language_model(mx.array([[int(t)]], dtype=mx.uint32), cache=self.cache, logits_to_keep=1)
        mx.eval(o.logits)
        STATS["fed_last"] += 1

    def _mtp(self, ids, max_tokens, on_token, es):
        N = len(ids)
        pre = self.g.prefill(ids, self.cache, use_head=True)
        es.close()                      # the mark's checkpoint hook covers the prefill only
        if self.snap_end:
            self._add(N, take(self.cache))
        t_tok, toks, state = [], [], {"stop": None}

        def cb(new):
            now = time.perf_counter()
            for t in new:
                if state["stop"] is not None:
                    return
                if t in EOS:
                    state["stop"] = "stop"
                    return
                toks.append(int(t))
                t_tok.append(now)
                if on_token is not None:
                    on_token(int(t))    # mtpgen cannot stop early: the client's stop is applied after
                if len(toks) >= max_tokens:
                    state["stop"] = "length"
        r = self.g.decode(pre, max_tokens, "switch", on_tokens=cb)
        F = r["fed"]
        seq = ids + [int(t) for t in r["tokens"]]
        if FEED_LAST and len(seq) == F + 1:
            self._feed1(seq[F])
            F += 1
        return {"tokens": toks, "finish": state["stop"] or "length", "fed": seq[:F], "t_tok": t_tok,
                "mtp": {k: r["stats"].get(k) for k in ("rounds", "accepts", "rejects", "switches", "accept_rate")}}
