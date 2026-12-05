"""Prefix cache (fastink/prefix_cache.py) correctness, without loading the real model.

A tiny random-weight Inkling 2 (same attention shapes, 8 layer visits, 2 of them global) runs
Claude-Code-like request sequences through the server's own worker loop and prefill
(Worker.submit -> Worker._loop -> Worker._prefill): next turn, identical retry, edited last message, a
second session sharing the system prompt, a cancelled prefill, a server restart (disk root), the reply
prefilled ahead (Worker._predict) followed by the next turn, a retry or an edit, a long system
prompt in another version that differs near its end (the "near" checkpoint), LRU eviction, and prefills that fail part-way (a simulated GPU out-of-memory error, with the
slot's KV left intact or overwritten). For every request:
  * the reuse path and resume position must be the expected ones, and
  * the last-token logits must equal, bit for bit, an uncached prefill of the same tokens
    with the same chunk boundaries (within INCHUNK_TOL when it resumed from a checkpoint taken
    inside a chunk: the reference ends a chunk there).
Failed and cancelled requests must also free what they held without Python's cycle collector
(it is disabled for those scenarios): after a real GPU out-of-memory error, a leak there held
~4.7 GiB until the collector ran, and the retries ran out of memory too.
Not covered: decode (the engine needs the real quantized weights), and the HTTP layer.
Use tools/agent_sim.py against a running server for those.

usage: PYTHONPATH=. python tools/prefix_cache_test.py      (~20 s; exit status 1 on failure)"""
import contextlib
import gc
import io
import sys
import tempfile
import threading
import types
import weakref

import mlx.core as mx
import numpy as np
from mlx_vlm.models.inkling2.config import TextConfig
from mlx_vlm.models.inkling2.language import LanguageModel

from fastink import prefill_attn
from fastink.prefix_cache import PrefixStore, make_cache
from fastink.server import INCHUNK_SNAPS, Cancelled, Worker

END, USER, MODEL, SYS, END_SAMPLING, VOCAB, CHUNK = 1, 2, 3, 4, 5, 512, 1024
# A checkpoint taken inside a chunk (server INCHUNK_SNAPS) holds the state a chunk ending there would
# have, up to summation order: band_attention splits each row's keys by the chunk's size, so global
# attention rounds differently (max|d| <= 1.1e-3 here). A request resuming from one is compared within
# INCHUNK_TOL; a capture one row off gives 8e-3 to 5e-2. Later requests are bit-exact again (the 8-bit
# global KV absorbs the difference).
INCHUNK_TOL = 3e-3
rng = np.random.default_rng(0)


def tiny_model():
    cfg = TextConfig.from_dict(dict(
        model_type="inkling2_loop_text", hidden_size=256, num_hidden_layers=6, vocab_size=VOCAB,
        unpadded_vocab_size=VOCAB, num_attention_heads=24, num_key_value_heads=8, head_dim=128, d_rel=16,
        rel_extent=1024, swa_head_dim=128, swa_num_attention_heads=24, swa_num_key_value_heads=8,
        sliding_window_size=1024, local_layer_ids=[0, 1, 2, 4, 5], n_layers_per_attn_res_block=2,
        n_routed_experts=4, num_experts_per_tok=2, intermediate_size=64, log_scaling_n_floor=2048,
        loop_config=dict(core_start=2, core_end=4, num_passes=2, gate_rank=8, is_varloop=False)))
    mx.random.seed(0)
    lm = LanguageModel(cfg)
    lm.set_dtype(mx.float16)  # the server's prefill dtype
    mx.eval(lm.parameters())
    return lm


def msg(role, n):
    """One rendered message: role token, n content tokens, <|end_message|>."""
    return [role] + rng.integers(10, VOCAB, n).tolist() + [END]


def reply(n):
    return msg(MODEL, n) + [END_SAMPLING]


class Rec:
    """Records the chunk lengths the server's prefill loop feeds the model. fail=(n, how) makes
    the n-th chunk fail after its KV was written, like a GPU out-of-memory error part-way through
    a prefill; how="garbage" also overwrites a global visit's KV buffer, as a failed GPU copy can."""

    def __init__(self, lm):
        self.m, self.lens, self.fail, self.held = lm, [], None, None

    def __call__(self, x, **k):
        self.lens.append(x.shape[1])
        out = self.m(x, **k)
        if self.fail and len(self.lens) == self.fail[0]:
            mx.eval([c.state for c in k["cache"]])
            if self.fail[1] == "garbage":
                q = next(c[0] for c in k["cache"] if isinstance(c[0], prefill_attn.QSinkCache))
                q.kq = mx.zeros_like(q.kq)
            held = Params()  # stands for the chunk's arrays, held by this frame
            self.held = weakref.ref(held)
            raise RuntimeError("[METAL] Command buffer execution failed: Insufficient Memory (simulated)")
        return out

    def __getattr__(self, name):
        return getattr(self.m, name)


lm = tiny_model()
prefill_attn.install()
history = []  # (ids, chunk boundaries from 0, in-chunk checkpoints) of every prefill that ran


def logits_of(h):
    return lm._logits_from_norm(lm.model.norm(h))[0, -1, :VOCAB].astype(mx.float32)


def reference(ids, bounds):
    """Uncached prefill of ids with the given chunk boundaries."""
    cache, pos = make_cache(lm, 8), 0
    for b in bounds:
        out = lm(mx.array([ids[pos:b]]), cache=cache, skip_logits=True, return_hidden=b == len(ids))
        mx.eval([c.state for c in cache])
        pos = b
    return logits_of(out.hidden_states[0][:, -1:])


def inchunk_resume(ids, start):
    """Whether a prefill that resumed at `start` started from a checkpoint taken inside a chunk."""
    return any(start in caps and hids[:start] == ids[:start] for hids, _, caps in history)


def source_bounds(ids, start):
    if start == 0:
        return []
    for hids, hb, caps in history:
        if (start in hb or start in caps) and hids[:start] == ids[:start]:
            return [b for b in hb if b < start] + [start]
    raise AssertionError(f"no earlier prefill reached position {start} with these tokens")


class _Idle(BaseException):
    pass


class Inline:
    """Job queue that runs the worker loop on this thread as soon as a job is queued, until the
    queue is empty (all MLX work stays on one thread, as in the server)."""

    def __init__(self, run):
        self.q, self.run = [], run
        self.queue = self.q  # what Worker._predict's alive() looks at

    def put(self, job):
        self.q.append(job)
        try:
            self.run()
        except _Idle:
            pass

    def get(self, timeout=None):
        if not self.q:
            raise _Idle()
        return self.q.pop(0)


class Params:
    """Request params; weakly referenced to check that a finished request leaves nothing alive."""


class Server:
    def __init__(self, disk_dir, max_slots=8):
        self.logs = []
        store = PrefixStore(lm, 8, mem_gb=5.0, disk_dir=disk_dir, disk_gb=1.0, model_id="tiny",
                            max_slots=max_slots, log=self.logs.append)
        store.set_tokens(END, USER)
        acquire, self.used = store.acquire, None

        def acquire_rec(*a):  # remember (weakly) which slot the request used
            slot, start = acquire(*a)
            self.used = weakref.ref(slot)
            return slot, start

        store.acquire = acquire_rec
        capture, self.caps = store.capture, []

        def capture_rec(slot, pos, *a):  # checkpoints taken inside a chunk: resume points, not reference splits
            self.caps.append(pos)
            return capture(slot, pos, *a)

        store.capture = capture_rec
        w = self.w = types.SimpleNamespace(
            lm=Rec(lm), store=store, chunk=CHUNK, pf_log=False, slot=None, pf_open=False, last_reused=0,
            engine=types.SimpleNamespace(vis=None, vocab=VOCAB), _ready=threading.Event(), _load_err=None,
            _ahead=[], keepalive=0, last_job=0.0, dr=None, dr_seq=[], submitted=0, pred=None, last_ahead=False,
            rec=None, pf_info={})
        w.record = lambda kind, **f: Worker.record(w, kind, **f)
        w._predict_due = lambda: None
        w._room = lambda max_tokens: 2
        w._prefill = lambda *a, **k: Worker._prefill(w, *a, **k)
        w._load = lambda path: None
        w._generate = lambda job: Worker._prefill(w, job["ids"], alive=job["alive"])
        self.held_at_recover = False

        def recover(failed):  # by now the failed chunk's frames must be gone, or its memory is still in use
            self.held_at_recover = w.lm.held is not None and w.lm.held() is not None
            Worker._recover(w, failed)

        w._recover = recover
        w.jobs = Inline(lambda: Worker._loop(w, None))

    def predict(self, ids, base):
        """Worker._predict: prefill ids (the prompt of length `base` + the reply) ahead. Returns
        (how, start, whether it ran to the end)."""
        w, n0 = self.w, len(self.logs)
        w.lm.lens, w.lm.fail, w.lm.held = [], None, None
        self.caps.clear()
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            Worker._predict(w, {"ids": ids, "base": base, "hints": (), "max_tokens": 0})
        line = next((l for l in self.logs[n0:] if "resume at" in l), None)
        if line is None:
            return None, None, False
        how = line.split("]", 1)[1].split(":")[0].strip()
        start = int(line.split("resume at ")[1].split("/")[0])
        bounds = source_bounds(ids, start) + (start + np.cumsum(w.lm.lens)).tolist()
        history.append((ids[:bounds[-1]], bounds, list(self.caps)))
        return how, start, "reply prefilled ahead" in out.getvalue()

    def request(self, ids, cancel_after=None, fail=None):
        """One request through Worker.submit. Returns (how, start, logits | None, bounds, error,
        weakref to the request's params)."""
        w, n0 = self.w, len(self.logs)
        w.lm.lens, w.lm.fail, w.lm.held, self.held_at_recover = [], fail, None, False
        self.caps.clear()
        alive = None if cancel_after is None else (lambda: len(w.lm.lens) < cancel_after)
        params, logits, err = Params(), None, None
        ref = weakref.ref(params)
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                logits, start = Worker.submit(w, ids, params, None, alive=alive)
        except Cancelled:
            pass
        except RuntimeError as e:
            if "simulated" not in str(e):
                raise
            err = out.getvalue().strip().splitlines()[-1]  # the worker's "[error] ..." line
        del params
        line = next(l for l in self.logs[n0:] if "resume at" in l)
        how = line.split("]", 1)[1].split(":")[0].strip()
        start = int(line.split("resume at ")[1].split("/")[0])
        bounds = source_bounds(ids, start) + (start + np.cumsum(w.lm.lens)).tolist()
        inchunk = inchunk_resume(ids, start)
        # a checkpoint taken inside a chunk is a resume point, not a boundary of this prefill
        history.append((ids[:bounds[-1]], bounds, list(self.caps)))
        return how, start, logits, bounds, err, ref, inchunk


failures = 0


def check_predict(srv, name, ids, base):
    global failures
    how, start, done = srv.predict(ids, base)
    ok = (how, start, done) == ("live", base, True)
    failures += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name:34s} {how or '-':9s} resume {start or 0:5d}/{len(ids):5d}  (ahead)"
          + ("" if ok else f"  <- expected live at {base}, run to the end"), flush=True)


def check(srv, name, ids, want_how, want_start, cancel_after=None, fail=None, then=None):
    """fail=(chunk, how): that chunk fails; then=(slot ids length | None for dropped): the failed
    request's slot afterwards."""
    global failures
    how, start, logits, bounds, err, params_ref, inchunk = srv.request(ids, cancel_after, fail)
    problems = []
    if (how, start) != (want_how, want_start):
        problems.append(f"expected {want_how} at {want_start}")
    if logits is not None:
        ref = reference(ids, bounds)
        d = mx.abs(logits - ref).max().item()
        if d > (INCHUNK_TOL if inchunk else 0):
            problems.append(f"logits differ from uncached prefill: max|d| {d:.3g}")
    elif fail is None and cancel_after is None:
        problems.append("request failed")
    if fail is not None:
        if err is None:
            problems.append("the injected failure didn't reach the client")
        if srv.held_at_recover:
            problems.append("failed chunk's frames still alive during recovery")
        slots = srv.w.store.slots
        if then is None:
            if srv.used() is not None:
                problems.append("dropped slot still alive")
        elif not slots or len(slots[-1].ids) != then or not slots[-1].dirty:
            problems.append(f"expected the slot rolled back to {then}")
    if params_ref() is not None:
        problems.append("request still referenced after it finished (reference cycle)")
    failures += bool(problems)
    note = "  (cancelled)" if cancel_after is not None else f"  (failed: {err.split(' | ', 1)[-1]})" if err else ""
    print(f"{'FAIL' if problems else 'ok  '} {name:34s} {how:9s} resume {start:5d}/{len(ids):5d}"
          + note + ("  <- " + "; ".join(problems) if problems else ""), flush=True)


S = msg(SYS, 2400) + msg(SYS, 700)  # tool declarations + environment message
ROOT = 2402                         # start of the last system message before the first user turn
with tempfile.TemporaryDirectory() as disk:
    srv = Server(disk)
    a1 = S + msg(USER, 400)
    check(srv, "A1 new session", a1, "new", 0)
    a2 = a1 + reply(300) + msg(USER, 2000)
    check(srv, "A2 next turn", a2, "live", len(a1))
    tail = len(a1) + 302  # after the reply's <|end_message|>: start of the last message
    check(srv, "A2 retry (identical)", a2, "live", len(a2))  # the live slot's stored logits, no prefill
    a2e = a2[:tail] + msg(USER, 1500)
    check(srv, "A2 edited last message", a2e, "rewind", tail)
    a3 = a2e + reply(200) + msg(USER, 5000)
    check(srv, "A3 big tool result", a3, "live", len(a2e))
    b1 = S + msg(USER, 600)
    check(srv, "B1 new session, same system", b1, "fork", ROOT)
    check(srv, "A3 retry after session B", a3, "live", len(a3))
    a4 = a3 + reply(100) + msg(USER, 300)
    check(srv, "A4 back to session A", a4, "live", len(a3))
    b2 = b1 + reply(150) + msg(USER, 2500)
    check(srv, "B2 cancelled after 2 chunks", b2, "live", len(b1), cancel_after=2)
    check(srv, "B2 retried", b2, "live", len(b1) + (2 * CHUNK if INCHUNK_SNAPS else 152 + CHUNK))  # (tail mark)
    a5 = a4[:ROOT + 500] + msg(USER, 100)  # diverges inside A's system message, near no checkpoint
    check(srv, "A5 diverges inside sys prompt", a5, "fork", ROOT)
    # the reply prefilled ahead (Worker._predict); then the next turn, an identical retry, an edit
    h1 = a4 + reply(200)
    check_predict(srv, "A4 reply prefilled ahead", h1, len(a4))
    a6 = h1 + msg(USER, 300)
    check(srv, "A6 next turn, reply was ahead", a6, "live", len(h1))
    h2 = a6 + reply(150)
    check_predict(srv, "A6 reply prefilled ahead", h2, len(a6))
    check(srv, "A6 retry after the prediction", a6, "rewind", len(a6))  # "pred" checkpoint, its logits
    check_predict(srv, "A6 reply prefilled ahead again", h2, len(a6))
    a6e = h1 + msg(USER, 250)
    check(srv, "A6 edited after the prediction", a6e, "rewind", len(h1) - 1)  # "prev": the tail kept
    check_predict(srv, "A6e reply prefilled ahead", a6e + reply(100), len(a6e))
    a6f = h1 + msg(USER, 220)
    check(srv, "A6e edited again", a6f, "rewind", len(h1) - 1)
    # a long system prompt, then a version of it that differs 300 tokens before its end (Claude Code's
    # classifier output formats): resume at the "near" checkpoint, not at 0
    k1 = msg(SYS, 9000) + msg(USER, 300)
    check(srv, "K1 long system prompt", k1, "new", 0)
    k2 = k1[:8700] + rng.integers(10, VOCAB, 400).tolist() + [END] + msg(USER, 300)
    check(srv, "K2 differs near its end", k2, "rewind", 8192)

    srv = Server(disk, max_slots=2)  # server restart: only disk checkpoints survive
    c1 = S + msg(USER, 800)
    check(srv, "C1 after restart", c1, "disk root", ROOT)
    s2 = msg(SYS, 900) + msg(USER, 400)  # another harness: different system prompt
    d1 = s2
    check(srv, "D1 other system prompt", d1, "new", 0)
    e1 = msg(SYS, 500) + msg(USER, 200)
    check(srv, "E1 third prompt (evicts C)", e1, "new", 0)
    c2 = c1 + reply(100) + msg(USER, 300)
    check(srv, "C2 after eviction", c2, "disk root", ROOT)
    d2 = d1 + reply(100) + msg(USER, 300)
    check(srv, "D2 after eviction", d2, "new", 0)

gc.disable()  # failures and cancellations must free everything by reference counting alone
with tempfile.TemporaryDirectory() as disk:
    srv = Server(disk)
    f1 = S + msg(USER, 400)
    check(srv, "F1 new session", f1, "new", 0)
    f2 = f1 + reply(300) + msg(USER, 3000)
    tail = len(f1) + 302
    check(srv, "F2 fails in its 3rd chunk", f2, "live", len(f1), fail=(3, "intact"), then=tail)
    check(srv, "F2 retried", f2, "rewind", tail)
    f3 = f2 + reply(100) + msg(USER, 3000)
    check(srv, "F3 fails, KV overwritten", f3, "live", len(f2), fail=(2, "garbage"), then=None)
    check(srv, "F3 retried", f3, "disk root", ROOT)
    f4 = f3 + reply(100) + msg(USER, 2500)
    check(srv, "F4 cancelled after 2 chunks", f4, "live", len(f3), cancel_after=2)
    check(srv, "F4 retried", f4, "live", len(f3) + (2 * CHUNK if INCHUNK_SNAPS else 102 + CHUNK))
    g1 = msg(SYS, 2400) + msg(SYS, 700) + msg(USER, 400)  # new session: root not yet on disk
    check(srv, "G1 fails after its root, KV bad", g1, "new", 0, fail=(4, "garbage"), then=None)
    check(srv, "G1 retried", g1, "new", 0)
    g2 = msg(SYS, 2400) + msg(SYS, 700) + msg(USER, 400)
    check(srv, "G2 fails after its root", g2, "new", 0, fail=(4, "intact"), then=ROOT)
    check(srv, "G2 retried", g2, "rewind", ROOT)
    g3 = g2[:ROOT] + msg(SYS, 600) + msg(USER, 200)  # root was written to disk after G2's retry
    srv = Server(disk)
    check(srv, "G3 after restart", g3, "disk root", ROOT)
gc.enable()

print("PASS" if not failures else f"FAIL: {failures} request(s)")
sys.exit(1 if failures else 0)
