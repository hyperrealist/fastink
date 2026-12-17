"""OpenAI-compatible HTTP server for Inkling 2 using the fastink decode engine.

    .venv/bin/python -m fastink.server --model models/mlx4 --port 8080

Endpoints: GET /v1/models, GET /health, POST /v1/chat/completions (stream or not),
POST /v1/messages and /v1/messages/count_tokens (Anthropic Messages API, e.g. for Claude Code:
ANTHROPIC_BASE_URL=http://127.0.0.1:8080).
Prefill runs through mlx-vlm (batched); decode runs through the custom Metal engine.
If a new prompt extends the previous prompt (multi-turn chat), only the new suffix is
prefilled.
"""
import os

# One command buffer per decode step is fastest for this engine (measured: 53.5 tok/s at
# 100 MB, ~60 tok/s unbounded). Must be set before mlx is imported. Prefill would then
# hold every intermediate of a chunk alive (OOM / swapping), so prefill forces an eval
# after every decoder layer instead (see _load).
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100000")

import argparse
import gc
import json
import queue
import select
import socket
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import mlx.core as mx

from fastq4 import paths

from . import anthropic_api

MODEL_MSG, THINK, TEXT, END_MSG, EOS, TOOL_JSON = 200001, 200008, 200004, 200010, 200006, 200049
SPECIAL_MIN = 200000
# KV rows reserved for the reply when a request starts; a longer reply grows the buffers as it
# goes (Engine.grow). Reserving max_tokens instead (Claude Code sends 32000) made a 71k-token
# conversation hold a 120k-row cache: +0.67 GiB, part of what ran the GPU out of memory.
DECODE_ROOM = int(os.environ.get("INK_DECODE_ROOM", 4096))
INCHUNK_SNAPS = os.environ.get("INK_INCHUNK_SNAPS", "1") != "0"  # 0: end a chunk at each checkpoint
# While idle, a tiny GPU command this often (s) keeps the GPU powered: after a few seconds idle M1 Max
# powers it down and the next command waits ~200 ms for it (HARDWARE.md "GPU power-down").
KEEPALIVE_EVERY = 0.5
# Prefilling the reply ahead (Worker.predict): seconds of no requests before it starts, by stop reason.
# The next request re-sends the reply (without thinking) and appends a message; prefilling the reply
# while the client is idle takes it off that request's prefill (~2.2 ms per token at 18k context).
PREDICT_DELAY = {"end_turn": 0.3, "tool_use": 1.0}
# Replies shorter than this (tokens, as re-sent) aren't worth it: side requests (auto-mode classifier,
# titles) end in a few words and are followed by more traffic, where a prediction could be in the way.
PREDICT_MIN = 64
# Drafter context rings (Worker._pick_ring): one per conversation the server alternates between, so a
# side request (auto-mode classifier, subagent, title) doesn't empty the main conversation's ring.
# ~43 MB each. With one, the main turn after a side request decoded ~18% slower (2026-12-04).
DRAFT_RINGS = int(os.environ.get("INK_DRAFT_RINGS", 3))


class Cancelled(Exception):
    """The client went away; work done so far stays cached."""


def _drop_traceback(e):
    """Free what a caught exception's frames hold: the failed chunk's arrays, the slot. Otherwise
    they live until Python's cycle collector runs, because the frames reference the job, whose
    done() callback holds the exception. After a GPU out-of-memory error, that memory made the
    client's retries fail the same way within seconds (2026-12-01)."""
    todo, seen = [e], set()
    while todo:
        x = todo.pop()
        if x is None or id(x) in seen:
            continue
        seen.add(id(x))
        traceback.clear_frames(x.__traceback__)  # skips the frame still running (the caller's)
        x.__traceback__ = None
        todo += [x.__cause__, x.__context__]


# ======================================================================================
# Model worker: owns every MLX object; all GPU work happens on this one thread.
# ======================================================================================
class Worker:
    def __init__(self, model_path, max_ctx, prefill_chunk, cache_opts=None):
        # MLX streams are thread-local: load and run everything on the worker thread.
        self.max_ctx = max_ctx
        self.chunk = prefill_chunk
        self.pf_log = bool(os.environ.get("INK_PREFILL_LOG"))
        self.model_id = os.path.basename(os.path.normpath(model_path))
        self.cache_opts = cache_opts
        self.slot = None
        self.pf_open = False  # a prefill into self.slot is under way: its cache is ahead of slot.ids
        self.last_reused = 0
        self.default_effort = (cache_opts or {}).get("effort", "none")
        # Upper bound on the requested thinking effort (Claude Code asks for "high" on every
        # turn). Changeable at runtime: POST /admin/effort {"cap": "max"} (null lifts it).
        self.effort_cap = (cache_opts or {}).get("effort_cap")
        # Speculative decoding (fastink/spec.py): K drafted tokens per round at most; 0 = plain decode.
        self.spec_k = int((cache_opts or {}).get("spec_k", 0))
        self.dr = None
        self.dr_seq = []  # tokens whose drafter context rows are valid, positions [0, len)
        # Plain-step fallback in the spec loop (SpecLoop.fallback). Changeable at runtime, for A/B runs:
        # POST /admin/spec {"fallback": false}; {"draft": false} decodes without the drafter (a plain
        # reference: the GPU's speed drifts with heat, HARDWARE.md "Heat").
        self.spec_fallback = os.environ.get("INK_SPEC_FALLBACK", "1") != "0"
        self.spec_on = True
        self.rings = []   # saved drafter context rings: {"kr", "vr", "rpos", "seq", "used"} (_pick_ring)
        self.rec = None   # telemetry.Recorder (--telemetry)
        self.pf_info = {}  # the last prefill: where it resumed, drafter rows kept, [end, seconds] per chunk
        self.last_spec = None  # SpecLoop.stats() of the last speculative decode
        self.seg = None   # telemetry.Segments of the request being generated (--telemetry)
        self.ring_cur = 0
        # Seconds after a request during which the GPU is kept awake (KEEPALIVE_EVERY); 0 = never.
        self.keepalive = float((cache_opts or {}).get("keepalive", 0))
        self.last_job = time.monotonic()
        # which replies get prefilled ahead: stop reasons in PREDICT_DELAY ("off": none)
        mode = (cache_opts or {}).get("predict", "end_turn")
        self.predict_on = {"off": (), "all": tuple(PREDICT_DELAY)}.get(mode, tuple(mode.split(",")))
        self.pred = None  # the next request's predicted prefix, while it waits (predict, _predict)
        self.submitted = 0  # requests queued so far (predict drops a prediction made stale meanwhile)
        self.last_ahead = False
        self.jobs = queue.Queue()
        self._ready = threading.Event()
        self._load_err = None
        threading.Thread(target=self._loop, args=(model_path,), daemon=True).start()
        self._ready.wait()
        if self._load_err:
            raise self._load_err

    def _load(self, model_path):
        from mlx_vlm.utils import load
        from .engine import Engine

        model, proc = load(model_path)
        self.lm = model.language_model
        self.tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
        self.engine = Engine(self.lm, max_ctx=self.max_ctx)
        mx.set_cache_limit(2 << 30)
        if self.spec_k > 0:
            dpath = (self.cache_opts or {}).get("drafter") or paths.model("dflash2")
            if os.path.exists(os.path.join(dpath, "model.safetensors")):
                from .draft import Drafter
                self.dr = Drafter(self.engine, path=dpath, bits=8)
                print(f"speculative decoding: DFlash2 drafter from {dpath}, up to {self.spec_k} tokens per round",
                      flush=True)
            else:
                print(f"note: no drafter at {dpath}: speculative decoding off", flush=True)
        # Prefill (mlx-vlm) in float16: the M1 GPU has no native bf16 math, so fp16 prefill is
        # ~20% faster (KL vs bf16 ~4e-4). The engine captured its own bf16 arrays above, so
        # decode keeps bit-exact bf16 semantics; only the module's copies are cast (~170 MB).
        pdt = (self.cache_opts or {}).get("prefill_dtype", "float16")
        cache_id = self.model_id
        if pdt == "float16":
            self.lm.set_dtype(mx.float16, predicate=lambda d: d == mx.bfloat16)
            cache_id += "@f16"  # cached states hold fp16 activations; don't mix with bf16 runs
        from .prefix_cache import PrefixStore
        o = self.cache_opts or {}
        self.store = PrefixStore(self.lm, self.engine.vb, mem_gb=o.get("mem_gb", 5.0), disk_dir=o.get("disk_dir"),
                                 disk_gb=o.get("disk_gb", 8.0), model_id=cache_id,
                                 log=lambda m: print(m, flush=True))
        self.store.set_tokens(self.tok.convert_tokens_to_ids("<|end_message|>"),
                              self.tok.convert_tokens_to_ids("<|message_user|>"))
        if self.store.gpu_limit:
            # MLX waits for queued work to free memory before it allocates past this (the working
            # set less INK_GPU_RESERVE_GB), instead of allocating straight into a GPU OOM.
            mx.set_memory_limit(self.store.gpu_limit)
        from . import prefill_attn
        prefill_attn.install()  # bounded-memory long-context prefill attention
        # Commit after each decoder layer during multi-token (prefill) calls: bounds
        # memory despite the unbounded command-buffer setting used for decode. MLX allocates
        # a layer's buffers when it encodes the layer and frees them when the GPU finishes, so
        # how far the CPU runs ahead sets the peak. Full chunks wait for each layer. Short
        # chunks (a reply re-render, a small tool result) run one layer ahead: the GPU never
        # waits for the CPU to encode the next layer (8 tokens 213 -> 124 ms, 128 tokens
        # 574 -> 491 ms at 16k), and at most two layers' buffers exist. Not waiting at all
        # (before 2026-12-02) let the CPU encode all 48 layers first: +7.2 GiB for 212 tokens.
        L = type(self.lm.model.layers[0])
        orig = L.__call__
        ahead_below = int(os.environ.get("INK_PREFILL_LOOKAHEAD_BELOW", 512))
        prev = self._ahead = []  # the previous layer's output: committed, not yet waited for

        from . import prefill_ops
        held = prefill_ops.CAPTURED  # conv windows for an in-chunk checkpoint: evaluate with their layer

        def layer_call(layer, x, *a, **k):
            out = orig(layer, x, *a, **k)
            if held:
                out_ = [out] + held
                held.clear()
            else:
                out_ = out
            if x.shape[1] >= ahead_below:
                mx.eval(out_)
            elif x.shape[1] > 1:
                mx.async_eval(out_)
                if prev:
                    mx.eval(prev.pop())
                prev.append(out)
            return out

        L.__call__ = layer_call

    # ---------------------------------------------------------------- prefill
    def _prefill(self, ids, reserve=0, hints=(), alive=None, ahead=False, ahead_logits=None):
        """Returns (logits for the last prompt token, tokens reused from cache); leaves
        self.slot's cache at the end of the prompt. ahead: a prediction (_predict), which keeps
        the resume points of the prompt it extends (whose last token's logits are ahead_logits)."""
        from . import prefill_ops
        lm = self.lm
        self.engine.vis = None  # engine shares the cache's buffers; release so appends can donate
        self.slot = None
        slot, start = self.store.acquire(ids, len(ids) + reserve)
        self.slot = slot
        self.last_ahead = slot.predicted == start
        if ahead:
            self.store.keep_turn(slot, start, ahead_logits)
        self.pf_open = True  # until commit; if the prefill fails, _recover rolls the slot back
        dr = self.dr
        if dr is not None:
            from .draft import WIN
            from .engine import TAP_VISITS
            from .prefix_cache import _lcp
            # The drafter attends to target features of the last WIN positions. Rows the prefill
            # doesn't recompute (positions < start) come from earlier requests: keep those that
            # belong to this token sequence, drop the rest (they'd mislead the drafter, not break
            # correctness: drafts are only proposals).
            self._pick_ring(ids, start)
            cut = min(_lcp(self.dr_seq, ids), start)
            dr.rpos = mx.where(dr.rpos >= cut, -1, dr.rpos)
            self.dr_seq = list(ids[:cut])
            taps_ids = list(TAP_VISITS) + [len(lm.model.layer_indices)]
            tap_from = len(ids) - WIN
        marks = self.store.marks(ids, start, hints)
        pos = start
        self.pf_info = {"start": start, "dr_keep": cut if dr is not None else None, "chunks": []}
        logits = slot.logits if start == len(ids) else None  # an identical re-send: nothing to prefill
        slot.logits = None
        while pos < len(ids):
            if alive is not None and pos > start and not alive():
                # keep what was computed: the slot's live end is now pos, so a retry resumes here
                self.store.commit(slot, ids[:pos])
                self.pf_open = False
                print(f"[predict] stopped for a request at {pos}/{len(ids)} tokens (kept)" if ahead else
                      f"[cancel] client gone during prefill at {pos}/{len(ids)} tokens (kept)", flush=True)
                raise Cancelled()
            nxt = min(pos + self.chunk, len(ids))
            inner = sorted(m for m in marks if pos < m < nxt)
            # A checkpoint inside the chunk is taken from it (store.split/capture) rather than by
            # ending the chunk there: in a Claude Code turn the tail (start of the last message)
            # follows the re-sent assistant message, ~20-200 tokens that would cost a chunk of
            # their own (a whole pass over the weights, ~0.15-0.25 s). One per chunk.
            if len(inner) > 1 or (inner and not INCHUNK_SNAPS):
                nxt, inner = (inner[1], inner[:1]) if INCHUNK_SNAPS else (inner[0], [])
            split = inner[0] if inner else None
            chunk = ids[pos:nxt]
            last = nxt == len(ids)
            tc = time.perf_counter()
            cap = dr is not None and nxt > tap_from
            try:
                if split is not None:
                    self.store.split(slot, split - pos)
                out = lm(mx.array([chunk]), cache=slot.cache, skip_logits=True, return_hidden=last and not cap,
                         capture_layer_ids=taps_ids if cap else None)
                snap = self.store.capture(slot, split, marks[split], nxt) if split is not None else None
            finally:
                prefill_ops.CAPTURED.clear()
                if split is not None:
                    self.store.unsplit(slot)
            dr_new = snap.arrays() if snap is not None else []  # everything evaluated with the chunk
            if cap:
                taps = mx.concatenate([h[0] for h in out.hidden_states], axis=-1)  # [rows, 4 * D]
                a = max(0, tap_from - pos)
                dr.add_context(taps[a:], pos + a)
                dr_new = dr_new + dr.kr + dr.vr + [dr.rpos]
            if last:
                if cap:  # the last tap is the final normed hidden state
                    normed = out.hidden_states[-1][:, -1:]
                else:
                    normed = lm.model.norm(out.hidden_states[0][:, -1:])
                logits = lm._logits_from_norm(normed)[0, -1, : self.engine.vocab].astype(mx.float32)
                mx.eval(logits, dr_new)
            else:
                mx.eval([c.state for c in slot.cache] + dr_new)
            if snap is not None:
                self.store.add(slot, snap)
            self.pf_info["chunks"].append([nxt, round(time.perf_counter() - tc, 3)])
            if self.pf_log:
                print(f"[prefill] {pos}->{nxt}: {time.perf_counter() - tc:.2f}s "
                      f"(active {mx.get_active_memory() / 2**30:.1f} GiB, cached {mx.get_cache_memory() / 2**30:.1f} GiB)", flush=True)
            pos = nxt
            if pos in marks:
                self.store.checkpoint(slot, pos, marks[pos])
        self.store.commit(slot, ids)
        slot.logits = logits
        self.pf_open = False
        if dr is not None:
            self.dr_seq = list(ids)
        mx.clear_cache()
        self.last_reused = start
        return logits, start

    def _pick_ring(self, ids, start):
        """Make the drafter use the ring that holds the most of the rows this prompt needs (the last
        WIN positions, up to where the prefill resumes), or a free / least recently used one. Rings
        are swapped by reference: nothing is copied."""
        from .draft import WIN
        from .prefix_cache import _lcp
        dr = self.dr
        if not self.rings:
            self.rings.append({"used": 0})
        cur = self.rings[self.ring_cur]  # save the live state (add_context and _prefill rebind arrays)
        cur.update(kr=dr.kr, vr=dr.vr, rpos=dr.rpos, seq=self.dr_seq)
        lo = max(0, len(ids) - WIN)
        gain = [min(_lcp(r["seq"], ids), start) - lo for r in self.rings]
        best = max(range(len(self.rings)), key=lambda i: (gain[i], self.rings[i]["used"]))
        if gain[best] <= 0:  # nothing to reuse: an empty ring, a new one, or the least recently used
            empty = [i for i, r in enumerate(self.rings) if not r["seq"]]
            if empty:
                best = empty[0]
            elif len(self.rings) < max(1, DRAFT_RINGS):
                dr.reset()
                self.rings.append({"kr": dr.kr, "vr": dr.vr, "rpos": dr.rpos, "seq": [], "used": 0})
                best = len(self.rings) - 1
            else:
                best = min(range(len(self.rings)), key=lambda i: self.rings[i]["used"])
        r = self.rings[best]
        dr.kr, dr.vr, dr.rpos, self.dr_seq = r["kr"], r["vr"], r["rpos"], r["seq"]
        r["used"] = max(x["used"] for x in self.rings) + 1
        self.ring_cur = best

    # ---------------------------------------------------------------- sampling
    @staticmethod
    def _sampler(temperature, top_p, top_k):

        def sample(logits):
            if temperature <= 0:
                return mx.argmax(logits).astype(mx.int32).reshape(1)
            lg = logits / temperature
            if top_k and top_k > 0:
                kth = mx.sort(lg)[-top_k]
                lg = mx.where(lg < kth, -mx.inf, lg)
            if top_p < 1.0:
                order = mx.argsort(-lg)
                sl = lg[order]
                probs = mx.softmax(sl)
                cum = mx.cumsum(probs)
                drop = (cum - probs) > top_p
                sl = mx.where(drop, -mx.inf, sl)
                return order[mx.random.categorical(sl)].astype(mx.int32).reshape(1)
            return mx.random.categorical(lg).astype(mx.int32).reshape(1)

        return sample

    @staticmethod
    def _row_sampler(temperature, top_p, top_k):
        """_sampler for a [T, vocab] batch of logits: one token per row, int32 [T]. Plain temperature
        sampling (no top_p / top_k) uses kern_t.gumbel_sample: one kernel, 0.03 ms for 8 rows vs 0.39 ms
        (HARDWARE.md "Sampling"), its noise keyed by position and a per-request seed from mx.random."""
        if temperature > 0 and top_p >= 1.0 and not (top_k and top_k > 0):
            from . import kern_t as KT
            seed = mx.random.randint(0, 1 << 30, (1,)).astype(mx.uint32)   # follows mx.random.seed ("seed")
            isc = mx.array([1.0 / temperature], mx.float32)

            def gsample(lg, pos, te=None):
                return KT.gumbel_sample(lg, pos, seed, isc, te)
            gsample.wants_pos = True
            return gsample

        def sample(lg):
            if temperature <= 0:
                return mx.argmax(lg, axis=-1).astype(mx.int32)
            lg = lg / temperature
            if top_k and top_k > 0:
                kth = mx.topk(lg, top_k, axis=-1).min(axis=-1, keepdims=True)
                lg = mx.where(lg < kth, -mx.inf, lg)
            if top_p < 1.0:
                order = mx.argsort(-lg, axis=-1)
                sl = mx.take_along_axis(lg, order, axis=-1)
                probs = mx.softmax(sl, axis=-1)
                cum = mx.cumsum(probs, axis=-1)
                sl = mx.where((cum - probs) > top_p, -mx.inf, sl)
                j = mx.random.categorical(sl, axis=-1)
                return mx.take_along_axis(order, j[:, None], axis=-1)[:, 0].astype(mx.int32)
            return mx.random.categorical(lg, axis=-1).astype(mx.int32)

        return sample

    # ---------------------------------------------------------------- generation
    def _generate(self, job):
        ids, p = job["ids"], job["params"]
        emit = job["emit"]
        if len(ids) + 1 >= self.max_ctx:
            raise ValueError(f"prompt ({len(ids)} tokens) exceeds max context {self.max_ctx}")
        max_tokens = min(p["max_tokens"], self.max_ctx - len(ids) - 1)
        if p.get("seed") is not None:
            mx.random.seed(int(p["seed"]))
        mx.reset_peak_memory()
        t0, tw = time.perf_counter(), time.time()
        self.last_spec = self.seg = None
        if self.rec is not None:
            from .telemetry import Segments
            self.seg = Segments(self.tok, MODEL_MSG, THINK, TEXT, TOOL_JSON, END_MSG, SPECIAL_MIN)
            emit = self.seg.wrap(emit)
        room = self._room(max_tokens)
        logits, reused = self._prefill(ids, reserve=room, hints=job.get("hints", ()), alive=job.get("alive"))
        ahead = self.last_ahead
        sample = self._sampler(p["temperature"], p["top_p"], p["top_k"])
        eng = self.engine
        eng.load_cache(self.slot.cache, reserve=room)
        t1 = time.perf_counter()
        cur = sample(logits)
        note = ""
        if self.dr is not None and self.spec_on:
            n, finish, note = self._decode_spec(ids, cur, max_tokens, emit, p)
        else:
            n, finish = self._decode_plain(cur, sample, max_tokens, emit)
            if self.seg is not None:
                self.seg.mark(plain=True)
        t2 = time.perf_counter()
        return {"prompt_tokens": len(ids), "cached_tokens": reused, "completion_tokens": n,
                "prefill_s": t1 - t0, "decode_s": t2 - t1, "finish_reason": finish, "spec": note, "ahead": ahead,
                "peak_gb": mx.get_peak_memory() / 1e9, "peak_gib": mx.get_peak_memory() / 2**30,
                "t_start": tw, "queued_s": tw - job.get("t_sub", tw), "max_tokens": max_tokens,
                "temperature": p["temperature"], "pf": self.pf_info, "spec_stats": self.last_spec,
                "content": self.seg.stats() if self.seg is not None else None}

    def record(self, kind, **fields):
        if self.rec is not None:
            self.rec.event(kind, **fields)

    def log_request(self, res, **extra):
        """Telemetry record of a finished request: numbers only."""
        if self.rec is None:
            return
        self.record("request", t_start=round(res["t_start"], 3), queued_s=round(res["queued_s"], 3),
                    prompt=res["prompt_tokens"], cached=res["cached_tokens"], out=res["completion_tokens"],
                    prefill_s=round(res["prefill_s"], 3), decode_s=round(res["decode_s"], 3),
                    ahead=bool(res.get("ahead")), max_tokens=res["max_tokens"], temperature=res["temperature"],
                    peak_gib=round(res["peak_gib"], 2), draft=res["spec_stats"] is not None,
                    fallback=self.spec_fallback, spec=res["spec_stats"], pf=res["pf"], content=res["content"],
                    **extra)

    def _room(self, max_tokens):
        room = min(max_tokens, DECODE_ROOM) + 2  # KV rows for the reply; Engine.step grows past them
        if self.dr is not None:
            room += 2 * (self.spec_k + 1)  # verify writes a round's rows; two rounds can be in flight
        return room

    # ---------------------------------------------------------------- prefilling the reply ahead
    def predict(self, req, blocks, n_prompt, hints, max_tokens, reason):
        """(HTTP thread, after a reply) The client's next request in this conversation re-sends the
        reply, so it starts with this request + the reply as an assistant message, rendered without
        thinking: exactly (tools/predict_test.py). Render that on a thread of its own (the client waits
        for the connection to close) and queue it as a prediction for _predict."""
        if reason not in self.predict_on or reason not in PREDICT_DELAY:
            return
        threading.Thread(target=self._predict_render, args=(req, blocks, n_prompt, hints, max_tokens, reason,
                                                            self.submitted), daemon=True).start()

    def _predict_render(self, req, blocks, n_prompt, hints, max_tokens, reason, seen):
        try:
            ids, _ = anthropic_api.render(self.tok, anthropic_api.with_reply(req, blocks), self.default_effort,
                                          self.effort_cap)
        except Exception:  # noqa: BLE001
            return
        if len(ids) < n_prompt + PREDICT_MIN or len(ids) + 1 >= self.max_ctx or self.submitted != seen:
            return
        delay = PREDICT_DELAY[reason]
        self.pred = {"ids": ids, "base": n_prompt, "hints": hints, "max_tokens": max_tokens, "delay": delay,
                     "due": time.monotonic() + delay}
        self.jobs.put({"wake": True})

    def _predict_due(self):
        p = self.pred
        return None if p is None else max(p["due"], self.last_job + p["delay"])

    def _predict(self, pred):
        """(worker, idle) Prefill the predicted prefix from the live end of the prompt it extends, if that
        conversation is still live, stopping between chunks for any request. The prompt's resume points
        stay (PrefixStore.keep_turn): a next request that doesn't match costs what it would have."""
        from .prefix_cache import _lcp
        ids, base = pred["ids"], pred["base"]
        src = [s for s in self.store.slots if len(s.ids) == base and not s.dirty and _lcp(s.ids, ids) == base]
        if not src:
            return
        t0, tw = time.perf_counter(), time.time()
        try:
            self._prefill(ids, reserve=self._room(pred["max_tokens"]), hints=pred["hints"],
                          alive=lambda: all(j.get("wake") for j in list(self.jobs.queue)), ahead=True,
                          ahead_logits=src[0].logits)
        except Exception as e:  # noqa: BLE001  (Cancelled included)
            failed = not isinstance(e, Cancelled)
            if failed:
                traceback.print_exc()
            _drop_traceback(e)
            self._recover(failed)
            self.record("predict", t_start=round(tw, 3), tokens=len(ids) - base, ctx=len(ids),
                        seconds=round(time.perf_counter() - t0, 3), done=False, failed=failed, pf=self.pf_info)
            return
        self.slot.predicted = len(ids)
        self.slot = None
        print(f"[predict] reply prefilled ahead: {len(ids) - base} tokens in {time.perf_counter() - t0:.2f}s", flush=True)
        self.record("predict", t_start=round(tw, 3), tokens=len(ids) - base, ctx=len(ids),
                    seconds=round(time.perf_counter() - t0, 3), done=True, pf=self.pf_info)

    def _decode_plain(self, cur, sample, max_tokens, emit):
        """Returns (tokens generated, finish reason)."""
        eng = self.engine
        # Keep the GPU fed: the step for token i+1 is queued before token i is read back
        # and parsed/streamed on the CPU.
        nxt = sample(eng.step(cur))
        mx.async_eval(nxt)
        n = 0
        finish = "length"
        while True:
            if n + 2 < max_tokens:
                nxt2 = sample(eng.step(nxt))
                mx.async_eval(nxt2)
            else:
                nxt2 = None
            t = cur.item()
            n += 1
            if t == EOS:
                finish = "stop"
                break
            if emit(t) is False:
                finish = "stop"
                break
            if n >= max_tokens:
                break
            cur, nxt = nxt, nxt2
        return n, finish

    def _decode_spec(self, ids, cur, max_tokens, emit, p):
        """Speculative decode (fastink/spec.py) from the first token `cur`, which follows the prompt.
        Returns (tokens generated, finish reason, a note for the request log)."""
        from .spec import GREEDY_TABLE_BELOW, SpecLoop
        eng = self.engine
        sp = SpecLoop(eng, self.dr, kmax=self.spec_k,   # greedy: which acceptance table dynamic K uses
                      sample=self._row_sampler(p["temperature"], p["top_p"], p["top_k"]),
                      greedy=p["temperature"] <= GREEDY_TABLE_BELOW, fallback=self.spec_fallback,
                      dynamic=os.environ.get("INK_SPEC_DYNAMIC", "1") != "0")
        taken = []

        def take(t):
            taken.append(t)
            if t == EOS or emit(t) is False:
                return "stop"
            return "length" if len(taken) >= max_tokens else None

        first = cur.item()
        finish = take(first)
        seg, nr = self.seg, 0
        if seg is not None:
            seg.mark()
        if finish is None:
            for toks in sp.run(first, eng.pos):
                for t in toks:
                    finish = take(t)
                    if finish:
                        break
                if seg is not None:  # every round read appends to rlog right before it is yielded
                    if len(sp.rlog) > nr:
                        nr = len(sp.rlog)
                        seg.mark(k=sp.rlog[-1][2])
                    else:
                        seg.mark(plain=True)
                if finish:
                    break
            sp.close()
        self.last_spec = sp.stats()
        # drafter context rows hold every token that went through a verify pass: all but the last
        # one taken (rows past them are dropped by the next request's _prefill)
        self.dr_seq = list(ids) + taken[:-1]
        note = " | " + sp.note()
        if os.environ.get("INK_LOOKUP_SHADOW") and sp.rlog:  # measuring: what prompt lookup would add
            from .spec import lookup_shadow
            ls = lookup_shadow(list(ids) + taken, sp.rlog, self.spec_k)
            note += (f" | lookup: {ls['with_proposal']}/{ls['rounds']} rounds with a proposal, tokens drafter "
                     f"{ls['drafter']}, best of both {ls['best_of_both']}, by match length "
                     + " ".join(f">={m}:{v}" for m, v in ls["rules"].items()))
        return len(taken), finish, note

    def _loop(self, model_path):
        try:
            self._load(model_path)
        except Exception as e:  # noqa: BLE001
            self._load_err = e
        self._ready.set()
        tick = mx.zeros((1,))
        while True:
            now = time.monotonic()
            warm = now - self.last_job < self.keepalive
            timeout = KEEPALIVE_EVERY if warm else None
            due = self._predict_due()
            if due is not None:
                timeout = max(0.0, due - now) if timeout is None else min(timeout, max(0.0, due - now))
            try:
                job = self.jobs.get(timeout=timeout)
            except queue.Empty:
                due = self._predict_due()
                if due is not None and time.monotonic() >= due:
                    pred, self.pred = self.pred, None
                    self._predict(pred)
                    self.last_job = time.monotonic()
                elif warm:
                    mx.eval(tick + 1)
                continue
            if job.get("wake"):
                continue
            self.last_job = time.monotonic()
            if job.get("alive") and not job["alive"]():
                job["done"](None, Cancelled())
                continue
            try:
                res = self._generate(job)
            except Exception as e:  # noqa: BLE001  (Cancelled included)
                failed = not isinstance(e, Cancelled)
                if failed:
                    traceback.print_exc()
                _drop_traceback(e)
                self._recover(failed)
                job["done"](None, e)
                continue
            job["done"](res, None)
            try:
                self.store.flush()  # persist new system-prompt checkpoints after replying
            except Exception:  # noqa: BLE001
                traceback.print_exc()
            self.last_job = time.monotonic()

    def _recover(self, failed):
        """After a cancelled or failed request: release what it held, keep its conversation usable."""
        self.engine.vis = None  # the engine shares the slot's KV buffers
        self._ahead.clear()  # a failed chunk's last layer output; don't wait on it next time
        slot, open_ = self.slot, self.pf_open
        self.slot, self.pf_open = None, False
        if not failed:
            return  # cancelled: the slot was committed where prefill stopped
        gc.collect()
        mx.clear_cache()
        note = ""
        if slot is not None and open_:
            # failed mid-prefill: the slot's state is past what it records, maybe half-written
            try:
                at = self.store.rollback(slot)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                self.store.drop(slot)
                at = None
            note = (" | conversation dropped: no intact checkpoint" if at is None
                    else f" | conversation kept up to its checkpoint at {at} tokens")
        print(f"[error] request failed (MLX peak {mx.get_peak_memory() / 2**30:.2f} GiB); now "
              f"{mx.get_active_memory() / 2**30:.2f} GiB active{note}", flush=True)
        self.record("error", peak_gib=round(mx.get_peak_memory() / 2**30, 2),
                    active_gib=round(mx.get_active_memory() / 2**30, 2), kept=note)

    def submit(self, ids, params, emit, hints=(), alive=None, tick=None):
        """Blocks the calling (HTTP) thread until generation finishes. alive() is polled between
        prefill chunks (and before starting); tick() runs every few seconds while waiting
        (keep-alive pings)."""
        box = {}
        ev = threading.Event()

        def done(res, err):
            box["res"], box["err"] = res, err
            ev.set()

        self.submitted += 1
        self.jobs.put({"ids": ids, "params": params, "emit": emit, "done": done, "hints": hints, "alive": alive,
                       "t_sub": time.time()})
        while not ev.wait(5.0):
            if tick is not None:
                tick()
        res, err = box.pop("res"), box.pop("err")
        if err is not None:
            try:
                raise err
            finally:
                err = None  # the traceback holds this frame: no exception <-> frame cycle
        return res


def telemetry_last(msgs):
    from .telemetry import last_message
    try:
        return last_message(msgs)
    except Exception:  # noqa: BLE001  (telemetry must never fail a request)
        return None


# ======================================================================================
# Output parsing: model tokens -> reasoning / content / tool calls
# ======================================================================================
class Parser:
    """Inkling 2 output: <|message_model|>[name]<|content_thinking|>...<|end_message|>
    <|message_model|><|content_text|>...<|end_message|> and tool calls as
    <|message_model|>NAME<|content_invoke_tool_json|>{"name":..,"args":{..}}<|end_message|>."""

    def __init__(self, tok, on_delta):
        self.tok = tok
        self.on_delta = on_delta  # (kind, text) kind in reasoning|content|tool
        self.kind = None          # current segment kind
        self.seg = []             # token ids of current segment not yet emitted
        self.header = []
        self.tool_buf = []
        self.tool_calls = []
        self.text = {"reasoning": "", "content": ""}

    def _flush(self, final=False):
        if not self.seg or self.kind not in ("reasoning", "content"):
            return
        s = self.tok.decode(self.seg)
        if s.endswith("�") and not final:
            return
        self.seg = []
        self.text[self.kind] += s
        self.on_delta(self.kind, s)

    def feed(self, t):
        if t >= SPECIAL_MIN:
            if t == MODEL_MSG:
                self._flush(True)
                self.kind, self.header = "header", []
            elif t == THINK:
                self.kind = "reasoning"
            elif t == TEXT:
                self.kind = "content"
            elif t == TOOL_JSON:
                self.kind, self.tool_buf = "tool", []
            elif t == END_MSG:
                self._flush(True)
                if self.kind == "tool":
                    self._finish_tool()
                self.kind = None
            return
        if self.kind == "header":
            self.header.append(t)
        elif self.kind == "tool":
            self.tool_buf.append(t)
        elif self.kind in ("reasoning", "content"):
            self.seg.append(t)
            self._flush()
        elif self.kind is None:  # stray text outside a message: treat as content
            self.kind = "content"
            self.seg.append(t)
            self._flush()

    def _finish_tool(self):
        raw = self.tok.decode(self.tool_buf)
        name = self.tok.decode(self.header).strip()
        try:
            obj = json.loads(raw)
            name = obj.get("name", name)
            args = obj.get("args", obj.get("arguments", {}))
        except json.JSONDecodeError:
            args = raw
        tc = {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
              "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}
        self.tool_calls.append(tc)
        self.on_delta("tool", tc)

    def close(self):
        self._flush(True)


class StopText:
    """Stop sequences over streamed text. Text that could still be the start of a stop sequence is held
    back until it can't be, so no part of a matched stop sequence reaches the client: both APIs return
    only the text before it."""

    def __init__(self, stops):
        self.stops = [x for x in stops if x]
        self.held = ""
        self.hit = None

    def feed(self, val):
        """-> the part of (held text + val) that is safe to send now. Sets .hit on a match."""
        s = self.held + val
        best = None
        for sq in self.stops:
            i = s.find(sq)
            if i >= 0 and (best is None or i < best[0]):
                best = (i, sq)
        if best is not None:
            self.hit, self.held = best[1], ""
            return s[:best[0]]
        keep = 0
        for sq in self.stops:
            for k in range(min(len(sq) - 1, len(s)), keep, -1):
                if s.endswith(sq[:k]):
                    keep = k
                    break
        self.held = s[len(s) - keep:] if keep else ""
        return s[:len(s) - keep]

    def release(self):
        out, self.held = self.held, ""
        return out


def text_only(ids, effort):
    """Thinking disabled (effort "none"): open the reply as text, as the APIs specify. The template only
    sets an effort level; at level 0 the model still writes a short thinking block first, which
    overran the auto-mode classifier's 64-token stage-1 replies (CLAUDE_CODE.md, Auto mode)."""
    return ids + [MODEL_MSG, TEXT] if effort == "none" else ids


# ======================================================================================
# HTTP layer
# ======================================================================================
def canonicalize_messages(msgs):
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("content") is None:
            m["content"] = ""
        tcs = m.get("tool_calls")
        if tcs:
            fixed = []
            for tc in tcs:
                tc = json.loads(json.dumps(tc))
                fn = tc.get("function", {})
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"] or "{}")
                    except json.JSONDecodeError:
                        fn["arguments"] = {"_raw": fn["arguments"]}
                fixed.append(tc)
            m["tool_calls"] = fixed
        # accept the "reasoning" alias some clients send back
        if "reasoning" in m and "reasoning_content" not in m:
            m["reasoning_content"] = m.pop("reasoning")
        out.append(m)
    return out


def make_handler(worker):
    # Another model's chat format (fastink.server_q4.Dialect): render(request) -> (ids, hints), parser(on_delta, hints)
    dialect = getattr(worker, "dialect", None)
    sampling = getattr(worker, "sampling", {})  # the model's defaults for top_p / top_k a request leaves unset

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _gone(self):
            """True once the client has closed its end (EOF readable on the socket)."""
            try:
                r, _, _ = select.select([self.connection], [], [], 0)
                return bool(r) and self.connection.recv(1, socket.MSG_PEEK) == b""
            except OSError:
                return True

        def _route(self):
            return urlsplit(self.path).path.rstrip("/")

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            if self._route() in ("/v1/models", "/models"):
                self._json(200, {"object": "list", "data": [
                    {"id": worker.model_id, "object": "model", "owned_by": "local", "created": 0}]})
            elif self._route() == "/admin/effort":
                self._json(200, {"effort_cap": worker.effort_cap, "default_effort": worker.default_effort})
            elif self._route() == "/admin/spec":
                self._json(200, {"draft": worker.spec_on, "fallback": worker.spec_fallback})
            elif self._route() == "/health":
                self._json(200, {"status": "ok"})
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            route = self._route()
            if route == "/admin/effort":
                return self._effort()
            if route == "/admin/spec":
                return self._spec()
            if route in ("/v1/messages", "/messages"):
                return self._messages()
            if route in ("/v1/messages/count_tokens", "/messages/count_tokens"):
                return self._count_tokens()
            if route not in ("/v1/chat/completions", "/chat/completions"):
                return self._json(404, {"error": {"message": "not found"}})
            return self._chat()

        def _effort(self):
            """Set the thinking-effort cap: {"cap": "medium"} or {"cap": null} (no cap)."""
            try:
                cap = self._body().get("cap")
                if cap is not None and cap not in anthropic_api.EFFORTS:
                    raise ValueError(f"cap must be one of {anthropic_api.EFFORTS} or null")
            except Exception as e:  # noqa: BLE001
                return self._json(400, {"error": {"message": str(e)}})
            worker.effort_cap = cap
            print(f"[effort] cap set to {cap}", flush=True)
            worker.record("admin", effort_cap=cap)
            self._json(200, {"effort_cap": cap, "default_effort": worker.default_effort})

        def _spec(self):
            """Speculative decoding settings, for A/B runs: {"fallback": false} turns the plain-step
            fallback off, {"draft": false} decodes plain (no drafter)."""
            try:
                body = self._body()
                keys = {"draft": "spec_on", "fallback": "spec_fallback"}
                if not body or set(body) - set(keys) or not all(isinstance(v, bool) for v in body.values()):
                    raise ValueError("expected {\"draft\": bool, \"fallback\": bool} (either or both)")
            except Exception as e:  # noqa: BLE001
                return self._json(400, {"error": {"message": str(e)}})
            for k, v in body.items():
                setattr(worker, keys[k], v)
            state = {"draft": worker.spec_on, "fallback": worker.spec_fallback}
            print(f"[spec] {state}", flush=True)
            worker.record("admin", **state)
            self._json(200, state)

        # ------------------------------------------------------------ Anthropic Messages
        def _body(self):
            return json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")

        def _aerr(self, code, kind, msg):
            self._json(code, {"type": "error", "error": {"type": kind, "message": msg}})

        def _count_tokens(self):
            try:
                if dialect is not None:
                    ids, _ = dialect.anthropic(self._body(), worker.default_effort, worker.effort_cap)
                else:
                    ids, _ = anthropic_api.render(worker.tok, self._body(), worker.default_effort, worker.effort_cap)
            except Exception as e:  # noqa: BLE001
                return self._aerr(400, "invalid_request_error", f"bad request: {e}")
            self._json(200, {"input_tokens": len(ids)})

        def _messages(self):
            try:
                req = self._body()
                if dialect is not None:
                    ids, hints = dialect.anthropic(req, worker.default_effort, worker.effort_cap)
                else:
                    ids, hints = anthropic_api.render(worker.tok, req, worker.default_effort, worker.effort_cap)
                    ids = text_only(ids, anthropic_api.cap_effort(anthropic_api.effort_for(req, worker.default_effort),
                                                                  worker.effort_cap))
                if os.environ.get("INK_DUMP"):  # debugging: keep each request's body and token ids
                    os.makedirs(os.environ["INK_DUMP"], exist_ok=True)
                    with open(os.path.join(os.environ["INK_DUMP"], f"{time.time():.3f}.json"), "w") as f:
                        json.dump({"req": req, "ids": ids}, f)
            except Exception as e:  # noqa: BLE001
                return self._aerr(400, "invalid_request_error", f"bad request: {e}")
            params = {"temperature": float(req["temperature"]) if req.get("temperature") is not None else 1.0,
                      "top_p": float(req.get("top_p") or sampling.get("top_p", 1.0)),
                      "top_k": int(req.get("top_k") or sampling.get("top_k", 0)),
                      "max_tokens": int(req.get("max_tokens") or 4096), "seed": None}
            stops = list(req.get("stop_sequences") or [])
            model = req.get("model") or worker.model_id
            mid = "msg_" + uuid.uuid4().hex[:24]
            stream = bool(req.get("stream"))
            lock = threading.Lock()
            state = {"alive": True, "stop_seq": None, "n": 0}
            stopper = StopText(stops)

            def send_event(ev, obj):
                if not stream or not state["alive"]:
                    return
                with lock:
                    try:
                        self.wfile.write(f"event: {ev}\ndata: {json.dumps(obj)}\n\n".encode())
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        state["alive"] = False

            def alive():
                if state["alive"] and self._gone():
                    state["alive"] = False
                return state["alive"]

            def on_delta(kind, val):
                if stopper.hit:  # nothing after a stop sequence (e.g. text the parser flushes on close)
                    return
                if stopper.stops:
                    if kind == "content":
                        val = stopper.feed(val)
                        state["stop_seq"] = stopper.hit
                    elif stopper.held:  # a new segment: the held text can't be followed by the rest
                        st.delta("content", stopper.release())
                if val:
                    st.delta(kind, val)

            parser = dialect.parser(on_delta, hints) if dialect is not None else Parser(worker.tok, on_delta)

            def emit(t):
                parser.feed(t)
                state["n"] += 1
                if not stream and state["n"] % 16 == 0:
                    alive()
                return state["alive"] and state["stop_seq"] is None

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
            st = anthropic_api.Stream(send_event, mid, model, len(ids))
            if stream:  # ping right away and while prefill runs, so clients don't time out on long prompts
                send_event("ping", {"type": "ping"})

            def tick():
                if stream:
                    send_event("ping", {"type": "ping"})
                else:
                    alive()

            try:
                res = worker.submit(ids, params, emit, hints=hints, alive=alive, tick=tick)
            except Cancelled:
                self.close_connection = True
                return
            except Exception as e:  # noqa: BLE001
                et = getattr(e, "error_type", "api_error")    # e.g. fastq4.elastic.ContextFull: 400
                if stream:
                    send_event("error", {"type": "error", "error": {"type": et, "message": str(e)}})
                    self.close_connection = True
                    return
                return self._aerr(getattr(e, "http_status", 500), et, str(e))
            parser.close()
            if stopper.held:
                st.delta("content", stopper.release())
            if parser.tool_calls:
                reason = "tool_use"
            elif state["stop_seq"] is not None:
                reason = "stop_sequence"
            elif res["finish_reason"] == "length":
                reason = "max_tokens"
            else:
                reason = "end_turn"
            usage = {"input_tokens": res["prompt_tokens"] - res["cached_tokens"],
                     "cache_read_input_tokens": res["cached_tokens"], "cache_creation_input_tokens": 0,
                     "output_tokens": res["completion_tokens"]}
            st.finish(reason, state["stop_seq"], usage)
            if state["alive"] and req.get("tools"):
                # Claude Code's side requests (auto-mode classifier, titles, summaries) have no tools, and
                # their replies never come back as a conversation turn: nothing to prefill ahead.
                worker.predict(req, st.blocks, len(ids), hints, params["max_tokens"], reason)
            tps = res["completion_tokens"] / max(res["decode_s"], 1e-9)
            eff = anthropic_api.cap_effort(anthropic_api.effort_for(req, worker.default_effort), worker.effort_cap)
            shown = hints.get("marks") if isinstance(hints, dict) else hints
            print(f"[{mid}] anthropic prompt {res['prompt_tokens']} (cached {res['cached_tokens']}"
                  f"{', reply prefilled ahead' if res.get('ahead') else ''}, hints {shown}, effort {eff}) "
                  f"prefill {res['prefill_s']:.2f}s | gen {res['completion_tokens']} @ {tps:.1f} tok/s | {reason}"
                  f"{res.get('spec', '')} | MLX peak {res['peak_gib']:.1f} GiB",
                  flush=True)
            worker.log_request(res, api="anthropic", stop=reason, effort=eff, tools=len(req.get("tools") or []),
                               stream=bool(stream), last=telemetry_last(req.get("messages")))
            if stream:
                self.close_connection = True
                return
            self._json(200, {"id": mid, "type": "message", "role": "assistant", "model": model,
                             "content": [b for b in st.blocks if b.get("type") != "text" or b["text"]],
                             "stop_reason": reason, "stop_sequence": state["stop_seq"],
                             "usage": usage})

        # ------------------------------------------------------------ OpenAI chat completions
        def _chat(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                msgs = canonicalize_messages(req["messages"])
                kw = {}
                if req.get("tools"):
                    kw["tools"] = req["tools"]
                eff = anthropic_api.cap_effort(req.get("reasoning_effort"), worker.effort_cap)
                if eff is not None:
                    kw["reasoning_effort"] = eff
                hints = ()
                if dialect is not None:
                    ids, hints = dialect.openai(req, msgs, worker.effort_cap)
                else:
                    ids = text_only(anthropic_api.render_chat(worker.tok, msgs, **kw), eff)
            except Exception as e:  # noqa: BLE001
                return self._json(400, {"error": {"message": f"bad request: {e}"}})
            params = {
                "temperature": float(req.get("temperature", 1.0) if req.get("temperature") is not None else 1.0),
                "top_p": float(req.get("top_p") or sampling.get("top_p", 1.0)),
                "top_k": int(req.get("top_k") or sampling.get("top_k", 0)),
                "max_tokens": int(req.get("max_completion_tokens") or req.get("max_tokens") or 4096),
                "seed": req.get("seed"),
            }
            stops = req.get("stop") or []
            if isinstance(stops, str):
                stops = [stops]
            rid = "chatcmpl-" + uuid.uuid4().hex[:24]
            created = int(time.time())
            stream = bool(req.get("stream"))
            state = {"alive": True, "stopped": False, "tc_index": 0}
            stopper = StopText(stops)

            def chunk(delta, finish=None):
                return {"id": rid, "object": "chat.completion.chunk", "created": created,
                        "model": worker.model_id,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

            def send(obj):
                if not state["alive"]:
                    return
                try:
                    self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    state["alive"] = False

            def on_delta(kind, val):
                if kind == "content" and stops:
                    full = parser.text["content"]
                    for s in stops:
                        i = full.find(s)
                        if i >= 0:
                            parser.text["content"] = full[:i]
                            state["stopped"] = True
                            break
                if not stream or stopper.hit:  # nothing after a stop sequence
                    return
                if stopper.stops:
                    if kind == "content":
                        val = stopper.feed(val)
                    elif stopper.held:  # a new segment: the held text can't be followed by the rest
                        send(chunk({"content": stopper.release()}))
                if not val:
                    return
                if kind == "tool":
                    d = dict(val)
                    d["index"] = state["tc_index"]
                    state["tc_index"] += 1
                    send(chunk({"tool_calls": [d]}))
                else:
                    send(chunk({"reasoning_content" if kind == "reasoning" else "content": val}))

            parser = dialect.parser(on_delta, hints) if dialect is not None else Parser(worker.tok, on_delta)

            def emit(t):
                parser.feed(t)
                return state["alive"] and not state["stopped"]

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                send(chunk({"role": "assistant", "content": ""}))
            lock = threading.Lock()

            def alive():
                if state["alive"] and self._gone():
                    state["alive"] = False
                return state["alive"]

            def tick():
                if stream:
                    with lock:
                        try:
                            self.wfile.write(b": ping\n\n")
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            state["alive"] = False
                else:
                    alive()

            try:
                res = worker.submit(ids, params, emit, hints=hints, alive=alive, tick=tick)
            except Cancelled:
                self.close_connection = True
                return
            except Exception as e:  # noqa: BLE001
                if stream:
                    send({"error": {"message": str(e)}})
                    self.close_connection = True
                    return
                return self._json(getattr(e, "http_status", 500), {"error": {"message": str(e),
                                                                             "type": getattr(e, "error_type", None)}})
            parser.close()
            if stream and stopper.held and not state["stopped"]:
                send(chunk({"content": stopper.release()}))
            finish = "tool_calls" if parser.tool_calls else ("stop" if state["stopped"] else res["finish_reason"])
            tps = res["completion_tokens"] / max(res["decode_s"], 1e-9)
            usage = {"prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"],
                     "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                     "prompt_tokens_details": {"cached_tokens": res["cached_tokens"]},
                     "timings": {"prefill_s": round(res["prefill_s"], 3), "decode_s": round(res["decode_s"], 3),
                                 "decode_tok_per_s": round(tps, 2), "peak_gpu_gb": round(res["peak_gb"], 2)}}
            print(f"[{rid}] prompt {res['prompt_tokens']} (cached {res['cached_tokens']}) "
                  f"prefill {res['prefill_s']:.2f}s | gen {res['completion_tokens']} @ {tps:.1f} tok/s | {finish}{res.get('spec', '')}"
                  f" | MLX peak {res['peak_gib']:.1f} GiB",
                  flush=True)
            worker.log_request(res, api="openai", stop=finish, tools=len(req.get("tools") or []), stream=bool(stream),
                               last=telemetry_last(req.get("messages")))
            if stream:
                send(chunk({}, finish))
                if req.get("stream_options", {}).get("include_usage"):
                    send({"id": rid, "object": "chat.completion.chunk", "created": created,
                          "model": worker.model_id, "choices": [], "usage": usage})
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                self.close_connection = True
            else:
                msg = {"role": "assistant", "content": parser.text["content"]}
                if parser.text["reasoning"]:
                    msg["reasoning_content"] = parser.text["reasoning"]
                if parser.tool_calls:
                    msg["tool_calls"] = parser.tool_calls
                self._json(200, {"id": rid, "object": "chat.completion", "created": created,
                                 "model": worker.model_id,
                                 "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                                 "usage": usage})

    return H


TUNED_FOR = ("Apple M1 Max", 32)  # GPU and memory (GB) the kernels and defaults were tuned on


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=paths.model("mlx4"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--max-ctx", type=int, default=204800)
    ap.add_argument("--prefill-chunk", type=int, default=1024)
    ap.add_argument("--cache-gb", type=float, default=5.0,
                    help="memory budget for cached conversations + checkpoints (incl. the active one)")
    ap.add_argument("--cache-dir", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache"),
                    help="where system-prompt checkpoints are saved ('' to disable)")
    ap.add_argument("--disk-cache-gb", type=float, default=8.0)
    ap.add_argument("--prefill-dtype", default="float16", choices=["float16", "bfloat16"],
                    help="activation dtype for prompt processing (decode is always bf16)")
    ap.add_argument("--wired-gb", type=float, default=-1,
                    help="GPU memory MLX keeps wired (unswappable): -1 = the GPU's recommended working "
                         "set (default), 0 = off")
    ap.add_argument("--max-effort", default="medium",
                    help="cap on requested thinking effort ('' for none); change at runtime with "
                         "POST /admin/effort {\"cap\": ...}")
    ap.add_argument("--anthropic-effort", default="none",
                    help="thinking effort for /v1/messages requests that set neither thinking nor an effort "
                         "(none..max). Default none: no thinking, as on the Anthropic API. Claude Code sets "
                         "thinking on its main requests; its auto-mode classifier fallback and side requests "
                         "don't, and expect a direct answer")
    ap.add_argument("--spec-k", type=int, default=7,
                    help="speculative decoding with the DFlash2 drafter: at most this many drafted tokens per "
                         "round (adaptive below it); 0 = plain decode")
    ap.add_argument("--drafter", default=paths.model("dflash2"), help="DFlash2 drafter checkpoint directory")
    ap.add_argument("--predict", default="end_turn",
                    help="prefill a reply ahead of the client's next request, which re-sends it: after replies "
                         "that end the turn (end_turn), also after tool calls (all: end_turn,tool_use), or off")
    ap.add_argument("--telemetry", default="",
                    help="directory for local telemetry (fastink/telemetry.py): GPU clock, power and temperatures "
                         "every second, and timings per request; numbers only, no text. '' (default) = off")
    ap.add_argument("--gpu-keepalive", type=float, default=600,
                    help="seconds after a request to keep the GPU from powering down (a tiny kernel every "
                         f"{KEEPALIVE_EVERY} s; saves ~0.2 s on the next request); 0 = off")
    a = ap.parse_args()
    info = mx.device_info()
    gpu, mem_gb = info.get("device_name", "unknown GPU"), info.get("memory_size", 0) / 2**30
    if (gpu, round(mem_gb)) != TUNED_FOR:
        # Everything still works; the kernel layouts and memory defaults just may not be the best
        # choice here, and --cache-gb probably wants changing (fastink/HARDWARE.md has the checklist).
        print(f"note: fastink was tuned on an {TUNED_FOR[0]} with {TUNED_FOR[1]} GB; this is an {gpu} with "
              f"{mem_gb:.0f} GB. See fastink/HARDWARE.md, 'Moving to a new Mac'.", flush=True)
    if a.wired_gb != 0:
        # Keep MLX buffers (weights, KV cache) wired so macOS can't compress or swap them when other
        # apps want memory. Unwired, cold MoE experts got paged out and prefill chunks stalled at
        # random (same 1k-token chunk: 2.6-7.9 s unwired, 2.6-3.2 s wired; tools/chunk_trace.py).
        lim = mx.device_info()["max_recommended_working_set_size"] if a.wired_gb < 0 else int(a.wired_gb * 2**30)
        mx.set_wired_limit(lim)
        print(f"wired limit {lim / 2**30:.1f} GiB", flush=True)
    print("loading model...", flush=True)
    worker = Worker(a.model, a.max_ctx, a.prefill_chunk,
                    {"mem_gb": a.cache_gb, "disk_dir": a.cache_dir or None, "disk_gb": a.disk_cache_gb,
                     "effort": a.anthropic_effort, "effort_cap": a.max_effort or None, "prefill_dtype": a.prefill_dtype,
                     "spec_k": a.spec_k, "drafter": a.drafter, "keepalive": a.gpu_keepalive, "predict": a.predict})
    if a.telemetry:
        import atexit
        import subprocess
        from . import telemetry
        rec = telemetry.Recorder(a.telemetry)
        rec.start_sampler()
        atexit.register(rec.stop)
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        git = subprocess.run(["git", "-C", root, "describe", "--always", "--dirty"], capture_output=True, text=True)
        import mlx_vlm
        rec.event("start", args=vars(a), env={k: v for k, v in os.environ.items() if k.startswith("INK_")},
                  git=git.stdout.strip(), mlx=mx.__version__, mlx_vlm=getattr(mlx_vlm, "__version__", None),
                  gpu=gpu, mem_gb=round(mem_gb))
        worker.rec = rec
        print(f"telemetry: recording into {rec.dir}", flush=True)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(worker))
    print(f"serving {worker.model_id} on http://{a.host}:{a.port}/v1 (OpenAI) and /v1/messages (Anthropic)",
          flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
