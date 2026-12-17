"""Gated decode for Qwen4 on mlx-vlm 0.8.3: the host reads each step's n-gram rows while the GPU runs.

As shipped, mlx-vlm's n-gram lookup (ple_storage.QuantizedMMapNGramEmbedding) turns the step's ids into NumPy
while the next step's graph is built, so the host waits for the previous step to finish before it builds and
encodes the next one (15.2 ms of host work per step on the M1 Max, Dec 6, with the GPU idle). With `install`:

- a decode step (LanguageModel called with inputs_embeds None and one token) gets a gate kernel (fastq4/gate.py)
  in place of the lookup: the step is built and committed before its input token is known;
- the wrapper around `generate_step` receives each token as mlx-vlm yields it (after mlx-vlm has committed the
  step that consumes it), works out that step's 16 row ids on the host (fastq4/ngram.py HostNGram), reads the
  rows (RowReader) into the gate's slot and publishes the flag, then passes the token on. The GPU waits at the
  gate only for that turnaround.
- prefill and the last prefill step (inputs_embeds given) and speculative decoding take the stock path.

The rows are the stock rows, dequantized per row the same way (group 32, 4 bits, bf16 scales and biases), so
greedy output must be identical to stock; the dev smoke test checks tokens and logprobs.

Requirements, checked by `install`:
- MLX 0.32.5 lets at most 10 counted command buffers be in flight: after each op it schedules, eval_impl waits on
  the host while more are (`wait_for_capacity`). A buffer is counted only when it is committed early for exceeding
  MLX_MAX_OPS_PER_BUFFER dispatches or MLX_MAX_MB_PER_BUFFER of inputs; the buffer left at the end of an eval is not.
  Every buffer of a gated step follows the gate, so a step with 11 or more counted commits makes `async_eval` wait
  for itself before the rows are published, and the gate times out. MLX_MAX_OPS_PER_BUFFER >= MIN_OPS and
  MLX_MAX_MB_PER_BUFFER >= MIN_MB must be set before MLX starts; use RECOMMENDED_OPS (100000), at which a decode step
  makes no counted commit. At 1000 (the setting until 2026-12-09) the margin depends on the step's ops: the Stage 0
  routing tracer's run timed out at 65k (bench/2026-12-09-q4-offload0/diag, one run each: 1000 failed at token 1,548,
  100000 ran all 2,048) and the 200k ladder timed out at 1000 (2026-12-08). bench/2026-12-09-q4-buffers: 100000 is
  identical, decode within noise (4k: 1.000x; 65k: 1.018x slower, A/A spread 2-4 %), prompt and peak unchanged.
- no GPU eval may wait on a committed gated step before its publish: mlx-vlm evaluates the cache state every
  `ar.DEFAULT_CACHE_EVAL_INTERVAL` tokens between commit and yield, so that interval is raised during a gated
  generation and restored after.

During a gated generation the layer's token-history slot (cache[3]) is left alone on the GPU and written from
the host mirror when the generation ends, so a reused cache continues correctly.

A gate that times out (status 0) means the step's rows were wrong; the wrapper raises.

Prefill with large buffers needs `prefill_layer_eval()` as well (see there).

usage (from a bench script, after mlx_vlm.utils.load):
    from fastq4.generate import install, prefill_layer_eval
    prefill_layer_eval()
    ctl = install(model)            # then call mlx_vlm's stream_generate as usual
    ctl.stats()                      # counters since ctl.reset_stats()
"""
import collections
import os
import sys
import time

import mlx.core as mx
import numpy as np

from mlx_vlm.generate import ar, dispatch   # `import mlx_vlm.generate.ar` fails: mlx_vlm.generate is also a function
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpDecoderLayer, Qwen4ExpNGramEmbedding

from .gate import Gate
from .ngram import HostNGram, RowReader

MIN_OPS = 500
RECOMMENDED_OPS = 100_000   # see the requirements note: no counted commit in a decode step
MIN_MB = 10_000
NO_CACHE_EVAL = 10**15

_CTRL = None
_orig_embed = Qwen4ExpNGramEmbedding.__call__
_orig_generate_step = ar.generate_step
_orig_layer = Qwen4ExpDecoderLayer.__call__


class Controller:
    def __init__(self, model):
        mods = [layer.ple.ple_embedding for layer in model.language_model.model.layers
                if getattr(layer, "ple", None) is not None]
        if len(mods) != 1:
            raise RuntimeError(f"expected one PLE layer, found {len(mods)}")
        self.mod = mods[0]
        self.host = HostNGram(self.mod)
        self.reader = RowReader(self.mod.ngram_embedding)
        self.gate = Gate()
        self.active = False     # inside a gated generation
        self.decoding = False   # inside a decode step's forward pass
        self.pending = collections.deque()   # seqs built and committed, waiting for their input token
        self.status = {}        # seq -> the gate kernel's status output
        self.hist = self.cache = self.last_seq = None
        # token embedding rows (fastq4/embedhost.py, table evicted): an EmbedGate at the top of each decode step
        self.embed_gate = None
        self.embed_pending = collections.deque()
        self.embed_status = {}
        self.embed_last = None
        self.saved_interval = ar.DEFAULT_CACHE_EVAL_INTERVAL
        self.reset_stats()

    def reset_stats(self):
        self.n_gated = 0
        self.spins = []          # gate spin iterations per gated step (status - 1)
        self.turnaround = []     # host seconds from receiving a token to the publish
        self.timeouts = 0
        self.unchecked = 0       # gated steps whose output was never consumed (the generation stopped first)
        self.embed_spins = []    # EmbedGate spin iterations per step (embedhost, table evicted)
        self.embed_timeouts = 0

    def stats(self):
        sp = np.array(self.spins or [0])
        ta = np.array(self.turnaround or [0.0]) * 1e3
        return {"gated_steps": self.n_gated, "timeouts": self.timeouts, "unchecked": self.unchecked,
                "spin_median": float(np.median(sp)), "spin_p90": float(np.percentile(sp, 90)),
                "spin_max": int(sp.max()), "turnaround_ms_median": round(float(np.median(ta)), 4),
                "turnaround_ms_p90": round(float(np.percentile(ta, 90)), 4),
                "turnaround_ms_max": round(float(ta.max()), 4), "bytes_read": self.reader.bytes_read,
                "embed_gated": len(self.embed_spins), "embed_timeouts": self.embed_timeouts,
                "embed_spin_median": float(np.median(self.embed_spins)) if self.embed_spins else None,
                "embed_spin_p90": float(np.percentile(self.embed_spins, 90)) if self.embed_spins else None}

    # called by embedhost while a decode step's graph is built with the table evicted (before build: layer 0 first)
    def claim_embed(self, g):
        if self.embed_gate is None:
            self.embed_gate = g
        elif g is not self.embed_gate:
            raise RuntimeError("a second embedding gate")
        seq = Gate.claim()
        self.embed_pending.append(seq)
        return seq

    # called from the patched embedding while a decode step's graph is built
    def build(self, cache):
        if self.hist is None:   # first gated step: nothing gated is in flight yet, so reading the cache is safe
            prev = cache[3] if cache is not None else None
            if prev is None:
                self.hist = (self.host.eos, self.host.eos)
            else:
                h = np.array(prev).reshape(-1)
                if h.size < 2:
                    raise RuntimeError("token history shorter than two tokens")
                self.hist = (int(h[-2]), int(h[-1]))
            self.cache = cache
        elif cache is not self.cache:
            raise RuntimeError("a gated step saw a different cache")
        seq = Gate.claim()
        values, outs = self.gate.lookup(seq)
        self.pending.append(seq)
        self.status[seq] = outs[3]
        self.n_gated += 1
        return values.reshape(1, 1, -1)

    # called by the wrapper with each token mlx-vlm yields
    def token(self, tok, t_recv):
        if self.last_seq is not None:   # the step that produced tok was gated: check its gate
            seq, self.last_seq = self.last_seq, None   # cleared first: end() must not check it again after a raise
            st = int(self.status.pop(seq).item())
            if st == 0:
                self.timeouts += 1
                raise RuntimeError(f"gate timed out on step seq {seq}: its rows were wrong")
            self.spins.append(st - 1)
        if self.embed_last is not None:  # that step's embedding row came through the EmbedGate: check it
            st = int(self.embed_status.pop(self.embed_last).item())
            self.embed_last = None
            if st == 0:
                self.embed_timeouts += 1
                raise RuntimeError("embedding gate timed out: that step's input row was wrong")
            self.embed_spins.append(st - 1)
        if self.embed_pending:           # publish the row first: the GPU waits for it before layer 0
            if len(self.embed_pending) != 1:
                raise RuntimeError(f"{len(self.embed_pending)} embedding gates waiting for one token")
            eseq = self.embed_pending.popleft()
            self.embed_gate.publish_row(eseq, int(tok))
            self.embed_last = eseq
        if not self.pending:
            return                       # the generation ended without building a step on tok
        if len(self.pending) != 1:
            raise RuntimeError(f"{len(self.pending)} gated steps waiting for one token")
        seq = self.pending.popleft()
        h0, h1 = self.hist
        ids = self.host.ids_decode(h0, h1, int(tok))
        self.reader.read(ids, self.gate.slot(seq))
        self.gate.publish(seq)
        self.turnaround.append(time.perf_counter() - t_recv)
        self.hist = (h1, int(tok))
        self.last_seq = seq

    def begin(self):
        self.active, self.decoding = True, False
        self.hist = self.cache = self.last_seq = None
        self.pending.clear()
        self.status.clear()
        self.embed_pending.clear()
        self.embed_status.clear()
        self.embed_last = None
        self.saved_interval = ar.DEFAULT_CACHE_EVAL_INTERVAL
        ar.DEFAULT_CACHE_EVAL_INTERVAL = NO_CACHE_EVAL

    def end(self):
        try:
            while self.embed_pending:    # only after an error: release the GPU (that step's output is discarded)
                self.embed_gate.release(self.embed_pending.popleft())
            while self.pending:          # only after an error: release the GPU (that step's output is discarded)
                seq = self.pending.popleft()
                self.gate.slot(seq)[:] = 0
                self.gate.publish(seq)
            if self.embed_last is not None:
                st = int(self.embed_status.pop(self.embed_last).item())
                if st == 0:
                    self.embed_timeouts += 1
                else:
                    self.embed_spins.append(st - 1)
                self.embed_last = None
            if self.last_seq is not None:   # the last gated step ran (or runs) after the last yield: check it too
                st = int(self.status.pop(self.last_seq).item())
                if st == 0:
                    self.timeouts += 1
                else:
                    self.spins.append(st - 1)
                self.unchecked += 1
                self.last_seq = None
            if self.cache is not None and self.hist is not None:
                self.cache[3] = mx.array([list(self.hist)], dtype=mx.int64)
        finally:
            ar.DEFAULT_CACHE_EVAL_INTERVAL = self.saved_interval
            self.active = self.decoding = False
            self.status.clear()
            self.embed_status.clear()
            self.cache = None   # holding it kept the generation's KV cache alive into the next one (a 32k smoke swapped)


def _embed(self, input_ids, cache):
    c = _CTRL
    if c is None or not c.active or not c.decoding or self is not c.mod or tuple(input_ids.shape) != (1, 1):
        return _orig_embed(self, input_ids, cache)
    return c.build(cache)


def _wrap_lm_call(orig):
    def call(self, inputs, inputs_embeds=None, mask=None, cache=None, **kwargs):
        c = _CTRL
        if (c is not None and c.active and inputs_embeds is None and tuple(getattr(inputs, "shape", ())) == (1, 1)
                and not kwargs.get("return_hidden")):
            c.decoding = True
            try:
                return orig(self, inputs, inputs_embeds, mask, cache, **kwargs)
            finally:
                c.decoding = False
        return orig(self, inputs, inputs_embeds, mask, cache, **kwargs)
    call._fastq4 = True
    return call


def gated_generate_step(*args, **kwargs):
    c = _CTRL
    if c is None or kwargs.get("draft_model") is not None:
        yield from _orig_generate_step(*args, **kwargs)
        return
    c.begin()
    inner = _orig_generate_step(*args, **kwargs)
    try:
        for tok, logprobs in inner:
            c.token(tok, time.perf_counter())
            yield tok, logprobs
    finally:
        try:
            c.end()
        finally:
            inner.close()


def install(model):
    """Patch mlx-vlm in this process (no file is changed) and return the Controller."""
    global _CTRL
    ops = int(os.environ.get("MLX_MAX_OPS_PER_BUFFER", "0") or 0)
    mb = int(os.environ.get("MLX_MAX_MB_PER_BUFFER", "0") or 0)
    if ops < MIN_OPS or mb < MIN_MB:
        raise RuntimeError(f"gated decode needs MLX_MAX_OPS_PER_BUFFER >= {MIN_OPS} and MLX_MAX_MB_PER_BUFFER >= "
                           f"{MIN_MB} set before MLX starts (have {ops}, {mb})")
    if ops < RECOMMENDED_OPS:
        print(f"fastq4.generate: MLX_MAX_OPS_PER_BUFFER={ops} < {RECOMMENDED_OPS}: a long step can exceed MLX's 10 "
              f"counted buffers in flight and time out the gate (see the module note)", file=sys.stderr, flush=True)
    if _CTRL is not None:
        raise RuntimeError("already installed")
    _CTRL = Controller(model)
    Qwen4ExpNGramEmbedding.__call__ = _embed
    cls = type(model.language_model)
    if not getattr(cls.__call__, "_fastq4", False):
        cls.__call__ = _wrap_lm_call(cls.__call__)
    dispatch.generate_step = gated_generate_step
    return _CTRL


def _layer_eval(self, hidden_states, *args, **kwargs):
    out = _orig_layer(self, hidden_states, *args, **kwargs)
    if hidden_states.shape[1] > 1:
        mx.eval(out)
    return out


def prefill_layer_eval():
    """Evaluate each decoder layer's output while more than one token goes through it (prefill chunks).

    With large command buffers (MLX_MAX_OPS/MB_PER_BUFFER) a prefill chunk's temporaries stay alive until its
    buffer completes; the Dec 6 runs swapped or hit Metal OOM in prefill with them. One eval per layer bounds
    that to a layer. Decode (one token) is untouched. Values are the same; only scheduling changes.
    """
    Qwen4ExpDecoderLayer.__call__ = _layer_eval


def set_enabled(on):
    """Gate later generations or not (the patches stay installed; off = the stock path throughout)."""
    if _CTRL is None:
        raise RuntimeError("not installed")
    dispatch.generate_step = gated_generate_step if on else _orig_generate_step
