"""Per-layer evaluation in Qwen4 prompt chunks: the same kernels on the same inputs, so the output must be bit-identical
to the engine without this; only the point where MLX evaluates moves. It lowers the memory a prompt chunk needs.

Why (bench/2026-12-08-q4-memprof, pre-registered, measured on the M1 Max with engine X):
- mlx-vlm builds a whole 2,048-token chunk as one graph and evaluates only the caches' state at its end. MLX frees a
  buffer when the command buffer that last used it completes, and the host encodes far ahead of the GPU, so buffers of
  many layers are alive together (a synthetic graph showed the same: 2.54 GB for one eval, 0.19 GB with an eval per
  layer).
- Stock's GDN conv state is mx.contiguous(conv_input[:, -3:]) (ArraysCache.update_window), lazy until that end, so
  each GDN layer's (1, 2051, 8192) bf16 conv input (33.6 MB) stays alive through the pass.
Evaluating each decoder layer's output and its cache state as it is built ("layer") cut the chunk transient from
2.06 / 2.12 / 2.47 GB to 0.89 / 1.18 / 1.53 GB (the absolute peak by 0.94 GB at 32k and 64k), tokens and logprob
hashes identical, prompt tok/s -1.2 / -0.1 / -1.6% at 8k / 32k / 64k (two runs each against two controls; A/A spread
0.01 / 0.21 / 0.12%). "pipe" (async_eval of each layer, then a wait for the previous one) cut 0.90-0.97 GB at
+0.6 / +0.2 / -1.5%.

What is evaluated, in batch-1 passes of at least MIN_T tokens (prompt chunks; decode and verify blocks are untouched):
- before a layer ("layer" only): its inputs; for layers after the first these are already evaluated;
- after a layer: its output and the state of the cache objects passed to it. When fastq4.fused keeps the output as a
  lazy injection that the next layer takes in parts (hyper, branch, w), the parts are evaluated, not the injection,
  so the fused path is kept. The last layer's output is not evaluated: in a prompt chunk it feeds only the logits,
  which mlx-vlm does not evaluate, so without this it is never computed either.
This is the instrument's code (bench/2026-12-08-q4-memprof/q4memprof.py, modes layer and pipe) without the records.

Install after every other fastq4 install that replaces Qwen4ExpDecoderLayer.__call__ (fused's), so this wraps them.
check: fastq4/check_pfsched.py (bitwise against the engine without this module, and the chunk peak).
usage: from fastq4 import pfsched
       pfsched.install(model, mode="layer")   # or "pipe"; set_enabled(False) to switch it off; STATS counts calls
"""
import mlx.core as mx
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpDecoderLayer

from . import fused

MIN_T = 64
MODES = ("layer", "pipe")

_S = {"mode": None, "on": False, "lidx": {}, "n_layers": 0, "prev": None}
STATS = {"layers": 0, "passes": 0, "skipped": 0}
_orig = None


def _arrays(x):
    if isinstance(x, mx.array):
        return [x]
    if isinstance(x, (list, tuple)):
        return [a for v in x for a in _arrays(v)]
    if isinstance(x, dict):
        return [a for v in x.values() for a in _arrays(v)]
    return []


def _pending_parts(x):
    p = fused._pending[0]
    if p is not None and p[0] is x:
        return [v for v in p[1:] if isinstance(v, mx.array)]
    return None


def _cache_arrays(a, k):
    out = []
    for o in list(a) + list(k.values()):
        if o is None or isinstance(o, (mx.array, list, tuple, dict, str, int, float)):
            continue
        if hasattr(o, "state") and (hasattr(o, "offset") or hasattr(o, "cache")):
            out += _arrays(o.state)
    return out


def _ins(a, k):
    parts = _pending_parts(a[0]) if a else None
    return (parts if parts is not None else _arrays(a[:1])) + _arrays(list(a[1:])) + _arrays(k)


def _outs(out, a, k, layer):
    if layer == _S["n_layers"] - 1:
        return _cache_arrays(a, k)
    parts = _pending_parts(out)
    return (parts if parts is not None else _arrays(out)) + _cache_arrays(a, k)


def _call(self, *a, **k):
    x = a[0] if a else None
    if (not _S["on"] or not isinstance(x, mx.array) or x.ndim < 3 or x.shape[0] != 1 or x.shape[1] < MIN_T):
        return _orig(self, *a, **k)
    layer = _S["lidx"].get(id(self))
    if layer is None:
        STATS["skipped"] += 1
        return _orig(self, *a, **k)
    if layer == 0:
        _S["prev"] = None
        STATS["passes"] += 1
    STATS["layers"] += 1
    if _S["mode"] == "layer":
        mx.eval(_ins(a, k))
        out = _orig(self, *a, **k)
        mx.eval(_outs(out, a, k, layer))
        return out
    out = _orig(self, *a, **k)
    cur = _outs(out, a, k, layer)
    mx.async_eval(cur)
    if _S["prev"] is not None:
        mx.eval(_S["prev"])   # already scheduled: waits for the previous layer's work
    _S["prev"] = None if layer == _S["n_layers"] - 1 else cur
    return out


def install(model, mode="layer"):
    global _orig
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} not in {MODES}")
    layers = model.language_model.model.layers
    _S["lidx"] = {id(layer): i for i, layer in enumerate(layers)}
    _S["n_layers"] = len(layers)
    _S["mode"] = mode
    _S["on"] = True
    _S["prev"] = None
    if _orig is None:
        _orig = Qwen4ExpDecoderLayer.__call__
        Qwen4ExpDecoderLayer.__call__ = _call


def set_enabled(on):
    _S["on"] = bool(on)
    _S["prev"] = None


def uninstall():
    global _orig
    if _orig is not None:
        Qwen4ExpDecoderLayer.__call__ = _orig
        _orig = None
    _S["on"] = False
    _S["prev"] = None


def reset_stats():
    for key in STATS:
        STATS[key] = 0
