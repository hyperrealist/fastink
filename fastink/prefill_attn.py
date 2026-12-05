"""Bounded-memory prefill attention for Inkling 2 global layers.

Stock mlx-vlm materialises a [1, 48, L, S+1] additive bias (relative-position band
plus the per-query sink logit) and hands it to SDPA. At 64k context and 1024-token
prefill chunks that's ~6.4 GB per tensor, plus a concatenated copy, which is what
pushed long prompts into swap.

Here the keys are split into
  * a "far" region (every query in the chunk is >= REL_EXTENT tokens away, so the
    bias is exactly 0 and nothing is masked): plain QK^T in fixed-size key blocks, and
  * a "near" band (the last L + REL_EXTENT - 1 keys): small additive mask built with
    mlx-vlm's own kernel,
merged with an online (flash-style) softmax that starts from the sink logit
(sink = zero key/value with its own logit, so it only adds to the denominator).
Peak transient memory is O(L * block) instead of O(L * S).

By default (INK_PF_BAND=1) both layer kinds go through one fused Metal kernel instead
(band_attn.py): global layers read the k8v8 cache directly, and sliding layers (chunks of
at least INK_PF_BAND_MIN tokens) skip the stock mask + SDPA. The MLX-op path above stays
as the fallback for a 4-bit-V cache and INK_PF_BAND=0.

install() also installs prefill_ops (fused kernels for the residual mixing, loop controllers and short
convolutions) unless INK_PF_OPS=0, and prefill_moe (grouped NVFP4 expert GEMMs for chunks of more than
8 tokens) unless INK_PF_MOE=0.
"""
import os

import mlx.core as mx

from . import band_attn as BA
from . import kern as K

from mlx_vlm.models.cache import AttentionSinkKVCache, BatchRotatingKVCache, RotatingKVCache
from mlx_vlm.models.inkling.language import banded_additive_mask
from mlx_vlm.models.inkling2 import language as L2

MIN_KEYS = int(os.environ.get("INK_PF_MIN_KEYS", 8192))  # use blocked path above this many keys
BLOCK = int(os.environ.get("INK_PF_BLOCK", 2048))       # far-region key block size (MLX-op path)
BAND = os.environ.get("INK_PF_BAND", "1") != "0"         # fused kernel (band_attn) for k8v8 global + sliding
BAND_MIN_LEN = int(os.environ.get("INK_PF_BAND_MIN", 32))  # sliding: shorter chunks use stock (equal speed)
OPS = os.environ.get("INK_PF_OPS", "1") != "0"           # prefill_ops: fused small per-layer ops
MOE = os.environ.get("INK_PF_MOE", "1") != "0"           # prefill_moe: grouped NVFP4 expert GEMMs


def _blocked_attention(q, kget, vget, S, KV, r, rel_proj, sinks, rel_extent, scale):
    """q: [1,H,L,D]  kget/vget(a, b): f32 [KV, b-a, D] keys/values (no sink row)
    r: [1,L,H,d_rel]  sinks: [1,L,H].  Returns [1,H,L,D] in q.dtype."""
    _, H, Lq, Dh = q.shape
    G = H // KV
    qg = (q.reshape(KV, G * Lq, Dh).astype(mx.float32) * scale)
    m = sinks[0].transpose(1, 0).reshape(KV, G * Lq, 1).astype(mx.float32)  # sink logit
    l = mx.ones_like(m)                                                    # exp(sink - m) = 1
    acc = mx.zeros((KV, G * Lq, Dh), mx.float32)

    def merge(s, vb, m, l, acc):
        m_new = mx.maximum(m, s.max(axis=-1, keepdims=True))
        p = mx.exp(s - m_new)
        alpha = mx.exp(m - m_new)
        l = l * alpha + p.sum(axis=-1, keepdims=True)
        acc = acc * alpha + p @ vb
        return m_new, l, acc

    F = max(0, S - Lq - rel_extent + 1)  # keys [0, F) are far for every query in the chunk
    for s0 in range(0, F, BLOCK):
        s1 = min(F, s0 + BLOCK)
        s = qg @ kget(s0, s1).swapaxes(-1, -2)
        m, l, acc = merge(s, vget(s0, s1), m, l, acc)
        mx.eval(m, l, acc)  # keep only one block's scores alive at a time
    kn = kget(F, S)
    mask = banded_additive_mask(r, rel_proj.astype(q.dtype), S - F - Lq, S - F, 0, rel_extent,
                                shape_ref=kn[None].astype(q.dtype))  # [1,H,L,S-F]
    s = qg @ kn.swapaxes(-1, -2)
    s = s + mask[0].reshape(KV, G * Lq, S - F).astype(mx.float32)
    m, l, acc = merge(s, vget(F, S), m, l, acc)
    out = (acc / l).reshape(1, H, Lq, Dh)
    return out.astype(q.dtype)


_orig_call = L2.Attention.__call__


def _sliding_call(self, x, key_input, value_input, cache, conv_mask):
    """Stock sliding-layer attention with mask + SDPA replaced by band_attn."""
    b, length, _ = x.shape
    kv, conv = cache
    key_input = x if key_input is None else key_input
    value_input = x if value_input is None else value_input
    k = self.k_sconv(self._project(self.k_proj, key_input), conv, conv_mask)
    v = self.v_sconv(self._project(self.v_proj, value_input), conv, conv_mask)
    q, k, v, r = self._prepare_heads(x, k, v)
    q, k, v = (a.transpose(0, 2, 1, 3) for a in (q, k, v))
    k, v = kv.update_and_fetch(k, v)
    if isinstance(kv, RotatingKVCache):
        k, v = kv._temporal_order(k), kv._temporal_order(v)
    out = BA.band_attention(q, r, self.rel_proj, self.sink_proj(x), k[0].astype(mx.float16),
                            v[0].astype(mx.float16), k.shape[2], self.head_dim ** -0.5,
                            sliding=self.sliding, rel_extent=self.rel_extent)
    out = (out.astype(mx.float32)
           * mx.sigmoid(self._project(self.gate_proj, x).astype(mx.float32))).astype(x.dtype)
    return self._gather_features(self._project(self.o_proj, self._gather_features(out)))


def _call(self, x, key_input=None, value_input=None, cache=None, conv_mask=None):
    kv = cache[0] if cache is not None else None
    length = x.shape[1]
    if self.is_sliding:
        if (BAND and length >= BAND_MIN_LEN and x.shape[0] == 1 and self.sharding_group is None
                and isinstance(kv, (AttentionSinkKVCache, RotatingKVCache))
                and getattr(kv, "left_padding", None) is None):
            return _sliding_call(self, x, key_input, value_input, cache, conv_mask)
        return _orig_call(self, x, key_input, value_input, cache, conv_mask)
    quant = isinstance(kv, QSinkCache)
    if not quant and (self.is_sliding or length < 2 or not isinstance(kv, AttentionSinkKVCache)
            or kv.offset + length < MIN_KEYS or getattr(kv, "left_padding", None) is not None
            or self.sharding_group is not None or x.shape[0] != 1):
        return _orig_call(self, x, key_input, value_input, cache, conv_mask)
    b, length, _ = x.shape
    cfg = self.config
    kv, conv = cache
    key_input = x if key_input is None else key_input
    value_input = x if value_input is None else value_input
    k = self._project(self.k_proj, key_input)
    v = self._project(self.v_proj, value_input)
    k = self.k_sconv(k, key_input, conv, conv_mask)
    v = self.v_sconv(v, value_input, conv, conv_mask)
    q, k, v, r = self._prepare_heads(x, k, v)
    if cfg.log_scaling_n_floor is not None:
        offset = kv.offset
        positions = mx.arange(length) + mx.array(offset)[..., None] + 1
        tau = 1 + cfg.log_scaling_alpha * mx.log(mx.maximum(positions / cfg.log_scaling_n_floor, 1))
        q = (q.astype(mx.float32) * tau[..., None, None]).astype(x.dtype)
        r = (r.astype(mx.float32) * tau[..., None, None]).astype(x.dtype)
    q, k, v = (a.transpose(0, 2, 1, 3) for a in (q, k, v))
    sinks = self.sink_proj(x)  # [1, L, H]
    if quant:
        kv.append(k[0], v[0])
        if BAND and kv.vb == 8:
            out = BA.band_attention(q, r, self.rel_proj, sinks, kv.kq, kv.vq, kv.offset,
                                    self.head_dim ** -0.5, rel_extent=self.rel_extent,
                                    ks=kv.ks, vs=kv.vs)
            out = (out.astype(mx.float32)
                   * mx.sigmoid(self._project(self.gate_proj, x).astype(mx.float32))).astype(x.dtype)
            return self._gather_features(self._project(self.o_proj, self._gather_features(out)))
        kget, vget, S, KV = kv.keys, kv.values, kv.offset, kv.kq.shape[0]
    else:
        k, v = kv.update_and_fetch(k, v)
        kget = lambda a, b: k[0, :, a:b].astype(mx.float32)  # noqa: E731
        vget = lambda a, b: v[0, :, a:b].astype(mx.float32)  # noqa: E731
        S, KV = k.shape[2], k.shape[1]
    out = _blocked_attention(q, kget, vget, S, KV, r, self.rel_proj, sinks, self.rel_extent,
                             self.head_dim ** -0.5)
    out = out.transpose(0, 2, 1, 3).reshape(b, length, -1)
    out = (out.astype(mx.float32)
           * mx.sigmoid(self._project(self.gate_proj, x).astype(mx.float32))).astype(x.dtype)
    return self._gather_features(self._project(self.o_proj, self._gather_features(out)))


def kv_cap(need):
    """Global KV buffer size for `need` rows: power-of-two buckets up to 16k, then 16k steps.
    Bounded waste (< 16k rows, ~280 MiB at k8v8) and few CAP-templated decode kernel variants.
    Growth is always to the next step: prefill reserves the whole prompt up front, and decode
    grows the buffers itself (Engine.grow), so there is no incremental-append case to amortise."""
    cap = 4096
    while cap < min(need, 16384):
        cap *= 2
    if need > cap:
        cap = -(-need // 16384) * 16384
    return cap


class QSinkCache:
    """Global-layer KV stored during prefill directly in the engine's quantized format
    (int8 K with a per-row scale; int8 or int4 V with a scale per 32 dims). The engine
    adopts these buffers for decode, so the prompt KV exists once, quantized, and stays
    valid for prefix reuse (decode only writes rows >= offset)."""

    def __init__(self, vb):
        self.vb, self.offset, self.cap = vb, 0, 0
        self.kq = self.vq = self.ks = self.vs = None

    def reserve(self, need):
        """Room for `need` rows. Atomic: if the allocation fails (GPU out of memory), the old
        buffers and every row in them stay as they were."""
        if need <= self.cap:
            return
        cap = kv_cap(need)
        new = [mx.zeros((8, cap, 128), mx.uint8), mx.zeros((8, cap, 128 * self.vb // 8), mx.uint8),
               mx.zeros((8, cap)), mx.zeros((8, cap, 4))]
        if self.cap:
            n = self.offset
            for a, b in zip(new, (self.kq, self.vq, self.ks, self.vs)):
                a[:, :n] = b[:, :n]
        mx.eval(new)
        self.kq, self.vq, self.ks, self.vs = new
        self.cap = cap

    def append(self, k, v):
        """k, v: [8, L, 128] bf16"""
        n = k.shape[1]
        self.reserve(self.offset + n)
        kq, ks, vq, vs = K.quantize_kv(k, v, self.vb)
        sl = slice(self.offset, self.offset + n)
        self.kq[:, sl] = kq
        self.ks[:, sl] = ks
        self.vq[:, sl] = vq
        self.vs[:, sl] = vs
        self.offset += n

    def keys(self, a, b):
        return self.kq[:, a:b].view(mx.int8).astype(mx.float32) * self.ks[:, a:b, None]

    def values(self, a, b):
        vq = self.vq[:, a:b]
        if self.vb == 8:
            q = vq.view(mx.int8).astype(mx.float32)
        else:
            lo = (vq & 15).astype(mx.float32) - 8
            hi = (vq >> 4).astype(mx.float32) - 8
            q = mx.stack([lo, hi], axis=-1).reshape(8, b - a, 128)
        return (q.reshape(8, b - a, 4, 32) * self.vs[:, a:b, :, None]).reshape(8, b - a, 128)

    @property
    def state(self):
        return [] if self.kq is None else [self.kq, self.vq, self.ks, self.vs]

    def size(self):
        return self.offset

    def is_trimmable(self):
        return False

    def trim(self, n):
        return 0


def make_cache(lm, vb):
    """lm.make_cache() with quantized global-visit KV (vb in {4, 8}); stock cache for vb=16."""
    cache = lm.make_cache()
    if vb < 16:
        for c, idx in zip(cache, lm.model.layer_indices):
            if not lm.model.layers[idx].self_attn.is_sliding:
                c.caches = (QSinkCache(vb),) + tuple(c.caches[1:])
    return cache


def install():
    L2.Attention.__call__ = _call
    from . import prefill_ops
    prefill_ops.install_capture()  # in-chunk prefix-cache snapshots need it whatever OPS says
    if OPS:
        from . import prefill_ops
        prefill_ops.install()
    if MOE:
        from . import prefill_moe
        prefill_moe.install()


def uninstall():
    L2.Attention.__call__ = _orig_call
    from . import prefill_moe, prefill_ops
    prefill_ops.uninstall()
    prefill_moe.uninstall()
