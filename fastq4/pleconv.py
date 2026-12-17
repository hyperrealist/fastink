"""The PLE layer's short conv (layer 1, Qwen4ExpPLELayer._short_conv) without MLX's grouped implicit-GEMM conv.

Stock runs nn.Conv1d(8192, 8192, kernel 4, dilation 3, groups 8192) and then nn.silu. MLX 0.32.5 sends that conv
through conv_1D_gpu -> dispatch_conv_2D_gpu -> implicit_gemm_conv_2D_gpu (dilation 3 rules out both depthwise
kernels): 8,192 threadgroups of 128 threads, each a 32 x 8 x 16 MMA tile with one useful 1 x 1 x 4 entry, ~0.2 ms a
decode step in isolation (bench/2026-12-10-q4-ple).

Here one thread per (batch, row, channel) computes stock's value:
- MLX's n-channel loader (steel/conv/loaders/loader_channel_n.h, vec_size 4) puts tap k at K slot 4k, so the two
  8 x 8 x 8 MMAs add taps 0, 1 and then 2, 3 to a zeroed f32 accumulator. bf16 x bf16 products are exact in f32,
  and a scratch test (order_test.py, 8,192 channels picked so the candidate orders round differently) matched the
  sequential order ((p0 + p1) + p2) + p3 on all of them; the products-first and reversed orders matched 31-35 %.
  The MMA fuses: an f32-overflowing product added to an infinite accumulator gives that infinity, not NaN, so the
  kernel uses fma (a multiply then an add differed on 51 of 8,192 inf/overflow channels; finite values agree).
- out = bf16(acc); the fused silu is stock's compiled x * sigmoid(x) in bf16 (hc.HEADER's Sigmoid, as in gdn.py).
check_pleconv.py tests both against stock (random, adversarial and real-weight inputs, T = 1..4 and prefill sizes).

Only the conv + silu change: the concatenate and cache.update_window (MTP's window history) stay stock.
"""
import mlx.core as mx
import mlx.nn as nn

from . import hc

DIL = 3
KW = 4

_SRC = r"""
  uint c = thread_position_in_grid.x;
  uint t = thread_position_in_grid.y;
  uint b = thread_position_in_grid.z;
  const int L = x_shape[1];
  const int C = x_shape[2];
  const int T = L - (KW - 1) * DIL;
  if (c >= (uint)C || t >= (uint)T) {
    return;
  }
  const device bfloat16_t* xp = x + ((size_t)b * L + t) * C + c;
  float acc = 0;
  for (int k = 0; k < KW; k++) {
    acc = metal::fma(static_cast<float>(xp[(size_t)k * DIL * C]), static_cast<float>(w[c * KW + k]), acc);
  }
  bfloat16_t xb = static_cast<bfloat16_t>(acc);
#if SILU
  bfloat16_t sgm = hcx::Sigmoid()(xb);
  xb = hcx::Multiply()(xb, sgm);
#endif
  y[((size_t)b * T + t) * C + c] = xb;
"""

_kernels = {}


def _kernel(silu):
    k = _kernels.get(silu)
    if k is None:
        src = f"#define SILU {1 if silu else 0}\n#define DIL {DIL}\n#define KW {KW}\n" + _SRC
        k = mx.fast.metal_kernel(name=f"fq4_pleconv_{int(silu)}", input_names=["x", "w"], output_names=["y"],
                                 source=src, header=hc.HEADER, ensure_row_contiguous=True)
        _kernels[silu] = k
    return k


def conv(x, w, silu=True):
    """x: (B, T + 9, C) bf16 conv input (state rows then new rows), w: (C, 4, 1) bf16 -> (B, T, C) bf16:
    stock's nn.silu(conv1d(x, w, dilation=3, groups=C)) (silu=False: the conv alone)."""
    B, L, C = x.shape
    T = L - (KW - 1) * DIL
    assert T >= 1 and x.dtype == mx.bfloat16 and w.dtype == mx.bfloat16 and tuple(w.shape) == (C, KW, 1)
    return _kernel(bool(silu))(inputs=[x, w], grid=(C, T, B), threadgroup=(min(256, C), 1, 1),
                               output_shapes=[(B, T, C)], output_dtypes=[mx.bfloat16])[0]


# ---------------------------------------------------------------------------------------------------- module glue
_state = {"on": False, "prev": None, "calls": 0, "fallbacks": 0}


def _fits(self, x):
    m = self.conv1d
    w = m.weight
    return (x.ndim == 3 and x.dtype == mx.bfloat16 and w.dtype == mx.bfloat16
            and tuple(w.shape) == (x.shape[-1], KW, 1) and "bias" not in m
            and m.groups == x.shape[-1] and m.dilation == DIL and m.stride == 1 and m.padding == 0
            and self.conv_dilation == DIL and self.short_conv_state_len == (KW - 1) * DIL)


def _short_conv(self, x, cache):
    if not _state["on"] or not _fits(self, x):
        if _state["on"]:
            _state["fallbacks"] += 1
        return _state["prev"](self, x, cache)
    _state["calls"] += 1
    # stock, up to the conv
    batch = x.shape[0]
    if cache is not None and cache[2] is not None:
        state = cache[2]
    else:
        state = mx.zeros((batch, self.short_conv_state_len, x.shape[-1]), dtype=x.dtype)
    conv_input = mx.concatenate([state, x], axis=1)
    if cache is not None:
        cache.update_window(2, conv_input, self.short_conv_state_len)
    return conv(conv_input, self.conv1d.weight, silu=True)


def install():
    """Patch Qwen4ExpPLELayer._short_conv (idempotent). Other dtypes/shapes call the previous _short_conv."""
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpPLELayer
    if _state["prev"] is None:
        _state["prev"] = Qwen4ExpPLELayer._short_conv
        Qwen4ExpPLELayer._short_conv = _short_conv
    _state["on"] = True


def set_enabled(on):
    _state["on"] = bool(on)


def uninstall():
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpPLELayer
    if _state["prev"] is not None:
        Qwen4ExpPLELayer._short_conv = _state["prev"]
        _state["prev"] = None
    set_enabled(False)
