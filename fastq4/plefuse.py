"""The PLE layer's glue (Qwen4ExpPLELayer.__call__, layer 1) in one kernel for decode and short verify (B * T <= 8),
bit-exact against stock one-token decode.

Stock runs about 31 small kernels at T = 1 between and after the two 8-bit projections (bench/2026-12-11-q4-plefuse:
~80 us of the module's ~144 us isolated). Here one kernel computes, per (token, stream group s of 2048):

  nk = norm_key(key_proj(emb))[s]          grouped RMS norm (compiled _qwen4_rms_norm, f32)
  nq = norm_query(hidden)[s]
  gate = sum(nk * nq) / sqrt(2048)         bf16 products, bf16 row sum (MLX Sum<bfloat16>)
  gate = sign(gate) * sqrt(max(|gate|, 1e-6)); sig = sigmoid(gate)          bf16, one op at a time
  gated = sig * value_proj(emb)            -> output 1
  normed = norm_conv(gated)[s]             -> output 2 (the short conv's input, fastq4.pleconv)

The arithmetic follows what stock runs for one token, in the same order:
- every row reduction follows `row_reduce_looped` (row 2048, 512 threads, 4 reads a thread, Op::init then
  op(in, total), simd_sum per simdgroup, then simd_sum of the 16 partials), as hc.py's norm. The norms reduce in
  f32; the gate's sum reduces in bf16 (MLX instantiates Sum<bfloat16> with a bf16 accumulator, and its bf16
  simd_sum goes through f32: `air.simd_sum.f32` in mlx.metallib);
- the norms' finishing ops are the compiled `_qwen4_rms_norm` (as hc.py's norm);
- the gate's pointwise ops are MLX's functors verbatim (unary_ops.h, binary_ops.h) on bf16, each result rounded
  to bf16 as stock's separate kernels store it; the two scalars are stock's bf16 casts of sqrt(2048) and 1e-6.
check_plefuse.py tests this bit for bit against the stock module.

The projections, the short conv, the conv window and the final add stay as they are (stock or pleconv).
"""
import math

import mlx.core as mx

from . import hc

H = 2048
HC = 4
HH = H * HC
MAX_ROWS = 8           # decode and short verify; longer calls (prefill) take the previous __call__


def _bf16_bits(x):
    return int(mx.array(x, dtype=mx.bfloat16).view(mx.uint16).item())


_HEADER = hc.HEADER + r"""
namespace plx {
// unary_ops.h / binary_ops.h, verbatim
struct Sign {
  template <typename T> T operator()(T x) thread { return (x > T(0)) - (x < T(0)); };
};
struct Abs {
  template <typename T> T operator()(T x) thread { return metal::abs(x); };
};
struct Sqrt {
  template <typename T> T operator()(T x) thread { return metal::precise::sqrt(x); };
};
struct Maximum {
  template <typename T>
  T operator()(T x, T y) thread {
    if (metal::isnan(x)) {
      return x;
    }
    return x > y ? x : y;
  }
};

// row_reduce_looped's sum of squares + the compiled _qwen4_rms_norm finishing ops (hc.py's norm), f32
inline float rms_rs(thread const float* y, uint lid, uint lane, uint sg,
                    threadgroup float* sh, threadgroup float* tot) {
  float sq[4];
  for (int i = 0; i < 4; i++) {
    sq[i] = hcx::Square()(y[i]);
  }
  float row_total = 0;
  for (int i = 0; i < 4; i++) {
    row_total = hcx::SumOp()(sq[i], row_total);
  }
  float total = 0;
  total = hcx::SumOp()(total, row_total);
  total = simd_sum(total);
  if (lane == 0) {
    sh[sg] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float v = (lid < 16) ? sh[lid] : 0.0f;
  total = simd_sum(v);
  if (lid == 0) {
    tot[0] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  total = tot[0];
  float mean = hcx::Multiply()(total, static_cast<float>(PLX_INV_N));
  float a = hcx::Add()(mean, static_cast<float>(PLX_EPS));
  return hcx::Rsqrt()(a);
}

inline bfloat16_t rms_out(float y, float rs, bfloat16_t w) {
  float onew = hcx::Add()(static_cast<float>(1.0), static_cast<float>(w));
  float yr = hcx::Multiply()(y, rs);
  return static_cast<bfloat16_t>(hcx::Multiply()(yr, onew));
}
}  // namespace plx
"""

# grid (512, 4 * rows), threadgroup 512: one threadgroup per (token, group) row of 2048, as row_reduce_looped.
_SRC = r"""
  uint lid = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup;
  uint sg = simdgroup_index_in_threadgroup;
  uint r = threadgroup_position_in_grid.y;          // t * 4 + s
  uint t = r / 4;
  uint s = r % 4;
  uint base = r * 2048 + lid * 4;
  uint wb = s * 2048 + lid * 4;
  uint vb = t * 2048 + lid * 4;
  threadgroup float sh[3][32];
  threadgroup float tot[3];
  threadgroup bfloat16_t shb[32];
  threadgroup bfloat16_t totb[1];

  float y[4];
  bfloat16_t nk[4];
  bfloat16_t nq[4];
  for (int i = 0; i < 4; i++) {
    y[i] = static_cast<float>(kp[base + i]);
  }
  float rs = plx::rms_rs(y, lid, lane, sg, sh[0], tot + 0);
  for (int i = 0; i < 4; i++) {
    nk[i] = plx::rms_out(y[i], rs, wk[wb + i]);
  }
  for (int i = 0; i < 4; i++) {
    y[i] = static_cast<float>(hq[base + i]);
  }
  rs = plx::rms_rs(y, lid, lane, sg, sh[1], tot + 1);
  for (int i = 0; i < 4; i++) {
    nq[i] = plx::rms_out(y[i], rs, wq[wb + i]);
  }

  // gate: Multiply, then Sum<bfloat16> (row_reduce_looped, bf16 accumulator, bf16 simd_sum via f32)
  bfloat16_t p[4];
  for (int i = 0; i < 4; i++) {
    p[i] = hcx::Multiply()(nk[i], nq[i]);
  }
  bfloat16_t row_total = bfloat16_t(0);
  for (int i = 0; i < 4; i++) {
    row_total = hcx::SumOp()(p[i], row_total);
  }
  bfloat16_t total = bfloat16_t(0);
  total = hcx::SumOp()(total, row_total);
  total = static_cast<bfloat16_t>(simd_sum(static_cast<float>(total)));
  if (lane == 0) {
    shb[sg] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bfloat16_t bv = (lid < 16) ? shb[lid] : bfloat16_t(0);
  total = static_cast<bfloat16_t>(simd_sum(static_cast<float>(bv)));
  if (lid == 0) {
    totb[0] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bfloat16_t g = totb[0];
  g = hcx::Divide()(g, as_type<bfloat16_t>((ushort)SQ_BITS));
  bfloat16_t sgn = plx::Sign()(g);
  bfloat16_t ab = plx::Abs()(g);
  bfloat16_t mxv = plx::Maximum()(ab, as_type<bfloat16_t>((ushort)GMIN_BITS));
  bfloat16_t sq = plx::Sqrt()(mxv);
  g = hcx::Multiply()(sgn, sq);
  bfloat16_t sig = hcx::Sigmoid()(g);

  for (int i = 0; i < 4; i++) {
    bfloat16_t gv = hcx::Multiply()(sig, vp[vb + i]);
    gated[base + i] = gv;
    y[i] = static_cast<float>(gv);
  }
  rs = plx::rms_rs(y, lid, lane, sg, sh[2], tot + 2);
  for (int i = 0; i < 4; i++) {
    normed[base + i] = plx::rms_out(y[i], rs, wc[wb + i]);
  }
"""

_kernels = {}


def _kernel(eps):
    k = _kernels.get(eps)
    if k is None:
        defs = (f"#define PLX_INV_N {1.0 / H!r}\n#define PLX_EPS {float(eps)!r}\n"
                f"#define SQ_BITS {_bf16_bits(math.sqrt(H))}\n#define GMIN_BITS {_bf16_bits(1e-6)}\n")
        k = mx.fast.metal_kernel(name="fq4_plefuse", input_names=["kp", "hq", "vp", "wk", "wq", "wc"],
                                 output_names=["gated", "normed"], source=_SRC, header=defs + _HEADER,
                                 ensure_row_contiguous=True)
        _kernels[eps] = k
    return k


def glue(kp, hq, vp, wk, wq, wc, eps=1e-6):
    """kp = key_proj(emb) (..., 8192), hq = hidden (..., 8192), vp = value_proj(emb) (..., 2048), norm weights
    (8192,), all bf16 -> (gated, normed), each hidden's shape."""
    rows = hq.size // HH
    shape = hq.shape
    out = _kernel(float(eps))(inputs=[kp, hq, vp, wk, wq, wc], grid=(512, HC * rows, 1), threadgroup=(512, 1, 1),
                              output_shapes=[shape, shape], output_dtypes=[mx.bfloat16, mx.bfloat16])
    return out[0], out[1]


# ---------------------------------------------------------------------------------------------------- module glue
_state = {"on": False, "prev": None, "calls": 0, "fallbacks": 0}


def _fits(self, h, mask):
    if mask is not None and isinstance(mask, mx.array) and mask.ndim == 2:
        return False
    if h.dtype != mx.bfloat16 or h.shape[-1] != HH or h.size // HH > MAX_ROWS:
        return False
    if self.hidden_size != H or self.hc_count != HC:
        return False
    for nm in ("norm_key", "norm_query", "norm_conv"):
        n = getattr(self, nm)
        if n.group_size != H or n.eps != self.norm_key.eps or n.weight.dtype != mx.bfloat16 or n.weight.shape != (HH,):
            return False
    return True


def _call(self, hidden_states, input_ids, cache, mask):
    if not _state["on"] or not _fits(self, hidden_states, mask):
        if _state["on"] and hidden_states.size // HH <= MAX_ROWS:
            _state["fallbacks"] += 1
        return _state["prev"](self, hidden_states, input_ids, cache, mask)
    _state["calls"] += 1
    embeddings = self.ple_embedding(input_ids, cache)
    kp = self.key_proj(embeddings)
    vp = self.value_proj(embeddings)
    gated, normed = glue(kp, hidden_states, vp, self.norm_key.weight, self.norm_query.weight,
                         self.norm_conv.weight, self.norm_key.eps)
    return gated + self._short_conv(normed, cache)


def install():
    """Patch Qwen4ExpPLELayer.__call__ (idempotent). Calls with more than MAX_ROWS rows, a 2-D mask or other
    shapes/dtypes take the previous __call__."""
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpPLELayer
    if _state["prev"] is None:
        _state["prev"] = Qwen4ExpPLELayer.__call__
        Qwen4ExpPLELayer.__call__ = _call
    _state["on"] = True


def set_enabled(on):
    _state["on"] = bool(on)


def uninstall():
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpPLELayer
    if _state["prev"] is not None:
        Qwen4ExpPLELayer.__call__ = _state["prev"]
        _state["prev"] = None
    set_enabled(False)
