"""Fused hyper-connection kernels for Qwen4 decode and short verify (T rows), bit-exact against stock one-token decode.

Stock `Qwen4ExpGatedResidual` (mlx-vlm 0.8.3, MLX 0.32.5) runs about 13 kernels per hyper-connection at T = 1;
the model has 81 of them (2 per layer + the final mixer). Here it is three:

  norm  : [previous injection h = hyper + branch * w, stored] + the grouped RMS norm -> normed
  down  : the down projection (8192 -> 256) and the inject projection (8192 -> 4) with their pointwise tails:
          mix = silu(down / 4), injw = 2 * sigmoid(inject / 4)
  up    : the up projection (256 -> 8192) with the stream mix: mixed = mean_s(sigmoid(up_s) * normed_s)

Every row is computed with the arithmetic stock uses for one token, in the same order, so a token's outputs
do not depend on how many tokens share the call:
- the norm's sum of squares follows `row_reduce_looped` (row 2048, 512 threads, 4 reads a thread, simd_sum per
  simdgroup, then simd_sum of the 16 partials); the finishing ops follow the compiled `_qwen4_rms_norm`;
- the projections follow 8-bit `qmv_fast` (lane l takes values 8l..8l+7 of each 256-block, `load_vector` and
  `qdot` copied from quantized.h, then simd_sum), which is what stock runs at M = 1 (and, through
  `_row_invariant_quantized_projection`, for the inject at any T). Rows of a call share weight loads;
- the stream mean follows `col_reduce_small` (bf16 accumulator, rows added in order), then x 0.25 in bf16;
- pointwise ops use MLX's functors verbatim (Sigmoid, Divide, Multiply, Add, Square, Rsqrt) on the dtypes the
  compiled stock graph uses (bf16 for the hyper pointwise, f32 for the norm).
check_hc.py tests this bit for bit against the stock module on random and real inputs.

Shapes: x (T, 8192) bf16 with T = tokens (batch 1); weights as stored by nn.QuantizedLinear (8 bits, group 64).
"""
import mlx.core as mx

HC = 4
H = 2048
HH = HC * H        # 8192
LR = 256           # hc_lowrank
GS = 64

HEADER = r"""
namespace hcx {
struct Add { template <typename T> T operator()(T x, T y) thread { return x + y; } };
struct Divide { template <typename T> T operator()(T x, T y) thread { return x / y; } };
struct Multiply { template <typename T> T operator()(T x, T y) thread { return x * y; } };
struct Square { template <typename T> T operator()(T x) thread { return x * x; }; };
struct Rsqrt { template <typename T> T operator()(T x) thread { return metal::precise::rsqrt(x); }; };
struct Sigmoid {
  template <typename T>
  T operator()(T x) thread {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
  }
};
struct SumOp { template <typename U> U operator()(U a, U b) thread { return a + b; } };

// quantized.h, 8-bit branches, values_per_thread = 8
template <typename T, typename U>
inline U load_vector8(const device T* x, thread U* x_thread) {
  U sum = 0;
  for (int i = 0; i < 8; i++) {
    sum += x[i];
    x_thread[i] = x[i];
  }
  return sum;
}

template <typename U>
inline U qdot8(const device uint8_t* w, const thread U* x_thread, U scale, U bias, U sum) {
  U accum = 0;
  for (int i = 0; i < 8; i++) {
    accum += x_thread[i] * w[i];
  }
  return scale * accum + sum * bias;
}
}  // namespace hcx
"""

# ---------------------------------------------------------------------------------------------------- norm
# grid (512, 4T), threadgroup 512: one threadgroup per (token, stream) row of 2048, as row_reduce_looped.
_NORM_SRC = r"""
  uint lid = thread_position_in_threadgroup.x;
  uint r = threadgroup_position_in_grid.y;          // t * 4 + s
  uint t = r / 4;
  uint s = r % 4;
  uint base = r * 2048 + lid * 4;
  float y[4];
  for (int i = 0; i < 4; i++) {
    bfloat16_t hv = hyper[base + i];
#if INJ
    bfloat16_t inj = hcx::Multiply()(branch[t * 2048 + lid * 4 + i], injw[t * 4 + s]);
    hv = hcx::Add()(hv, inj);
    h[base + i] = hv;
#endif
    y[i] = static_cast<float>(hv);
  }
  // per_thread_row_reduce (blocks = 1, extra = 0): totals = op(in_i, totals) from 0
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
  // threadgroup_reduce with 16 simdgroups
  threadgroup float shared_vals[32];
  threadgroup float shared_total[1];
  total = simd_sum(total);
  if (thread_index_in_simdgroup == 0) {
    shared_vals[simdgroup_index_in_threadgroup] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float v = (lid < 16) ? shared_vals[lid] : 0.0f;
  total = simd_sum(v);
  if (lid == 0) {
    shared_total[0] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  total = shared_total[0];
  // compiled finishing ops of _qwen4_rms_norm (f32)
  auto c_inv = static_cast<float>(INV_N);
  auto c_eps = static_cast<float>(EPS);
  auto c_one = static_cast<float>(1.0);
  float mean = hcx::Multiply()(total, c_inv);
  float a = hcx::Add()(mean, c_eps);
  float rs = hcx::Rsqrt()(a);
  for (int i = 0; i < 4; i++) {
    float wv = static_cast<float>(nw[s * 2048 + lid * 4 + i]);
    float onew = hcx::Add()(c_one, wv);
    float yr = hcx::Multiply()(y[i], rs);
    float o = hcx::Multiply()(yr, onew);
    normed[base + i] = static_cast<bfloat16_t>(o);
  }
"""

_kernels = {}


def _norm_kernel(inj, eps):
    key = ("norm", inj, eps)
    k = _kernels.get(key)
    if k is None:
        src = (f"#define INJ {1 if inj else 0}\n#define INV_N {1.0 / H!r}\n#define EPS {float(eps)!r}\n"
               + _NORM_SRC)
        ins = ["hyper", "branch", "injw", "nw"] if inj else ["hyper", "nw"]
        outs = ["h", "normed"] if inj else ["normed"]
        k = mx.fast.metal_kernel(name=f"fq4_hc_norm_{int(inj)}", input_names=ins, output_names=outs,
                                 source=src, header=HEADER, ensure_row_contiguous=True)
        _kernels[key] = k
    return k


def norm(hyper, nw, eps, branch=None, injw=None):
    """normed (and h when branch is given). hyper (T, 8192), branch (T, 2048), injw (T, 4), nw (8192,)."""
    T = hyper.shape[0]
    inj = branch is not None
    k = _norm_kernel(inj, eps)
    ins = [hyper, branch, injw, nw] if inj else [hyper, nw]
    shapes = [(T, HH)] * (2 if inj else 1)
    out = k(inputs=ins, grid=(512, HC * T, 1), threadgroup=(512, 1, 1),
            output_shapes=shapes, output_dtypes=[mx.bfloat16] * len(shapes))
    return out if inj else out[0]


# ---------------------------------------------------------------------------------------------------- down
# rows 0..255: down projection; rows 256..259: inject projection (when NI = 4). RPS rows per simdgroup,
# NSG simdgroups per threadgroup. K = 8192, 32 blocks of 256.
_DOWN_SRC = r"""
  const int K = 8192;
  const int KG = K / 64;
  uint sg = threadgroup_position_in_grid.x * NSG + simdgroup_index_in_threadgroup;
  uint lane = thread_index_in_simdgroup;
  int row0 = sg * RPS;
  if (row0 >= ND + NI) {
    return;
  }
  const device uint8_t* wl[RPS];
  const device bfloat16_t* sl[RPS];
  const device bfloat16_t* bl[RPS];
  for (int i = 0; i < RPS; i++) {
    int row = row0 + i;
    if (row < ND) {
      wl[i] = (const device uint8_t*)wd + row * K + lane * 8;
      sl[i] = sd + row * KG + lane / 8;
      bl[i] = bd + row * KG + lane / 8;
    } else {
#if NI
      int rr = row - ND;
      wl[i] = (const device uint8_t*)wi + rr * K + lane * 8;
      sl[i] = si + rr * KG + lane / 8;
      bl[i] = bi + rr * KG + lane / 8;
#endif
    }
  }
  float result[TT][RPS];
  for (int t = 0; t < TT; t++) for (int i = 0; i < RPS; i++) result[t][i] = 0;
  const device bfloat16_t* xp = x + lane * 8;
  for (int k = 0; k < K; k += 256) {
    float x_thread[TT][8];
    float sum[TT];
    for (int t = 0; t < TT; t++) {
      sum[t] = hcx::load_vector8<bfloat16_t, float>(xp + t * K + k, x_thread[t]);
    }
    for (int i = 0; i < RPS; i++) {
      float s = sl[i][k / 64];
      float b = bl[i][k / 64];
      for (int t = 0; t < TT; t++) {
        result[t][i] += hcx::qdot8<float>(wl[i] + k, x_thread[t], s, b, sum[t]);
      }
    }
  }
  auto c4 = static_cast<bfloat16_t>(4);
  auto c2 = static_cast<bfloat16_t>(2);
  for (int i = 0; i < RPS; i++) {
    int row = row0 + i;
    for (int t = 0; t < TT; t++) {
      float v = simd_sum(result[t][i]);
      if (lane == 0) {
        bfloat16_t o = static_cast<bfloat16_t>(v);
        bfloat16_t q = hcx::Divide()(o, c4);
        bfloat16_t sgm = hcx::Sigmoid()(q);
        if (row < ND) {
          mix[t * ND + row] = hcx::Multiply()(q, sgm);
        } else {
#if NI
          injw[t * NI + (row - ND)] = hcx::Multiply()(c2, sgm);
#endif
        }
      }
    }
  }
"""


# v2: one simdgroup per 256-block (32 per threadgroup) computes the qdots of R rows for all T tokens in parallel
# and stores them; then simdgroup g = (t, r) folds lane l's 32 values in block order (the same left fold that
# qmv_fast does in one lane), simd_sums and applies the tail. Same bits, 32x the parallelism.
_DOWN2_SRC = r"""
  const int K = 8192;
  const int KG = K / 64;
  uint sgi = simdgroup_index_in_threadgroup;        // 0..NB-1; handles blocks sgi, sgi + NB, ...
  uint lane = thread_index_in_simdgroup;
  int row0 = threadgroup_position_in_grid.x * R;
  threadgroup float qs[TT * R * 1024];
  for (uint b = sgi; b < 32; b += NB) {
  float x_thread[TT][8];
  float sum[TT];
  for (int t = 0; t < TT; t++) {
    sum[t] = hcx::load_vector8<bfloat16_t, float>(x + t * K + b * 256 + lane * 8, x_thread[t]);
  }
  for (int r = 0; r < R; r++) {
    int row = row0 + r;
    const device uint8_t* wl;
    const device bfloat16_t* sl;
    const device bfloat16_t* bl;
    if (row < ND) {
      wl = (const device uint8_t*)wd + row * K;
      sl = sd + row * KG;
      bl = bd + row * KG;
    } else {
#if NI
      int rr = row - ND;
      wl = (const device uint8_t*)wi + rr * K;
      sl = si + rr * KG;
      bl = bi + rr * KG;
#else
      wl = (const device uint8_t*)wd; sl = sd; bl = bd;
#endif
    }
    float sc = sl[b * 4 + lane / 8];
    float bs = bl[b * 4 + lane / 8];
    for (int t = 0; t < TT; t++) {
      qs[(t * R + r) * 1024 + b * 32 + lane] = hcx::qdot8<float>(wl + b * 256 + lane * 8, x_thread[t], sc, bs, sum[t]);
    }
  }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint g = sgi; g < TT * R; g += NB) {
    int t = g / R;
    int r = g % R;
    int row = row0 + r;
    float acc = 0;
    for (int k = 0; k < 32; k++) {
      acc += qs[(t * R + r) * 1024 + k * 32 + lane];
    }
    float v = simd_sum(acc);
    if (lane == 0 && row < ND + NI) {
      auto c4 = static_cast<bfloat16_t>(4);
      auto c2 = static_cast<bfloat16_t>(2);
      bfloat16_t o = static_cast<bfloat16_t>(v);
      bfloat16_t q = hcx::Divide()(o, c4);
      bfloat16_t sgm = hcx::Sigmoid()(q);
      if (row < ND) {
        mix[t * ND + row] = hcx::Multiply()(q, sgm);
      } else {
#if NI
        injw[t * NI + (row - ND)] = hcx::Multiply()(c2, sgm);
#endif
      }
    }
  }
"""


def _down2_kernel(T, inject, R, nb):
    key = ("down2", T, inject, R, nb)
    k = _kernels.get(key)
    if k is None:
        ni = HC if inject else 0
        src = f"#define TT {T}\n#define R {R}\n#define NB {nb}\n#define ND {LR}\n#define NI {ni}\n" + _DOWN2_SRC
        ins = ["x", "wd", "sd", "bd"] + (["wi", "si", "bi"] if inject else [])
        outs = ["mix"] + (["injw"] if inject else [])
        k = mx.fast.metal_kernel(name=f"fq4_hc_down2_{T}_{int(inject)}_{R}_{nb}", input_names=ins,
                                 output_names=outs, source=src, header=HEADER, ensure_row_contiguous=True)
        _kernels[key] = k
    return k


# Launch settings (R rows per threadgroup, nb simdgroups) when the caller gives none. Any (R, nb) gives the same bits:
# the fold order is fixed by block index. v2: 2026-12-06 tuning (R = 1 for T <= 2, else 2; nb 16). v3: 2026-12-10
# scan (81 chained calls, spinner GPU time; scratchpad down_scan2.py / down5.py, exploratory): T = 1 nb 4, T = 2 nb 8,
# T = 3 R 1 nb 4; other T as v2.
_DOWN_V3 = {1: (1, 4), 2: (1, 8), 3: (1, 4)}
# Decode version used by gated_residual and fastq4.fused when none is given: 3 = up6 + _DOWN_V3, 2 = up2 (nsg 8) +
# the v2 launch. Switchable in one process for the engine A/B (bench/2026-12-10-q4-hc); "up6" counts up6 calls.
# "ld": up6's weight loads, 0 = byte by byte through the pointer (qdot8, as stock), 1 = each lane's 4 rows of 8 bytes
# loaded as uint2 before the arithmetic (bench/2026-12-11-q4-uprp "base r"); "up6r" counts the ld 1 calls.
# UP6_MAP: the default per-T (ld, nsg) of up6 on the decode path: ld 1 at nsg 8 for T = 1, ld 0 at nsg 4 for T = 2
# (bench/2026-12-11-q4-up6e: exact; plain gm 1.0063, switch 1.0011; T >= 3 keep the defaults below).
UP6_MAP = {1: (1, 8), 2: (0, 4)}
DEC = {"v": 3, "up6": 0, "ld": 0, "up6r": 0, "map": dict(UP6_MAP), "up6m": 0, "up6T": [0] * 9}
# map: up6 per-T (ld, nsg) overrides (set_up6_map); counters: up6 calls, up6r at ld 1, up6m via the map, up6T per T


def set_decode_version(v):
    assert v in (2, 3), v
    DEC["v"] = v


def down_launch(T, v=None):
    v = DEC["v"] if v is None else v
    if v == 3 and T in _DOWN_V3:
        return _DOWN_V3[T]
    return (1 if T <= 2 else 2), 16


def down2(normed, wd, sd, bd, wi=None, si=None, bi=None, R=None, nb=None, v=None):
    T = normed.shape[0]
    inject = wi is not None
    nrows = LR + (HC if inject else 0)
    if R is None and nb is None:
        R, nb = down_launch(T, v)
    if R is None:
        R = 1 if T <= 2 else 2  # tuned 2026-12-06 (81 chained calls, spinner GPU time)
    if nb is None:
        nb = 16
    assert T * R <= 32 and T * R * 4096 <= 32768
    ntg = (nrows + R - 1) // R
    k = _down2_kernel(T, inject, R, nb)
    ins = [normed, wd, sd, bd] + ([wi, si, bi] if inject else [])
    shapes = [(T, LR)] + ([(T, HC)] if inject else [])
    out = k(inputs=ins, grid=(ntg * nb * 32, 1, 1), threadgroup=(nb * 32, 1, 1),
            output_shapes=shapes, output_dtypes=[mx.bfloat16] * len(shapes))
    return tuple(out) if inject else out[0]


def _down_kernel(T, inject, rps, nsg):
    key = ("down", T, inject, rps, nsg)
    k = _kernels.get(key)
    if k is None:
        ni = HC if inject else 0
        src = f"#define TT {T}\n#define RPS {rps}\n#define NSG {nsg}\n#define ND {LR}\n#define NI {ni}\n" + _DOWN_SRC
        ins = ["x", "wd", "sd", "bd"] + (["wi", "si", "bi"] if inject else [])
        outs = ["mix"] + (["injw"] if inject else [])
        k = mx.fast.metal_kernel(name=f"fq4_hc_down_{T}_{int(inject)}_{rps}_{nsg}", input_names=ins,
                                 output_names=outs, source=src, header=HEADER, ensure_row_contiguous=True)
        _kernels[key] = k
    return k


def down(normed, wd, sd, bd, wi=None, si=None, bi=None, rps=4, nsg=2):
    """mix (T, 256) = silu(down / 4) and, with the inject weights, injw (T, 4) = 2 sigmoid(inject / 4)."""
    T = normed.shape[0]
    inject = wi is not None
    nrows = LR + (HC if inject else 0)
    assert nrows % rps == 0
    nsgs = nrows // rps
    ntg = (nsgs + nsg - 1) // nsg
    k = _down_kernel(T, inject, rps, nsg)
    ins = [normed, wd, sd, bd] + ([wi, si, bi] if inject else [])
    shapes = [(T, LR)] + ([(T, HC)] if inject else [])
    out = k(inputs=ins, grid=(ntg * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
            output_shapes=shapes, output_dtypes=[mx.bfloat16] * len(shapes))
    return tuple(out) if inject else out[0]


# ---------------------------------------------------------------------------------------------------- up
# one simdgroup per hidden index j: up rows s * 2048 + j (s = 0..3), K = 256 (one block), then the stream mean.
_UP_SRC = r"""
  const int K = 256;
  const int KG = K / 64;
  uint j = threadgroup_position_in_grid.x * NSG + simdgroup_index_in_threadgroup;
  uint lane = thread_index_in_simdgroup;
  if (j >= 2048) {
    return;
  }
  float x_thread[TT][8];
  float sum[TT];
  for (int t = 0; t < TT; t++) {
    sum[t] = hcx::load_vector8<bfloat16_t, float>(mixv + t * K + lane * 8, x_thread[t]);
  }
  float result[TT][4];
  for (int s = 0; s < 4; s++) {
    int row = s * 2048 + j;
    const device uint8_t* wl = (const device uint8_t*)wu + row * K + lane * 8;
    float sc = su[row * KG + lane / 8];
    float bs = bu[row * KG + lane / 8];
    for (int t = 0; t < TT; t++) {
      float r0 = 0;
      r0 += hcx::qdot8<float>(wl, x_thread[t], sc, bs, sum[t]);
      result[t][s] = r0;
    }
  }
  for (int t = 0; t < TT; t++) {
    float v[4];
    for (int s = 0; s < 4; s++) {
      v[s] = simd_sum(result[t][s]);
    }
    if (lane == 0) {
      bfloat16_t tot[4];
      auto z = static_cast<bfloat16_t>(0);
      for (int s = 0; s < 4; s++) {
        bfloat16_t up = static_cast<bfloat16_t>(v[s]);
        bfloat16_t sgm = hcx::Sigmoid()(up);
        bfloat16_t p = hcx::Multiply()(sgm, normed[t * 8192 + s * 2048 + j]);
        tot[s] = hcx::SumOp()(p, z);
      }
      bfloat16_t total = tot[0];
      for (int s = 1; s < 4; s++) {
        total = hcx::SumOp()(tot[s], total);
      }
      auto quarter = static_cast<bfloat16_t>(0.25);
      mixed[t * 2048 + j] = hcx::Multiply()(total, quarter);
    }
  }
"""


# v2: lanes (t, s) prefetch their normed value before the matvec; after the simd_sums every lane holds all sums,
# so lane t*4+s does its sigmoid * normed and lane t*4 folds the four products in stream order.
_UP2_SRC = r"""
  const int K = 256;
  const int KG = K / 64;
  uint j = threadgroup_position_in_grid.x * NSG + simdgroup_index_in_threadgroup;
  uint lane = thread_index_in_simdgroup;
  if (j >= 2048) {
    return;
  }
  int my_t = lane / 4;
  int my_s = lane % 4;
  bfloat16_t nv = static_cast<bfloat16_t>(0);
  if (my_t < TT) {
    nv = normed[my_t * 8192 + my_s * 2048 + j];
  }
  float x_thread[TT][8];
  float sum[TT];
  for (int t = 0; t < TT; t++) {
    sum[t] = hcx::load_vector8<bfloat16_t, float>(mixv + t * K + lane * 8, x_thread[t]);
  }
  float result[TT][4];
  for (int s = 0; s < 4; s++) {
    int row = s * 2048 + j;
    const device uint8_t* wl = (const device uint8_t*)wu + row * K + lane * 8;
    float sc = su[row * KG + lane / 8];
    float bs = bu[row * KG + lane / 8];
    for (int t = 0; t < TT; t++) {
      float r0 = 0;
      r0 += hcx::qdot8<float>(wl, x_thread[t], sc, bs, sum[t]);
      result[t][s] = r0;
    }
  }
  float myv = 0;
  for (int t = 0; t < TT; t++) {
    for (int s = 0; s < 4; s++) {
      float v = simd_sum(result[t][s]);
      if (my_t == t && my_s == s) {
        myv = v;
      }
    }
  }
  auto z = static_cast<bfloat16_t>(0);
  bfloat16_t up = static_cast<bfloat16_t>(myv);
  bfloat16_t sgm = hcx::Sigmoid()(up);
  bfloat16_t p = hcx::Multiply()(sgm, nv);
  bfloat16_t tp = hcx::SumOp()(p, z);
  float tf = static_cast<float>(tp);
  float t0 = simd_shuffle(tf, my_t * 4 + 0);
  float t1 = simd_shuffle(tf, my_t * 4 + 1);
  float t2 = simd_shuffle(tf, my_t * 4 + 2);
  float t3 = simd_shuffle(tf, my_t * 4 + 3);
  if (my_t < TT && my_s == 0) {
    bfloat16_t total = static_cast<bfloat16_t>(t0);
    total = hcx::SumOp()(static_cast<bfloat16_t>(t1), total);
    total = hcx::SumOp()(static_cast<bfloat16_t>(t2), total);
    total = hcx::SumOp()(static_cast<bfloat16_t>(t3), total);
    auto quarter = static_cast<bfloat16_t>(0.25);
    mixed[my_t * 2048 + j] = hcx::Multiply()(total, quarter);
  }
"""


def _up2_kernel(T, nsg):
    key = ("up2", T, nsg)
    k = _kernels.get(key)
    if k is None:
        src = f"#define TT {T}\n#define NSG {nsg}\n" + _UP2_SRC
        k = mx.fast.metal_kernel(name=f"fq4_hc_up2_{T}_{nsg}", input_names=["mixv", "normed", "wu", "su", "bu"],
                                 output_names=["mixed"], source=src, header=HEADER, ensure_row_contiguous=True)
        _kernels[key] = k
    return k


def up2(mix, normed, wu, su, bu, nsg=2):
    T = mix.shape[0]
    assert T <= 8
    k = _up2_kernel(T, nsg)
    ntg = (H + nsg - 1) // nsg
    return k(inputs=[mix, normed, wu, su, bu], grid=(ntg * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
             output_shapes=[(T, H)], output_dtypes=[mx.bfloat16])[0]


# v3 up (2026-12-10): up2's matvec unchanged (one simdgroup per j, its 4 stream rows, the same qdot8 and simd_sum
# per row), but the sums go to threadgroup memory and simdgroup 0 runs the bf16 epilogue (sigmoid, x normed, the
# stream fold, x 0.25) for the threadgroup's NSG outputs with lane (jj, t, s) busy. In up2 every simdgroup ran the
# epilogue with 1-4 of 32 lanes useful, and the emulated bf16 ops made it ALU-bound. Same functors, same order per
# output, so the same bits (scratchpad up6.py: bitwise vs up2 at T 1-5 and 8, nsg 1-8; check_hc against stock).
_UP6_SRC = r"""
  const int K = 256;
  const int KG = K / 64;
  const int NIT = NSG * TT * 4;
  const int NP = (NIT + 31) / 32;
  threadgroup float tsum[NIT];
  uint sgi = simdgroup_index_in_threadgroup;
  uint j = threadgroup_position_in_grid.x * NSG + sgi;
  uint lane = thread_index_in_simdgroup;
  bfloat16_t nvp[NP];
  if (sgi == 0) {
    for (int p = 0; p < NP; p++) {
      int it = p * 32 + lane;
      int s = it % 4;
      int jt = it / 4;
      int t = jt % TT;
      int jg = threadgroup_position_in_grid.x * NSG + jt / TT;
      nvp[p] = (it < NIT) ? normed[t * 8192 + s * 2048 + jg] : static_cast<bfloat16_t>(0);
    }
  }
  float x_thread[TT][8];
  float sum[TT];
  for (int t = 0; t < TT; t++) {
    sum[t] = hcx::load_vector8<bfloat16_t, float>(mixv + t * K + lane * 8, x_thread[t]);
  }
  float result[TT][4];
  for (int s = 0; s < 4; s++) {
    int row = s * 2048 + j;
    const device uint8_t* wl = (const device uint8_t*)wu + row * K + lane * 8;
    float sc = su[row * KG + lane / 8];
    float bs = bu[row * KG + lane / 8];
    for (int t = 0; t < TT; t++) {
      float r0 = 0;
      r0 += hcx::qdot8<float>(wl, x_thread[t], sc, bs, sum[t]);
      result[t][s] = r0;
    }
  }
  float myv = 0;
  for (int t = 0; t < TT; t++) {
    for (int s = 0; s < 4; s++) {
      float v = simd_sum(result[t][s]);
      myv = ((int)lane == t * 4 + s) ? v : myv;
    }
  }
  if ((int)lane < TT * 4) {
    tsum[sgi * TT * 4 + lane] = myv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgi != 0) {
    return;
  }
  auto z = static_cast<bfloat16_t>(0);
  auto quarter = static_cast<bfloat16_t>(0.25);
  for (int p = 0; p < NP; p++) {
    int it = p * 32 + lane;
    bool ok = it < NIT;
    int s = it % 4;
    int jt = it / 4;
    int t = jt % TT;
    int jg = threadgroup_position_in_grid.x * NSG + jt / TT;
    float v = ok ? tsum[it] : 0.0f;
    bfloat16_t up = static_cast<bfloat16_t>(v);
    bfloat16_t sgm = hcx::Sigmoid()(up);
    bfloat16_t pr = hcx::Multiply()(sgm, nvp[p]);
    bfloat16_t tp = hcx::SumOp()(pr, z);
    float tf = static_cast<float>(tp);
    int l0 = (lane / 4) * 4;
    float t0 = simd_shuffle(tf, l0 + 0);
    float t1 = simd_shuffle(tf, l0 + 1);
    float t2 = simd_shuffle(tf, l0 + 2);
    float t3 = simd_shuffle(tf, l0 + 3);
    if (ok && s == 0) {
      bfloat16_t total = static_cast<bfloat16_t>(t0);
      total = hcx::SumOp()(static_cast<bfloat16_t>(t1), total);
      total = hcx::SumOp()(static_cast<bfloat16_t>(t2), total);
      total = hcx::SumOp()(static_cast<bfloat16_t>(t3), total);
      mixed[t * 2048 + jg] = hcx::Multiply()(total, quarter);
    }
  }
"""


# up6 with explicit loads (ld 1; bench/2026-12-11-q4-uprp, variant "base r"): before the s loop each lane loads its 4
# rows' 8 bytes as uint2 (wv[s]); row s then takes its bytes from registers, and qdot8t is qdot8's arithmetic (same
# order and types) on them. Layout as stored. uprp: exact on 81 random sets at T 1, 2, 4; cold 11.43 vs 13.96 us/call.
_UP6_OLD = """    int row = s * 2048 + j;
    const device uint8_t* wl = (const device uint8_t*)wu + row * K + lane * 8;
    float sc = su[row * KG + lane / 8];
    float bs = bu[row * KG + lane / 8];
    for (int t = 0; t < TT; t++) {
      float r0 = 0;
      r0 += hcx::qdot8<float>(wl, x_thread[t], sc, bs, sum[t]);"""
_UP6_NEW = """    uint2 rb = wv[s];
    float sc = su[(s * 2048 + j) * KG + lane / 8];
    float bs = bu[(s * 2048 + j) * KG + lane / 8];
    for (int t = 0; t < TT; t++) {
      float r0 = 0;
      r0 += qdot8t(rb, x_thread[t], sc, bs, sum[t]);"""
_UP6_LOOP = "  float result[TT][4];\n  for (int s = 0; s < 4; s++) {\n"
_UP6_PRE = ("  uint2 wv[4]; for (int s = 0; s < 4; s++) { wv[s] = *((const device uint2*)((const device uint8_t*)wu + "
            "(s * 2048 + j) * K + lane * 8)); }\n")
assert _UP6_SRC.count(_UP6_OLD) == 1 and _UP6_SRC.count(_UP6_LOOP) == 1
_UP6R_SRC = _UP6_SRC.replace(_UP6_LOOP, _UP6_PRE + _UP6_LOOP, 1).replace(_UP6_OLD, _UP6_NEW, 1)
_QDOT8T = r"""
inline float qdot8t(uint2 rb, const thread float* x_thread, float scale, float bias, float sum) {
  uchar4 lo = as_type<uchar4>(rb.x);
  uchar4 hi = as_type<uchar4>(rb.y);
  uint8_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
  float accum = 0;
  for (int i = 0; i < 8; i++) {
    accum += x_thread[i] * w[i];
  }
  return scale * accum + sum * bias;
}
"""


def set_up6_loads(ld):
    assert ld in (0, 1), ld
    DEC["ld"] = ld


def set_up6_map(m):
    """Per-T overrides of up6's defaults, {T: (ld, nsg)}; {} turns them off (UP6_MAP is the default). Used only by calls
    that pass neither nsg nor ld (the decode path); every (ld, nsg) at T 1-8 gives the same bits (check_hc)."""
    m = {int(T): (int(v[0]), int(v[1])) for T, v in m.items()}
    for T, (ld, nsg) in m.items():
        assert 1 <= T <= 8 and ld in (0, 1) and H % nsg == 0 and nsg * T * 4 <= 8192, (T, ld, nsg)
    DEC["map"] = m


def _up6_kernel(T, nsg, ld=0):
    key = ("up6", T, nsg, ld)
    k = _kernels.get(key)
    if k is None:
        src = f"#define TT {T}\n#define NSG {nsg}\n" + (_UP6R_SRC if ld else _UP6_SRC)
        k = mx.fast.metal_kernel(name=f"fq4_hc_up6{'r' if ld else ''}_{T}_{nsg}",
                                 input_names=["mixv", "normed", "wu", "su", "bu"], output_names=["mixed"], source=src,
                                 header=HEADER + _QDOT8T if ld else HEADER, ensure_row_contiguous=True)
        _kernels[key] = k
    return k


def up6(mix, normed, wu, su, bu, nsg=None, ld=None):
    """Same bits as up2. nsg default: 8 for T <= 3, 4 for T = 4..8 (81 chained calls, spinner GPU time, 2026-12-10).
    ld: weight loads (DEC["ld"] when None), 0 byte-wise as stock, 1 explicit uint2 per row first; same bits.
    With both None, DEC["map"][T] (set_up6_map) overrides the two defaults."""
    T = mix.shape[0]
    assert T <= 8
    if nsg is None and ld is None and T in DEC["map"]:
        ld, nsg = DEC["map"][T]
        DEC["up6m"] += 1
    if nsg is None:
        nsg = 8 if T <= 3 else 4
    assert H % nsg == 0 and nsg * T * 4 <= 8192   # tsum fits in 32 KB of threadgroup memory
    ld = DEC["ld"] if ld is None else ld
    DEC["up6"] += 1
    DEC["up6r"] += ld
    DEC["up6T"][T] += 1
    k = _up6_kernel(T, nsg, ld)
    return k(inputs=[mix, normed, wu, su, bu], grid=(H * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
             output_shapes=[(T, H)], output_dtypes=[mx.bfloat16])[0]


def decode_up(mix, normed, wu, su, bu, v=None):
    """The decode version's up: up6 (v3) or up2 nsg 8 (v2)."""
    v = DEC["v"] if v is None else v
    if v == 3:
        return up6(mix, normed, wu, su, bu)
    return up2(mix, normed, wu, su, bu, nsg=8)


def _up_kernel(T, nsg):
    key = ("up", T, nsg)
    k = _kernels.get(key)
    if k is None:
        src = f"#define TT {T}\n#define NSG {nsg}\n" + _UP_SRC
        k = mx.fast.metal_kernel(name=f"fq4_hc_up_{T}_{nsg}", input_names=["mixv", "normed", "wu", "su", "bu"],
                                 output_names=["mixed"], source=src, header=HEADER, ensure_row_contiguous=True)
        _kernels[key] = k
    return k


def up(mix, normed, wu, su, bu, nsg=2):
    """mixed (T, 2048) = mean over streams of sigmoid(up(mix)) * normed."""
    T = mix.shape[0]
    k = _up_kernel(T, nsg)
    ntg = (H + nsg - 1) // nsg
    return k(inputs=[mix, normed, wu, su, bu], grid=(ntg * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
             output_shapes=[(T, H)], output_dtypes=[mx.bfloat16])[0]


# ---------------------------------------------------------------------------------------------------- module glue
def weights(gr):
    """The quantized weights of a Qwen4ExpGatedResidual as flat tuples (checks the layout this file assumes)."""
    def q(lin, n, k):
        assert getattr(lin, "bits", None) == 8 and getattr(lin, "group_size", None) == GS, (lin.bits, lin.group_size)
        assert getattr(lin, "mode", "affine") == "affine"
        assert tuple(lin.weight.shape) == (n, k * 8 // 32), lin.weight.shape
        assert lin.weight.dtype == mx.uint32 and lin.scales.dtype == mx.bfloat16
        return lin.weight, lin.scales, lin.biases
    d = q(gr.input_mix_weight_down, LR, HH)
    u = q(gr.input_mix_weight_up, HH, LR)
    i = q(gr.block_inject_weight, HC, HH) if "block_inject_weight" in gr else None
    assert gr.hc_norm.group_size == H and tuple(gr.hc_norm.weight.shape) == (HH,)
    return gr.hc_norm.weight, gr.hc_norm.eps, d, u, i


VERSION = 3   # kept for old callers; gated_residual uses DEC['v'] when version is None


def gated_residual(gr, hyper, branch=None, injw_prev=None, rps=4, nsg_down=2, nsg_up=8, version=None):
    """Fused Qwen4ExpGatedResidual on (T, 8192) rows. With branch/injw_prev, first applies the previous
    injection (hyper + branch * injw_prev) and returns it as the new hyper.
    Returns (mixed, hyper, injw) as stock (injw None for the final mixer)."""
    nw, eps, d, u, i = weights(gr)
    if branch is not None:
        hyper, normed = norm(hyper, nw, eps, branch, injw_prev)
    else:
        normed = norm(hyper, nw, eps)
    v = DEC["v"] if version is None else version
    if v == 3:
        if i is not None:
            mix, injw = down2(normed, *d, *i, v=3)
        else:
            mix, injw = down2(normed, *d, v=3), None
        mixed = up6(mix, normed, *u)
    elif v == 2:
        if i is not None:
            mix, injw = down2(normed, *d, *i, v=2)
        else:
            mix, injw = down2(normed, *d, v=2), None
        mixed = up2(mix, normed, *u, nsg=nsg_up)
    else:
        if i is not None:
            mix, injw = down(normed, *d, *i, rps=rps, nsg=nsg_down)
        else:
            mix, injw = down(normed, *d, rps=rps, nsg=nsg_down), None
        mixed = up(mix, normed, *u, nsg=nsg_up)
    return mixed, hyper, injw
