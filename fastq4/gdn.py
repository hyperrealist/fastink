"""Fused GatedDeltaNet decode core for Qwen4 (mlx-vlm 0.8.3 Qwen4ExpGatedDeltaNet), bit-exact against stock one-token
decode.

Between its input projections and out_proj, a stock GDN layer runs about 25 kernels per token at T = 1 (30 layers):
the conv-window concat and copy, the depthwise decode conv (f32 multiply, column sum over the 4 taps, cast to bf16),
silu, the L2 normalisation of q and k (square, sum, add eps, rsqrt, multiply, then q x scale), g and beta, the
gated-delta kernel, and the gated RMS norm (rms_norm, casts, sigmoid, multiply, cast). Here they are one kernel,
`core`: one threadgroup per value head (32), which

  1. computes the decode conv + silu for the head's 128 v channels and its key head's 128 q and 128 k channels
     (the window is [conv state rows 0..2, token rows]); writes the new conv state (q/k channels by even heads only);
  2. L2-normalises q and k as stock does (bf16 square; the sum as `row_reduce_simple`: 4 values a lane added into a
     bf16 accumulator, then simd_sum; + eps, rsqrt, multiply in bf16; q x scale in bf16);
  3. computes g = exp(-exp(A_log) * softplus(a + dt_bias)) and beta = sigmoid(b) with stock's dtypes (bf16 softplus,
     f32 exps);
  4. runs the gated-delta recurrence with stock's generic kernel code (one simdgroup per value row, 4 key elements a
     lane, simd_sum), the state in f32;
  5. applies the gated RMS norm as `rms_single_row` (f32 sum of squares, simd_sum, precise rsqrt, w * bf16(x * inv))
     and the f32 sigmoid gate, writing bf16 rows for out_proj.

The input projections and out_proj stay stock (each one qmv kernel at T = 1).

Each token row follows stock's one-token arithmetic in the same order, so calls of T <= MAX_T rows give one-token
decode's bits for every row (stock itself uses nn.Conv1d and another recurrence kernel at T > 1, so stock T-row calls
are not the reference; one-token decode is). check_gdn.py tests this bit for bit.

Shapes (batch 1): qkv (T, 8192), z (T, 4096), b and a (T, 32) bf16; conv state (3, 8192) bf16; recurrent state
(32, 128, 128) f32.
"""
import mlx.core as mx

from . import hc

HV = 32          # value heads
HK = 16          # key heads
DK = 128
DV = 128
KD = HK * DK     # 2048
VD = HV * DV     # 4096
C = 2 * KD + VD  # 8192 conv channels
KW = 4           # conv kernel
MAX_T = 4

HEADER = hc.HEADER + r"""
namespace gdx {
struct Exp { template <typename T> T operator()(T x) thread { return metal::precise::exp(x); }; };
struct Negative { template <typename T> T operator()(T x) thread { return -x; }; };
struct LogAddExp {
  template <typename T>
  T operator()(T x, T y) thread {
    if (metal::isnan(x) || metal::isnan(y)) {
      return metal::numeric_limits<T>::quiet_NaN();
    }
    constexpr T inf = metal::numeric_limits<T>::infinity();
    T maxval = metal::max(x, y);
    T minval = metal::min(x, y);
    return (minval == -inf || maxval == inf)
        ? maxval
        : (maxval + log1p(metal::exp(minval - maxval)));
  };
};
}  // namespace gdx
"""

_CORE_SRC = r"""
  const int C = 8192;
  const int KD = 2048;
  uint h = threadgroup_position_in_grid.x;
  uint kh = h / 2;
  uint tid = thread_position_in_threadgroup.x;
  uint sg = simdgroup_index_in_threadgroup;
  uint lane = thread_index_in_simdgroup;

  threadgroup bfloat16_t xq[TT][128];
  threadgroup bfloat16_t xk[TT][128];
  threadgroup bfloat16_t xv[TT][128];
  threadgroup bfloat16_t yv[TT][128];
  threadgroup bfloat16_t rn[2][TT];
  threadgroup float gt[TT];
  threadgroup bfloat16_t bt[TT];

  // 1. decode conv + silu (stock: f32(window) * f32(w), column sum of the 4 taps from 0, cast, x * sigmoid(x) in bf16)
  if (tid < 384) {
    uint part = tid / 128;
    uint j = tid % 128;
    uint c = (part == 0) ? kh * 128 + j : ((part == 1) ? KD + kh * 128 + j : 2 * KD + h * 128 + j);
    float w[4];
    for (int i = 0; i < 4; i++) {
      w[i] = static_cast<float>(cw[c * 4 + i]);
    }
    bfloat16_t win[TT + 3];
    for (int r = 0; r < 3; r++) {
      win[r] = cs[r * C + c];
    }
    for (int t = 0; t < TT; t++) {
      win[3 + t] = qkv[t * C + c];
    }
    for (int t = 0; t < TT; t++) {
      float acc = 0;
      {
#if NOCONTRACT
#pragma clang fp contract(off)
#endif
        for (int i = 0; i < 4; i++) {
          float p = hcx::Multiply()(static_cast<float>(win[t + i]), w[i]);
          acc = hcx::SumOp()(p, acc);
        }
      }
      bfloat16_t xb = static_cast<bfloat16_t>(acc);
      bfloat16_t sgm = hcx::Sigmoid()(xb);
      bfloat16_t sv = hcx::Multiply()(xb, sgm);
      if (part == 0) {
        xq[t][j] = sv;
      } else if (part == 1) {
        xk[t][j] = sv;
      } else {
        xv[t][j] = sv;
      }
    }
    if (part == 2 || (h % 2) == 0) {
      for (int r = 0; r < 3; r++) {
        cs_out[r * C + c] = win[TT + r];
      }
#if MID
      for (int t = 0; t < TT - 1; t++) {   // conv state after row t (one-token step t's cs_out)
        for (int r = 0; r < 3; r++) {
          cs_mid[(t * 3 + r) * C + c] = win[t + 1 + r];
        }
      }
#endif
    }
  } else if (tid < 384 + TT) {
    // 3. g and beta (compiled stock: bf16 a + dt_bias, bf16 softplus = logaddexp(x, 0); f32 exps)
    uint t = tid - 384;
    bfloat16_t x = hcx::Add()(av[t * 32 + h], dtb[h]);
    bfloat16_t sp = gdx::LogAddExp()(x, static_cast<bfloat16_t>(0));
    float e = gdx::Exp()(static_cast<float>(alog[h]));
    float ne = gdx::Negative()(e);
    float pr = hcx::Multiply()(ne, static_cast<float>(sp));
    gt[t] = gdx::Exp()(pr);
    bt[t] = hcx::Sigmoid()(bv[t * 32 + h]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 2. L2 norm of q and k: simdgroup 2t -> q of token t, 2t+1 -> k
  if (sg < 2 * TT) {
    uint t = sg / 2;
    uint which = sg % 2;
    bfloat16_t total = static_cast<bfloat16_t>(0);
    for (int i = 0; i < 4; i++) {
      bfloat16_t xv0 = (which == 0) ? xq[t][lane * 4 + i] : xk[t][lane * 4 + i];
      bfloat16_t sq = hcx::Square()(xv0);
      total = hcx::SumOp()(sq, total);
    }
    total = simd_sum(total);
    if (lane == 0) {
      bfloat16_t s2 = hcx::Add()(total, consts[0]);
      rn[which][t] = hcx::Rsqrt()(s2);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint idx = tid; idx < TT * 256; idx += NSG * 32) {
    uint t = idx / 256;
    uint j = idx % 256;
    if (j < 128) {
      bfloat16_t qn = hcx::Multiply()(xq[t][j], rn[0][t]);
      xq[t][j] = hcx::Multiply()(qn, consts[1]);
    } else {
      xk[t][j - 128] = hcx::Multiply()(xk[t][j - 128], rn[1][t]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 4. gated delta recurrence (stock generic kernel, Dk = 128, n_per_t = 4)
  for (uint dv_idx = sg; dv_idx < 128; dv_idx += NSG) {
    auto i_state = st + (h * 128 + dv_idx) * 128;
    auto o_state = st_out + (h * 128 + dv_idx) * 128;
    float state[4];
    for (int i = 0; i < 4; ++i) {
      auto s_idx = 4 * lane + i;
      state[i] = static_cast<float>(i_state[s_idx]);
    }
    for (int t = 0; t < TT; ++t) {
      float g_ = gt[t];
      bfloat16_t beta_ = bt[t];
      float kv_mem = 0.0f;
      for (int i = 0; i < 4; ++i) {
        auto s_idx = 4 * lane + i;
        state[i] = state[i] * g_;
        kv_mem += state[i] * xk[t][s_idx];
      }
      kv_mem = simd_sum(kv_mem);

      auto delta = (xv[t][dv_idx] - kv_mem) * beta_;

      float out = 0.0f;
      for (int i = 0; i < 4; ++i) {
        auto s_idx = 4 * lane + i;
        state[i] = state[i] + xk[t][s_idx] * delta;
        out += state[i] * xq[t][s_idx];
      }
      out = simd_sum(out);
      if (lane == 0) {
        yv[t][dv_idx] = static_cast<bfloat16_t>(out);
      }
#if MID
      if (t < TT - 1) {                    // recurrent state after row t (one-token step t's st_out)
        auto m_state = st_mid + ((t * 32 + h) * 128 + dv_idx) * 128;
        for (int i = 0; i < 4; ++i) {
          m_state[4 * lane + i] = state[i];
        }
      }
#endif
    }
    for (int i = 0; i < 4; ++i) {
      auto s_idx = 4 * lane + i;
      o_state[s_idx] = state[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 5. gated RMS norm (rms_single_row, 32 threads x 4 reads) and the f32 sigmoid gate
  if (sg < TT) {
    uint t = sg;
    float acc = 0;
    for (int i = 0; i < 4; i++) {
      float xi = yv[t][lane * 4 + i];
      acc += xi * xi;
    }
    acc = simd_sum(acc);
    float inv = metal::precise::rsqrt(acc / 128 + static_cast<float>(EPS));
    for (int i = 0; i < 4; i++) {
      uint j = lane * 4 + i;
      bfloat16_t nrm = nw[j] * static_cast<bfloat16_t>(yv[t][j] * inv);
      float yf = static_cast<float>(nrm);
      float gf = static_cast<float>(zv[t * 4096 + h * 128 + j]);
      float sgm = hcx::Sigmoid()(gf);
      o[t * 4096 + h * 128 + j] = static_cast<bfloat16_t>(hcx::Multiply()(yf, sgm));
    }
  }
"""

_kernels = {}


def _core_kernel(T, nsg, eps, nocontract, mid=False):
    mid = bool(mid and T > 1)
    key = ("core", T, nsg, eps, nocontract, mid)
    k = _kernels.get(key)
    if k is None:
        src = (f"#define TT {T}\n#define NSG {nsg}\n#define EPS {float(eps)!r}\n"
               f"#define NOCONTRACT {1 if nocontract else 0}\n#define MID {1 if mid else 0}\n" + _CORE_SRC)
        outs = ["o", "st_out", "cs_out"] + (["st_mid", "cs_mid"] if mid else [])
        k = mx.fast.metal_kernel(
            name=f"fq4_gdn_core_{T}_{nsg}_{int(nocontract)}" + ("_mid" if mid else ""),
            input_names=["qkv", "zv", "bv", "av", "cs", "cw", "alog", "dtb", "nw", "st", "consts"],
            output_names=outs, source=src, header=HEADER, ensure_row_contiguous=True)
        _kernels[key] = k
    return k


_consts = {}


def consts():
    """[1e-6, 128 ** -0.5] as bf16, made the way stock's python scalars are (weakly typed against a bf16 array)."""
    c = _consts.get("c")
    if c is None:
        z = mx.zeros((1,), dtype=mx.bfloat16)
        c = mx.concatenate([z + 1e-6, (z + 1) * (DK ** -0.5)])
        assert c.dtype == mx.bfloat16
        mx.eval(c)
        _consts["c"] = c
    return c


def weights(gdn):
    """(conv weight (8192, 4), A_log, dt_bias, norm weight, norm eps) of a Qwen4ExpGatedDeltaNet, checked."""
    cw = gdn.conv1d.weight
    assert tuple(cw.shape) == (C, KW, 1) and cw.dtype == mx.bfloat16, (cw.shape, cw.dtype)
    for name, n in (("A_log", HV), ("dt_bias", HV)):
        v = getattr(gdn, name)
        assert tuple(v.shape) == (n,) and v.dtype == mx.bfloat16, (name, v.shape, v.dtype)
    nw = gdn.norm.weight
    assert tuple(nw.shape) == (DV,) and nw.dtype == mx.bfloat16
    assert gdn.norm.activation == "sigmoid", gdn.norm.activation
    assert (gdn.num_v_heads, gdn.num_k_heads, gdn.head_k_dim, gdn.head_v_dim, gdn.conv_kernel_size) == (HV, HK, DK, DV, KW)
    return cw.reshape(C, KW), gdn.A_log, gdn.dt_bias, nw, float(gdn.norm.eps)


def core(qkv, z, b, a, conv_state, state, cw, alog, dtb, nw, eps, nsg=32, nocontract=True, mid=False):
    """(o (T, 4096) bf16 ready for out_proj, new state (32, 128, 128) f32, new conv state (3, 8192) bf16).

    mid=True and T > 1 also return the states after rows 0..T-2 (what one-token steps would have left there):
    recurrent (T-1, 32, 128, 128) f32 and conv (T-1, 3, 8192) bf16, for rolling a rejected verify row back."""
    T = qkv.shape[0]
    assert 1 <= T <= MAX_T and nsg * 32 >= 384 + T and nsg <= 32
    mid = bool(mid and T > 1)
    k = _core_kernel(T, nsg, eps, nocontract, mid)
    shapes = [(T, VD), (HV, DV, DK), (3, C)] + ([(T - 1, HV, DV, DK), (T - 1, 3, C)] if mid else [])
    dtypes = [mx.bfloat16, mx.float32, mx.bfloat16] + ([mx.float32, mx.bfloat16] if mid else [])
    return k(inputs=[qkv, z, b, a, conv_state, cw, alog, dtb, nw, state, consts()],
             grid=(HV * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
             output_shapes=shapes, output_dtypes=dtypes)


# ---------------------------------------------------------------------------------------------------- module glue
_state = {"on": False, "prev": None, "nsg": 32, "max_t": 1, "calls": 0, "fallbacks": 0,
          "mid": None}   # mid: a list while fastq4/mtp.py captures mid-row states, else None
_wcache = {}


def _w(gdn):
    c = _wcache.get(id(gdn))
    if c is None or c[0] is not gdn:
        c = (gdn, weights(gdn))
        _wcache[id(gdn)] = c
    return c[1]


def _fits(inputs, mask, cache):
    if not (inputs.ndim == 3 and inputs.shape[0] == 1 and 1 <= inputs.shape[1] <= _state["max_t"]
            and inputs.dtype == mx.bfloat16 and mask is None and cache is not None):
        return False
    if getattr(cache, "history_capacity", 1) or cache.lengths is not None or cache.left_padding is not None:
        return False
    cs, st = cache[0], cache[1]
    return (cs is not None and st is not None and tuple(cs.shape) == (1, 3, C) and cs.dtype == mx.bfloat16
            and tuple(st.shape) == (1, HV, DV, DK) and st.dtype == mx.float32)


def _call(self, inputs, mask=None, cache=None):
    if not _state["on"]:
        return _state["prev"](self, inputs, mask, cache)
    if not _fits(inputs, mask, cache):
        _state["fallbacks"] += 1
        return _state["prev"](self, inputs, mask, cache)
    _state["calls"] += 1
    from mlx_vlm.models.qwen3_5.language import _qwen3_5_advance_lengths_info
    T = inputs.shape[1]
    mixed_qkv = self.in_proj_qkv(inputs)
    z = self.in_proj_z(inputs)
    b, a = self._project_gates(inputs)
    cw, alog, dtb, nw, eps = _w(self)
    mid = _state["mid"] is not None and T > 1
    r = core(mixed_qkv.reshape(T, C), z.reshape(T, VD), b.reshape(T, HV), a.reshape(T, HV),
             cache[0].reshape(3, C), cache[1].reshape(HV, DV, DK), cw, alog, dtb, nw, eps,
             nsg=_state["nsg"], mid=mid)
    o, st, cs = r[:3]
    if mid:   # (cache, conv states (T-1, 1, 3, C), recurrent states (T-1, 1, HV, DV, DK)) after rows 0..T-2
        _state["mid"].append((cache, r[4].reshape(T - 1, 1, 3, C), r[3].reshape(T - 1, 1, HV, DV, DK)))
    cache[0] = cs.reshape(1, 3, C)
    cache[1] = st.reshape(1, HV, DV, DK)
    if hasattr(cache, "advance"):
        cache.advance(T)
        _qwen3_5_advance_lengths_info(cache, T)
    return self.out_proj(o.reshape(1, T, VD))


def install(nsg=32, max_t=1):
    """Patch Qwen4ExpGatedDeltaNet.__call__ (idempotent); fused path on for batch 1, T <= max_t, no mask, not
    speculating. Everything else calls the previous __call__."""
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpGatedDeltaNet
    if _state["prev"] is None:
        _state["prev"] = Qwen4ExpGatedDeltaNet.__call__
        Qwen4ExpGatedDeltaNet.__call__ = _call
    _state.update(on=True, nsg=nsg, max_t=max_t)


def set_enabled(on):
    _state["on"] = bool(on)


def uninstall():
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpGatedDeltaNet
    if _state["prev"] is not None:
        Qwen4ExpGatedDeltaNet.__call__ = _state["prev"]
        _state["prev"] = None
    set_enabled(False)
