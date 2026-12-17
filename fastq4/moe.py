"""Fused MoE experts for Qwen4 decode (T rows), bit-exact against stock one-token decode.

Stock `Qwen4ExpSparseMoeBlock` (mlx-vlm 0.8.3, MLX 0.32.5) at T = 1 runs the router (bf16 gemv, precise softmax,
argpartition, take, sum, divide), then gather_qmv for the 8 routed experts' gate and up, the compiled swiglu,
gather_qmv down, the score multiply and the sum over experts, the shared expert's three qmvs and swiglu, the
shared-expert gate's qmv and sigmoid, a multiply and an add: about 20 kernels a layer, 40 layers.

Here the router stays stock and the rest is two kernels:

  gate_up : for each token, the 8 routed experts (4-bit, group 64) and the shared expert (8-bit, group 128): gate and
            up projections and swiglu -> act (T, 9, 512); one extra threadgroup computes sigmoid(shared_expert_gate(x))
  down    : the 9 down projections of a block of 4 output rows, then the combine:
            out = sum_j bf16(y_j * score_j) (bf16 accumulator, j in route order) + bf16(sgate * y_shared)

Every row is computed with the arithmetic stock uses for one token, in the same order:
- 4-bit projections follow `qmv_fast` (lane l takes values 16l..16l+15 of each 512-block, `load_vector` and `qdot`
  copied from quantized.h, then simd_sum), which gather_qmv_fast runs per selected expert;
- 8-bit group-128 projections follow `qmv_fast` (8 values a lane, 256-blocks);
- the shared-expert gate (one output row) follows `qmv_fast` or `qmv` (4 values a lane, 128-blocks), chosen by
  `SGV` after checking which one stock runs (check_moe.py);
- pointwise ops use MLX's functors on bf16, as the compiled swiglu and the uncompiled block ops do.
check_moe.py tests this bit for bit against the stock module.
"""
import mlx.core as mx

from . import hc

H = 2048        # hidden
NE = 256        # experts
K8 = 8          # experts per token
I = 512         # expert intermediate
IS = 512        # shared expert intermediate
NJ = K8 + 1     # routed + shared per token
MAX_T = 4

HEADER = hc.HEADER + r"""
namespace mox {
// quantized.h, 4-bit branches, values_per_thread = 16 (qmv_fast: 2 packs of 8)
template <typename T, typename U>
inline U load_vector4(const device T* x, thread U* x_thread) {
  U sum = 0;
  for (int i = 0; i < 16; i += 4) {
    sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]);
    x_thread[i] = x[i];
    x_thread[i + 1] = x[i + 1] / 16.0f;
    x_thread[i + 2] = x[i + 2] / 256.0f;
    x_thread[i + 3] = x[i + 3] / 4096.0f;
  }
  return sum;
}

template <typename U>
inline U qdot4(const device uint8_t* w, const thread U* x_thread, U scale, U bias, U sum) {
  const device uint16_t* ws = (const device uint16_t*)w;
  U accum = 0;
  for (int i = 0; i < 4; i++) {
    accum +=
        (x_thread[4 * i] * (ws[i] & 0x000f) +
         x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
         x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
         x_thread[4 * i + 3] * (ws[i] & 0xf000));
  }
  return scale * accum + sum * bias;
}

// quantized.h, 8-bit branches, values_per_thread = V (8 in qmv_fast, 4 in qmv)
template <int V, typename T, typename U>
inline U load_vector8v(const device T* x, thread U* x_thread) {
  U sum = 0;
  for (int i = 0; i < V; i++) {
    sum += x[i];
    x_thread[i] = x[i];
  }
  return sum;
}

template <int V, typename U>
inline U qdot8v(const device uint8_t* w, const thread U* x_thread, U scale, U bias, U sum) {
  U accum = 0;
  for (int i = 0; i < V; i++) {
    accum += x_thread[i] * w[i];
  }
  return scale * accum + sum * bias;
}
}  // namespace mox
"""

# ---------------------------------------------------------------------------------------------------- gate_up
# grid: (TT * (I / RPS) + 1) threadgroups of NJ simdgroups. Threadgroup (t, rb): rows rb*RPS.. of the 512
# intermediate rows; simdgroup j < 8 takes routed expert inds[t, j], j = 8 the shared expert. The last
# threadgroup: simdgroup t < TT computes sgate[t] = sigmoid(shared_expert_gate(x[t])).
_GATE_UP_SRC = r"""
  uint j = simdgroup_index_in_threadgroup;
  uint lane = thread_index_in_simdgroup;
  uint tg = threadgroup_position_in_grid.x;
  const int NRB = 512 / RPS;
  if (tg == TT * NRB) {
    if (j >= TT) return;
    const device bfloat16_t* xr = x + j * 2048;
    const device uint8_t* wl = (const device uint8_t*)sgw;
    float r = 0;
    for (int k = 0; k < 2048; k += 32 * SGV) {
      float xt[SGV];
      float s = mox::load_vector8v<SGV, bfloat16_t, float>(xr + k + lane * SGV, xt);
      int g = (k + lane * SGV) / 64;
      r += mox::qdot8v<SGV, float>(wl + k + lane * SGV, xt, float(sgs[g]), float(sgb[g]), s);
    }
    r = simd_sum(r);
    if (lane == 0) {
      sgate[j] = hcx::Sigmoid()(static_cast<bfloat16_t>(r));
    }
    return;
  }
  int t = tg / NRB;
  int row0 = (tg % NRB) * RPS;
  const device bfloat16_t* xr = x + t * 2048;
  float rg[RPS];
  float ru[RPS];
  for (int r = 0; r < RPS; r++) { rg[r] = 0; ru[r] = 0; }
  if (j < 8) {
    uint e = inds[t * 8 + j];
    size_t rbase = (size_t)e * 512 + row0;
    const device uint8_t* wgb = (const device uint8_t*)wg + rbase * 1024 + lane * 8;
    const device uint8_t* wub = (const device uint8_t*)wu + rbase * 1024 + lane * 8;
    const device bfloat16_t* gsl = gs + rbase * 32 + lane / 4;
    const device bfloat16_t* gbl = gb + rbase * 32 + lane / 4;
    const device bfloat16_t* usl = us + rbase * 32 + lane / 4;
    const device bfloat16_t* ubl = ub + rbase * 32 + lane / 4;
    for (int kb = 0; kb < 4; kb++) {
      float xt[16];
      float s = mox::load_vector4<bfloat16_t, float>(xr + kb * 512 + lane * 16, xt);
      for (int r = 0; r < RPS; r++) {
        rg[r] += mox::qdot4<float>(wgb + r * 1024 + kb * 256, xt, float(gsl[r * 32 + kb * 8]),
                                   float(gbl[r * 32 + kb * 8]), s);
        ru[r] += mox::qdot4<float>(wub + r * 1024 + kb * 256, xt, float(usl[r * 32 + kb * 8]),
                                   float(ubl[r * 32 + kb * 8]), s);
      }
    }
  } else {
    const int SR = RPS / NSH;
    int rs = row0 + (int)(j - 8) * SR;
    const device uint8_t* wgb = (const device uint8_t*)shgw + rs * 2048 + lane * 8;
    const device uint8_t* wub = (const device uint8_t*)shuw + rs * 2048 + lane * 8;
    float sg_[SR];
    float su_[SR];
    for (int r = 0; r < SR; r++) { sg_[r] = 0; su_[r] = 0; }
    for (int kb = 0; kb < 8; kb++) {
      float xt[8];
      float s = mox::load_vector8v<8, bfloat16_t, float>(xr + kb * 256 + lane * 8, xt);
      int g = (kb * 256 + lane * 8) / 128;
      for (int r = 0; r < SR; r++) {
        int rr = rs + r;
        sg_[r] += mox::qdot8v<8, float>(wgb + r * 2048 + kb * 256, xt, float(shgs[rr * 16 + g]),
                                        float(shgb[rr * 16 + g]), s);
        su_[r] += mox::qdot8v<8, float>(wub + r * 2048 + kb * 256, xt, float(shus[rr * 16 + g]),
                                        float(shub[rr * 16 + g]), s);
      }
    }
    for (int r = 0; r < SR; r++) {
      float g = simd_sum(sg_[r]);
      float u = simd_sum(su_[r]);
      if (lane == 0) {
        bfloat16_t gg = static_cast<bfloat16_t>(g);
        bfloat16_t uu = static_cast<bfloat16_t>(u);
        bfloat16_t sg = hcx::Sigmoid()(gg);
        bfloat16_t si = hcx::Multiply()(gg, sg);
        act[(t * 9 + 8) * 512 + rs + r] = hcx::Multiply()(si, uu);
      }
    }
    return;
  }
  for (int r = 0; r < RPS; r++) {
    float g = simd_sum(rg[r]);
    float u = simd_sum(ru[r]);
    if (lane == 0) {
      bfloat16_t gg = static_cast<bfloat16_t>(g);
      bfloat16_t uu = static_cast<bfloat16_t>(u);
      bfloat16_t sg = hcx::Sigmoid()(gg);
      bfloat16_t si = hcx::Multiply()(gg, sg);
      act[(t * 9 + j) * 512 + row0 + r] = hcx::Multiply()(si, uu);
    }
  }
"""

# ---------------------------------------------------------------------------------------------------- down
# grid: TT * (2048 / RPS) threadgroups of NJ simdgroups. Threadgroup (t, rb): output rows rb*RPS..; simdgroup
# j < 8: routed expert inds[t, j] (4-bit, K = 512: one 512-block); j = 8: shared down (8-bit g128, two 256-blocks).
_DOWN_SRC = r"""
  uint j = simdgroup_index_in_threadgroup;
  uint lane = thread_index_in_simdgroup;
  uint tg = threadgroup_position_in_grid.x;
  const int NRB = 2048 / RPS;
  int t = tg / NRB;
  int row0 = (tg % NRB) * RPS;
  threadgroup bfloat16_t ys[9 * RPS];
  if (j < 8) {
    const device bfloat16_t* ar = act + (t * 9 + j) * 512;
    float res[RPS];
    for (int r = 0; r < RPS; r++) { res[r] = 0; }
    uint e = inds[t * 8 + j];
    size_t rbase = (size_t)e * 2048 + row0;
    const device uint8_t* wb = (const device uint8_t*)wd + rbase * 256 + lane * 8;
    const device bfloat16_t* sl = ds + rbase * 8 + lane / 4;
    const device bfloat16_t* bl = db + rbase * 8 + lane / 4;
    float xt[16];
    float s = mox::load_vector4<bfloat16_t, float>(ar + lane * 16, xt);
    for (int r = 0; r < RPS; r++) {
      res[r] += mox::qdot4<float>(wb + r * 256, xt, float(sl[r * 8]), float(bl[r * 8]), s);
    }
    for (int r = 0; r < RPS; r++) {
      float v = simd_sum(res[r]);
      if (lane == 0) {
        ys[j * RPS + r] = static_cast<bfloat16_t>(v);
      }
    }
  } else {
    const int SR = RPS / NSH;
    int sr0 = (int)(j - 8) * SR;
    const device bfloat16_t* arr = act + (t * 9 + 8) * 512;
    const device uint8_t* wb = (const device uint8_t*)shdw + (row0 + sr0) * 512 + lane * 8;
    float sres[SR];
    for (int r = 0; r < SR; r++) { sres[r] = 0; }
    for (int kb = 0; kb < 2; kb++) {
      float xt[8];
      float s = mox::load_vector8v<8, bfloat16_t, float>(arr + kb * 256 + lane * 8, xt);
      int g = (kb * 256 + lane * 8) / 128;
      for (int r = 0; r < SR; r++) {
        int rr = row0 + sr0 + r;
        sres[r] += mox::qdot8v<8, float>(wb + r * 512 + kb * 256, xt, float(shds[rr * 4 + g]),
                                         float(shdb[rr * 4 + g]), s);
      }
    }
    for (int r = 0; r < SR; r++) {
      float v = simd_sum(sres[r]);
      if (lane == 0) {
        ys[8 * RPS + sr0 + r] = static_cast<bfloat16_t>(v);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (j == 0 && lane < RPS) {
    int r = lane;
    bfloat16_t acc = static_cast<bfloat16_t>(0);
    for (int k = 0; k < 8; k++) {
      acc = hcx::Add()(acc, hcx::Multiply()(ys[k * RPS + r], sc[t * 8 + k]));
    }
    bfloat16_t sh = hcx::Multiply()(sgate[t], ys[8 * RPS + r]);
    out[t * 2048 + row0 + r] = hcx::Add()(acc, sh);
  }
"""

_kernels = {}


# ---------------------------------------------------------------------------------------------------- route
# One simdgroup per token: the stock router after its bf16 gemv, in one kernel.
#   softmax(precise): softmax.h softmax_single_row as stock runs it for 256 (N_READS = 4, 64 threads = 2 simdgroups,
#     float accumulation, fast::exp), its two simd sums and their sum reproduced in one simdgroup
#   argpartition(kth=-8)[..., -8:]: MLX runs argpartition as its stable ascending merge sort, so the result is the
#     8 largest by (value, index), in ascending (value, index) order
#   take_along_axis, then scores / scores.sum(-1): reduce_row.h thread_reduce, total = v_j + total in order, with
#     an ACC accumulator (bf16 or float: whichever stock is shown to use), then a bf16 divide
_ROUTE_SRC = r"""
  // One simdgroup per token. Lane l holds elements 4l..4l+3 (stock's simdgroup 0) and 128+4l.. (stock's simdgroup 1).
  uint t = threadgroup_position_in_grid.x;
  uint lane = thread_index_in_simdgroup;
  const device bfloat16_t* in = logits + t * 256;
  float a[4], b[4];
  for (int i = 0; i < 4; i++) { a[i] = float(in[lane * 4 + i]); b[i] = float(in[128 + lane * 4 + i]); }
  float maxval = -FLT_MAX;
  for (int i = 0; i < 4; i++) { maxval = (maxval < a[i]) ? a[i] : maxval; }
  for (int i = 0; i < 4; i++) { maxval = (maxval < b[i]) ? b[i] : maxval; }
  maxval = simd_max(maxval);
  float na = 0, nb = 0;
  for (int i = 0; i < 4; i++) { float e = metal::fast::exp(a[i] - maxval); a[i] = e; na += e; }
  for (int i = 0; i < 4; i++) { float e = metal::fast::exp(b[i] - maxval); b[i] = e; nb += e; }
  na = simd_sum(na);
  nb = simd_sum(nb);
  float normalizer = simd_sum(lane == 0 ? na : (lane == 1 ? nb : 0.0f));
  normalizer = 1 / normalizer;
  // keys: bf16 bits of the (non-negative) probability, then the index: larger key = later in the stable ascending sort
  uint key[8];
  for (int i = 0; i < 4; i++) {
    bfloat16_t ga = static_cast<bfloat16_t>(a[i] * normalizer);
    bfloat16_t gb = static_cast<bfloat16_t>(b[i] * normalizer);
    key[i] = (uint(as_type<ushort>(ga)) << 16) | uint(lane * 4 + i);
    key[4 + i] = (uint(as_type<ushort>(gb)) << 16) | uint(128 + lane * 4 + i);
  }
  uint top[8];
  for (int r = 0; r < 8; r++) {
    uint m = 0;
    for (int i = 0; i < 8; i++) { m = max(m, key[i]); }
    m = simd_max(m);
    top[7 - r] = m;
    for (int i = 0; i < 8; i++) { key[i] = (key[i] == m) ? 0u : key[i]; }
  }
  bfloat16_t v[8];
  for (int j = 0; j < 8; j++) { v[j] = as_type<bfloat16_t>(ushort(top[j] >> 16)); }
  ACC total = ACC(0);
  for (int j = 0; j < 8; j++) { total = ACC(v[j]) + total; }
  bfloat16_t sum = static_cast<bfloat16_t>(total);
  if (lane < 8) {
    uint tj = top[0];
    bfloat16_t vj = v[0];
    for (int j = 1; j < 8; j++) { if ((int)lane == j) { tj = top[j]; vj = v[j]; } }
    inds[t * 8 + lane] = tj & 0xffu;
    scores[t * 8 + lane] = vj / sum;
  }
"""


def _route_kernel(T, acc):
    key = ("rt", T, acc)
    k = _kernels.get(key)
    if k is None:
        src = f"#define ACC {acc}\n" + _ROUTE_SRC
        k = mx.fast.metal_kernel(name=f"fq4_moe_route_{acc}", input_names=["logits"],
                                 output_names=["inds", "scores"], source=src, header=HEADER,
                                 ensure_row_contiguous=True)
        _kernels[key] = k
    return k


def route_finish(logits, acc="bfloat16_t"):
    """logits (T, 256) bf16 (the router gemv's output) -> inds (T, 8) uint32, scores (T, 8) bf16, as stock."""
    T = logits.shape[0]
    k = _route_kernel(T, acc)
    inds, scores = k(inputs=[logits], grid=(T * 32, 1, 1), threadgroup=(32, 1, 1),
                     output_shapes=[(T, K8), (T, K8)], output_dtypes=[mx.uint32, mx.bfloat16])
    return inds, scores




def _gate_up_kernel(T, rps, sgv, nsh):
    key = ("gu", T, rps, sgv, nsh)
    k = _kernels.get(key)
    if k is None:
        src = f"#define TT {T}\n#define RPS {rps}\n#define SGV {sgv}\n#define NSH {nsh}\n" + _GATE_UP_SRC
        k = mx.fast.metal_kernel(
            name=f"fq4_moe_gu_{T}_{rps}_{sgv}_{nsh}",
            input_names=["x", "inds", "wg", "gs", "gb", "wu", "us", "ub", "shgw", "shgs", "shgb", "shuw", "shus",
                         "shub", "sgw", "sgs", "sgb"],
            output_names=["act", "sgate"], source=src, header=HEADER, ensure_row_contiguous=True)
        _kernels[key] = k
    return k


def _down_kernel(T, rps, nsh):
    key = ("dn", T, rps, nsh)
    k = _kernels.get(key)
    if k is None:
        src = f"#define TT {T}\n#define RPS {rps}\n#define NSH {nsh}\n" + _DOWN_SRC
        k = mx.fast.metal_kernel(
            name=f"fq4_moe_dn_{T}_{rps}_{nsh}",
            input_names=["act", "inds", "sc", "sgate", "wd", "ds", "db", "shdw", "shds", "shdb"],
            output_names=["out"], source=src, header=HEADER, ensure_row_contiguous=True)
        _kernels[key] = k
    return k


def gate_up(x, inds, w, rps=4, sgv=8, nsh=1):
    T = x.shape[0]
    assert 1 <= T <= MAX_T and I % rps == 0 and rps % nsh == 0
    k = _gate_up_kernel(T, rps, sgv, nsh)
    ntg = T * (I // rps) + 1
    nt = (K8 + nsh) * 32
    act, sgate = k(inputs=[x, inds] + list(w["gu"]), grid=(ntg * nt, 1, 1), threadgroup=(nt, 1, 1),
                   output_shapes=[(T, NJ, I), (T,)], output_dtypes=[mx.bfloat16, mx.bfloat16])
    return act, sgate


def down(act, inds, scores, sgate, w, rps=4, nsh=1):
    T = act.shape[0]
    assert H % rps == 0 and rps <= 32 and rps % nsh == 0
    k = _down_kernel(T, rps, nsh)
    ntg = T * (H // rps)
    nt = (K8 + nsh) * 32
    return k(inputs=[act, inds, scores, sgate] + list(w["dn"]), grid=(ntg * nt, 1, 1),
             threadgroup=(nt, 1, 1), output_shapes=[(T, H)], output_dtypes=[mx.bfloat16])[0]


def experts(x, inds, scores, w, rps_gu=4, rps_dn=4, sgv=None, nsh_gu=1, nsh_dn=1):
    """x (T, 2048) bf16, inds (T, 8) uint32, scores (T, 8) bf16 (normalized) -> (T, 2048) bf16."""
    act, sgate = gate_up(x, inds, w, rps=rps_gu, sgv=sgv or w["sgv"], nsh=nsh_gu)
    return down(act, inds, scores, sgate, w, rps=rps_dn, nsh=nsh_dn)


def _q(m, bits, gs):
    assert getattr(m, "mode", "affine") == "affine", m
    assert m.bits == bits and m.group_size == gs, (type(m).__name__, m.bits, m.group_size)
    assert m.biases is not None and m.weight.dtype == mx.uint32 and m.scales.dtype == mx.bfloat16
    assert "bias" not in m
    return m.weight, m.scales, m.biases


def weights(blk, sgv=8):
    sm = blk.switch_mlp
    wg = _q(sm.gate_proj, 4, 64)
    wu = _q(sm.up_proj, 4, 64)
    wd = _q(sm.down_proj, 4, 64)
    ne = wg[0].shape[0]   # NE, or an expert pool of fastq4/offload.py (the kernels index experts only by inds)
    assert wg[0].shape == (ne, I, H // 8) and wu[0].shape == (ne, I, H // 8) and wd[0].shape == (ne, H, I // 8)
    se = blk.shared_expert
    shg = _q(se.gate_proj, 8, 128)
    shu = _q(se.up_proj, 8, 128)
    shd = _q(se.down_proj, 8, 128)
    assert shg[0].shape == (IS, H // 4) and shd[0].shape == (H, IS // 4)
    sg = _q(blk.shared_expert_gate, 8, 64)
    assert sg[0].shape == (1, H // 4)
    assert blk.top_k == K8 and blk.num_experts == NE
    return {"gu": wg + wu + shg + shu + sg, "dn": wd + shd, "sgv": sgv}


# ---------------------------------------------------------------------------------------------------- module glue
_state = {"on": False, "prev": None, "max_t": 1, "calls": 0, "fallbacks": 0, "sgv": 8, "rps_gu": 4, "rps_dn": 4,
          "nsh_gu": 1, "nsh_dn": 1, "froute": 0, "router_calls": 0, "router_fallbacks": 0,
          "remap": None}   # fastq4/offload.py: (blk, inds (T, 8) uint32) -> pool slots (T, 8) uint32, or inds
_wcache = {}
_router = None   # fastq4.router, imported by install (it imports this module)


def _w(blk):
    c = _wcache.get(id(blk))
    if c is None or c[0] is not blk or c[1]["sgv"] != _state["sgv"]:
        c = (blk, weights(blk, sgv=_state["sgv"]))
        _wcache[id(blk)] = c
    return c[1]


def _fits(x):
    return x.ndim == 3 and x.shape[0] == 1 and 1 <= x.shape[1] <= _state["max_t"] and x.dtype == mx.bfloat16


def route(blk, x):
    """Stock routing (Qwen3_5MoeSparseMoeBlock.__call__'s first lines), unchanged."""
    gates = blk.gate(x)
    gates = mx.softmax(gates, axis=-1, precise=True)
    k = blk.top_k
    inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    if blk.norm_topk_prob:
        scores = scores / scores.sum(axis=-1, keepdims=True)
    return inds, scores


_gcache = {}


def _gate_w(blk):
    """The gate's weight when it is a plain bf16 nn.Linear (256, 2048) without bias, else None (cached per block)."""
    c = _gcache.get(id(blk))
    if c is None or c[0] is not blk:
        import mlx.nn as nn
        g = blk.gate
        ok = type(g) is nn.Linear and "bias" not in g and g.weight.dtype == mx.bfloat16 and g.weight.shape == (NE, H)
        c = (blk, g.weight if ok else None)
        _gcache[id(blk)] = c
    return c[1]


def _call(self, x):
    if not _state["on"]:
        return _state["prev"](self, x)
    if not _fits(x):
        _state["fallbacks"] += 1
        return _state["prev"](self, x)
    _state["calls"] += 1
    T = x.shape[1]
    if _state["froute"]:
        w = _gate_w(self) if _state["froute"] == 2 else None
        if w is not None:
            # fastq4/router.py: stock's bf16 gemv arithmetic per row on a wider launch (bench/2026-12-10-q4-router)
            _state["router_calls"] += 1
            lg = _router.gemv(x.reshape(T, H), w, TM=1, NSG=4, PRE=True)
        else:
            if _state["froute"] == 2:
                _state["router_fallbacks"] += 1
            lg = self.gate(x).reshape(T, NE)
        inds, scores = route_finish(lg)
    else:
        inds, scores = route(self, x)
    if inds.dtype != mx.uint32:
        inds = inds.astype(mx.uint32)
    if _state["remap"] is not None:
        inds = _state["remap"](self, inds.reshape(T, K8))
    if scores.dtype != mx.bfloat16:
        raise RuntimeError(f"fastq4.moe: scores are {scores.dtype}, kernels assume bfloat16")
    out = experts(x.reshape(T, H), inds.reshape(T, K8), scores.reshape(T, K8), _w(self),
                  rps_gu=_state["rps_gu"], rps_dn=_state["rps_dn"], nsh_gu=_state["nsh_gu"], nsh_dn=_state["nsh_dn"])
    return out.reshape(1, T, H)


def install(max_t=1, sgv=8, rps_gu=4, rps_dn=4, nsh_gu=1, nsh_dn=1, froute=0):
    """Patch Qwen4ExpSparseMoeBlock.__call__ (idempotent); fused experts for batch 1, T <= max_t.
    froute: 0 stock routing; 1 the gate (MLX gemv) then route_finish; 2 fastq4/router.py's wide gemv then route_finish."""
    global _router
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpSparseMoeBlock
    from . import router as _router
    if _state["prev"] is None:
        _state["prev"] = Qwen4ExpSparseMoeBlock.__call__
        Qwen4ExpSparseMoeBlock.__call__ = _call
    _state.update(on=True, max_t=max_t, sgv=sgv, rps_gu=rps_gu, rps_dn=rps_dn, nsh_gu=nsh_gu, nsh_dn=nsh_dn,
                  froute=int(froute))


def set_enabled(on):
    _state["on"] = bool(on)


def uninstall():
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpSparseMoeBlock
    if _state["prev"] is not None:
        Qwen4ExpSparseMoeBlock.__call__ = _state["prev"]
        _state["prev"] = None
    set_enabled(False)
