"""Qwen4's MoE router gate as a wider gemv, bit-exact against stock one-token decode.

`moe.install(froute=2)` runs `gemv(x, gate.weight, TM=1, NSG=4, PRE=True)` then moe.route_finish in place of the gate
(bench/2026-12-10-q4-router). `route1`, the same in one dispatch, is exact but slower than the two kernels; it stays
here as the record of that try.

Stock at T = 1 runs the router as `blk.gate(x)`: MLX 0.32.5's bf16 gemv (gemv.h GEMVKernel, out = W @ x for W
(256, 2048) row-major; 16 threadgroups of 4 simdgroups, 4 rows a thread), then fastq4.moe.route_finish (precise
softmax, stable top-8, normalised scores) in a second kernel. Each output row's arithmetic in GEMVKernel is fixed by
the kernel, not by the launch: lane l (of 32) accumulates `result += inter[tn] * v_coeff[tn]` in f32 over the
columns i*128 + 4l + tn (i = 0..15, tn = 0..3, in that order; inter is the bf16 weight, v_coeff the f32 input), then
`result += simd_shuffle_down(result, sn)` for sn = 16, 8, 4, 2, 1 and lane 0's value is cast to bf16. So any launch
that keeps one simdgroup per row and that per-lane order gives the same bits, and the launch can be wider.

`gemv` here is that arithmetic with a free launch: TM rows a simdgroup, NSG simdgroups a threadgroup; PRE 1 loads a
lane's weights for all 16 iterations before the sums, PRE 2 does so with 8-byte loads (16-bit T only), and
PRE = (p, 1) also preloads the input that way. `route1` adds
the route in the same dispatch: every simdgroup writes its logits with device atomics, fences them (device scope),
and bumps a per-module device counter; the last one to arrive fences, reads all logits back (atomics again) and runs
route_finish's code for each token, then resets the counter. No threadgroup waits on another, so
there is no grid barrier. T rows (MTP verify) are T one-token rows: the same per-row arithmetic for each token.

check_router.py tests the bits (f32 and bf16 gemv against mx.matmul, route1 against stock routing).
"""
import mlx.core as mx

from . import moe

H = moe.H       # 2048 (gemv K)
NE = moe.NE     # 256 experts (gemv rows)
K8 = moe.K8     # 8 per token

_kernels = {}

# Rows: simdgroup (tg * NSG + sg) owns rows r0 .. r0 + TM - 1 for every token. Per row, GEMVKernel's arithmetic.
_GEMV_BODY = r"""
  uint lane = thread_index_in_simdgroup;
  uint sg = simdgroup_index_in_threadgroup;
  uint tg = threadgroup_position_in_grid.x;
  int r0 = int(tg * NSG + sg) * TM;
  float result[TT][TM];
  for (int t = 0; t < TT; t++) for (int tm = 0; tm < TM; tm++) result[t][tm] = 0.0f;
  const device T* mat = w + size_t(r0) * KK;
#if PRE == 1
  T wv[16][TM][4];
  for (int i = 0; i < 16; i++)
    for (int tm = 0; tm < TM; tm++)
      for (int tn = 0; tn < 4; tn++) wv[i][tm][tn] = mat[tm * KK + i * 128 + lane * 4 + tn];
#elif PRE == 2
  // 16-bit T only: each lane's 4 values of an iteration as one 8-byte load
  uint2 wq[16][TM];
  for (int i = 0; i < 16; i++)
    for (int tm = 0; tm < TM; tm++) wq[i][tm] = *(const device uint2*)(mat + tm * KK + i * 128 + lane * 4);
#endif
#if PREX
  uint2 xq[TT][16];
  for (int t = 0; t < TT; t++)
    for (int i = 0; i < 16; i++) xq[t][i] = *(const device uint2*)(x + t * KK + i * 128 + lane * 4);
#endif
  for (int i = 0; i < 16; i++) {
    int bn = i * 128 + int(lane) * 4;
    float v_coeff[TT][4];
    for (int t = 0; t < TT; t++)
      for (int tn = 0; tn < 4; tn++) {
#if PREX
        uint u = (tn < 2) ? xq[t][i].x : xq[t][i].y;
        v_coeff[t][tn] = static_cast<float>(as_type<T>(ushort(u >> (16 * (tn % 2)))));
#else
        v_coeff[t][tn] = static_cast<float>(x[t * KK + bn + tn]);
#endif
      }
    for (int tm = 0; tm < TM; tm++) {
      T inter[4];
#if PRE == 1
      for (int tn = 0; tn < 4; tn++) inter[tn] = wv[i][tm][tn];
#elif PRE == 2
      for (int tn = 0; tn < 4; tn++) {
        uint u = (tn < 2) ? wq[i][tm].x : wq[i][tm].y;
        inter[tn] = as_type<T>(ushort(u >> (16 * (tn % 2))));
      }
#else
      for (int tn = 0; tn < 4; tn++) inter[tn] = mat[tm * KK + bn + tn];
#endif
      for (int t = 0; t < TT; t++)
        for (int tn = 0; tn < 4; tn++) result[t][tm] += inter[tn] * v_coeff[t][tn];
    }
  }
  for (int t = 0; t < TT; t++)
    for (int tm = 0; tm < TM; tm++)
      for (ushort sn = 16; sn >= 1; sn >>= 1) result[t][tm] += simd_shuffle_down(result[t][tm], sn);
"""

_GEMV_SRC = _GEMV_BODY + r"""
  if (lane == 0)
    for (int t = 0; t < TT; t++)
      for (int tm = 0; tm < TM; tm++) out[t * NR + r0 + tm] = static_cast<T>(result[t][tm]);
"""

# route1: the gemv, then the last-arrival route (fastq4/moe.py _ROUTE_SRC's arithmetic, logits read by atomics).
_R1_SRC = _GEMV_BODY + r"""
  device atomic_uint* lg = (device atomic_uint*)logits;
//DEPS
  if (lane == 0)
    for (int t = 0; t < TT; t++)
      for (int tm = 0; tm < TM; tm++) {
        bfloat16_t b = static_cast<bfloat16_t>(result[t][tm]);
        atomic_store_explicit(lg + t * NR + r0 + tm, uint(as_type<ushort>(b)), memory_order_relaxed);
      }
  // Each simdgroup publishes its rows and fences them device-wide (FENCE; threadgroup_barrier orders only within a
  // threadgroup: without the fences the last reader saw stale rows in 1 of ~6,000 dispatches, check_router stress).
  // CNT 0: every simdgroup counts itself, the last of NTG * NSG runs the route for all tokens.
  // CNT 1: one count per threadgroup after a threadgroup barrier; in the last threadgroup simdgroup t routes token t.
#if FENCE
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#endif
#if CNT == 0
  uint prev = 0;
  if (lane == 0) prev = atomic_fetch_add_explicit((device atomic_uint*)(ctr), 1u, memory_order_relaxed);
  prev = simd_broadcast(prev, 0);
  if (prev != NTG * NSG - 1) return;
#else
  threadgroup_barrier(mem_flags::mem_device);
  threadgroup uint is_last;
  if (sg == 0 && lane == 0)
    is_last = (atomic_fetch_add_explicit((device atomic_uint*)(ctr), 1u, memory_order_relaxed) == NTG - 1) ? 1u : 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (is_last == 0u) return;
#endif
#if FENCE
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#endif
#if CNT == 0
  if (lane == 0) atomic_store_explicit((device atomic_uint*)(ctr), 0u, memory_order_relaxed);
#else
  if (sg == 0 && lane == 0) atomic_store_explicit((device atomic_uint*)(ctr), 0u, memory_order_relaxed);
#endif
#if CNT == 0
  for (uint t = 0; t < TT; t++) {
#else
  for (uint t = sg; t < TT; t += NSG) {
#endif
  float a[4], b[4];
  for (int i = 0; i < 4; i++) {
    uint ua = atomic_load_explicit(lg + t * NR + lane * 4 + i, memory_order_relaxed);
    uint ub = atomic_load_explicit(lg + t * NR + 128 + lane * 4 + i, memory_order_relaxed);
    a[i] = float(as_type<bfloat16_t>(ushort(ua)));
    b[i] = float(as_type<bfloat16_t>(ushort(ub)));
  }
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
  }
"""


def _defs(TT, TM, NSG, PRE, NTG, extra=""):
    pre, prex = (PRE, 0) if not isinstance(PRE, tuple) else PRE
    return (f"#define TT {TT}\n#define TM {TM}\n#define NSG {NSG}\n#define PRE {int(pre)}\n#define PREX {int(prex)}\n"
            f"#define NTG {NTG}\n"
            f"#define KK {H}\n#define NR {NE}\n" + extra)


def _pn(PRE):
    return "_".join(str(int(v)) for v in PRE) if isinstance(PRE, tuple) else str(int(PRE))


def _gemv_kernel(TT, TM, NSG, PRE):
    key = ("gemv", TT, TM, NSG, PRE)
    k = _kernels.get(key)
    if k is None:
        src = _defs(TT, TM, NSG, PRE, NE // (TM * NSG)) + _GEMV_SRC
        k = mx.fast.metal_kernel(name=f"fq4_router_gemv_{TT}_{TM}_{NSG}_{_pn(PRE)}", input_names=["x", "w"],
                                 output_names=["out"], source=src, header=moe.HEADER, ensure_row_contiguous=True)
        _kernels[key] = k
    return k


def gemv(x, w, TM=1, NSG=4, PRE=False):
    """x (T, 2048), w (256, 2048), same float dtype -> (T, 256): each row as stock's one-token gemv computes it."""
    TT = x.shape[0]
    assert w.shape == (NE, H) and x.shape[1] == H and NE % (TM * NSG) == 0
    ntg = NE // (TM * NSG)
    k = _gemv_kernel(TT, TM, NSG, PRE)
    return k(inputs=[x, w], template=[("T", x.dtype)], grid=(ntg * NSG * 32, 1, 1),
             threadgroup=(NSG * 32, 1, 1), output_shapes=[(TT, NE)], output_dtypes=[x.dtype])[0]


def _r1_kernel(TT, TM, NSG, PRE, acc, ndep, cnt, fence):
    key = ("r1", TT, TM, NSG, PRE, acc, ndep, cnt, fence)
    k = _kernels.get(key)
    if k is None:
        ntg = NE // (TM * NSG)
        touch = "".join(f"  if (tg > 100000u) atomic_store_explicit(lg, uint(dep{i}[0] != 0), memory_order_relaxed);\n"
                        for i in range(ndep))   # binds the deps; never runs
        src = (_defs(TT, TM, NSG, PRE, ntg, f"#define ACC {acc}\n#define CNT {cnt}\n#define FENCE {int(fence)}\n")
               + _R1_SRC.replace("//DEPS\n", touch))
        k = mx.fast.metal_kernel(name=f"fq4_router_r1_{TT}_{TM}_{NSG}_{_pn(PRE)}_{acc}_{ndep}_{cnt}_{int(fence)}",
                                 input_names=["x", "w", "ctr"] + [f"dep{i}" for i in range(ndep)],
                                 output_names=["inds", "scores", "logits"], source=src, header=moe.HEADER,
                                 ensure_row_contiguous=True)
        _kernels[key] = k
    return k


def counter():
    """A device counter for one module's route1 (must start at 0; route1 leaves it at 0)."""
    c = mx.zeros((64,), dtype=mx.uint32)   # >= 8 elements: MLX binds tiny inputs as constant
    mx.eval(c)
    return c


def route1(x, w, ctr, TM=1, NSG=4, PRE=False, acc="bfloat16_t", deps=(), cnt=0, fence=True):
    """x (T, 2048) bf16, w (256, 2048) bf16, ctr from counter() -> inds (T, 8) uint32, scores (T, 8) bf16,
    logits (T, 256) uint32 (bf16 bits), as stock's one-token gemv + route_finish per row. `deps`: extra inputs the
    kernel ignores (timing chains: they order this dispatch after their producers). cnt: see _R1_SRC; fence=False
    is unsafe (timing only)."""
    TT = x.shape[0]
    assert w.shape == (NE, H) and x.shape[1] == H and x.dtype == mx.bfloat16 and w.dtype == mx.bfloat16
    assert NE % (TM * NSG) == 0
    ntg = NE // (TM * NSG)
    k = _r1_kernel(TT, TM, NSG, PRE, acc, len(deps), cnt, fence)
    return k(inputs=[x, w, ctr] + list(deps), template=[("T", mx.bfloat16)], grid=(ntg * NSG * 32, 1, 1),
             threadgroup=(NSG * 32, 1, 1), output_shapes=[(TT, K8), (TT, K8), (TT, NE)],
             output_dtypes=[mx.uint32, mx.bfloat16, mx.uint32])
