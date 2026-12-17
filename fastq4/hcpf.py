"""Qwen4 hyper-connections for prefill chunks (batch 1, MIN_T <= T <= MAX_T rows), bit-exact against stock at the same T.

Stock `Qwen4ExpGatedResidual` on a 2,048-token chunk (mlx-vlm 0.8.3, MLX 0.32.5, M1 Max) takes about 6 ms, and the
layer adds stock's injection (hyper + branch * w) before each one. Measured on random weights
(bench/2026-12-07-q4-hcpf/, exploratory): stock's injection, grouped norm, activation, stream mix and injection gate
give the same bits per token at T = 2,048 as at T = 1. fastq4.hc.norm (the decode kernel) equals stock's
T = 2,048 injection + norm bit for bit. Stock's projections run MLX's tiled qmm (qmm_t, 32 x 32 x 32 tiles) from
T = 33 on, and a kernel built from MLX's own qmm_t pieces (steel BlockMMA, QuantizedBlockLoader: same dequantization,
same 8-wide MMA steps in K order) gives stock's bits with any tile shape. So, per hyper-connection:

  norm   fastq4.hc.norm: [the previous injection, hyper + branch * w,] then the grouped RMS norm, one kernel
  down   stock (the module's QuantizedLinear: qmm_t), then stock's compiled activation
  upmix  mx.dequantize of the up weights (the same bf16 values qmm_t's loader makes: float(scale) * q + float(bias),
         rounded; 0.07 ms), then one kernel: the up projection (steel BlockMMA, as qmm_t; a threadgroup owns columns
         j0..j0+15 of all four streams) with the stream mix in its epilogue: mixed = mean_s(sigmoid(up_s) * normed_s)
         with stock's per-token arithmetic (bf16 Sigmoid by a table of MLX's own sigmoid over all 65,536 bf16 values;
         Multiply; the col_reduce order; x 0.25 in bf16), so the (T, 8192) up output is never written
  inject stock (_row_invariant_quantized_projection: one gather_qmm per row) and stock's compiled gate

Below MIN_T stock's up projection takes other kernels (qmv-like at T <= 32), so fused.py keeps stock there.
"""
import mlx.core as mx
from mlx_vlm.models.qwen4_exp import language as L

from . import hc, mlxsrc

MIN_T = 64
MAX_T = 2048
BM, BK, J = 64, 16, 16   # upmix tile: 64 rows x (4 streams x 16 columns); fastest of 18 variants tried (all exact;
                         # 8 with MLX's quantized loader, 10 more with bf16 weights and/or 8-wide epilogue I/O)

_UPMIX_SRC = r"""
  constexpr int BM = BMv, BK = BKv, J = Jv, BN = 4 * J, WM = 2, WN = 2, V = 8;
  constexpr int BK_padded = BK + 16 / sizeof(bfloat16_t);
  threadgroup bfloat16_t Xs[BM * BK_padded];
  threadgroup bfloat16_t Ws[BN * BK_padded];
  threadgroup bfloat16_t Cs[BM * BN];
  using mma_t = mlx::steel::BlockMMA<bfloat16_t, bfloat16_t, BM, BN, BK, WM, WN, false, true, BK_padded, BK_padded>;
  using loader_x_t = mlx::steel::BlockLoader<bfloat16_t, BM, BK, BK_padded, 1, WM * WN * 32>;
  using loader_w_t = mlx::steel::BlockLoader<bfloat16_t, J, BK, BK_padded, 1, WM * WN * 32>;
  const int M = MM, K = 256;
  const int y_row = threadgroup_position_in_grid.y * BM;
  const int j0 = threadgroup_position_in_grid.x * J;
  ushort sg = simdgroup_index_in_threadgroup, sl = thread_index_in_simdgroup;
  loader_x_t loader_x(x + y_row * K, K, Xs, sg, sl);
  loader_w_t lw0(wd + (0 * 2048 + j0) * K, K, Ws + 0 * J * BK_padded, sg, sl);
  loader_w_t lw1(wd + (1 * 2048 + j0) * K, K, Ws + 1 * J * BK_padded, sg, sl);
  loader_w_t lw2(wd + (2 * 2048 + j0) * K, K, Ws + 2 * J * BK_padded, sg, sl);
  loader_w_t lw3(wd + (3 * 2048 + j0) * K, K, Ws + 3 * J * BK_padded, sg, sl);
  mma_t mma_op(sg, sl);
  const short num_els = min(BM, M - y_row);
  for (int k = 0; k < K; k += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (num_els < BM) {
      loader_x.load_safe(short2(BK, num_els));
    } else {
      loader_x.load_unsafe();
    }
    lw0.load_unsafe();
    lw1.load_unsafe();
    lw2.load_unsafe();
    lw3.load_unsafe();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mma_op.mma(Xs, Ws);
    loader_x.next();
    lw0.next();
    lw1.next();
    lw2.next();
    lw3.next();
  }
  // the tile as stock's store_result writes it (float accumulator -> bf16), kept in threadgroup memory
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < mma_t::TM; i++) {
    STEEL_PRAGMA_UNROLL
    for (short jj = 0; jj < mma_t::TN; jj++) {
      thread const auto& acc = mma_op.Ctile.frag_at(i, jj);
      int r = mma_op.sm + i * mma_t::TM_stride;
      int c = mma_op.sn + jj * mma_t::TN_stride;
      Cs[r * BN + c] = static_cast<bfloat16_t>(acc[0]);
      Cs[r * BN + c + 1] = static_cast<bfloat16_t>(acc[1]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto z = static_cast<bfloat16_t>(0);
  auto quarter = static_cast<bfloat16_t>(0.25);
  const device uint16_t* lu = (const device uint16_t*)lut;
  for (int e = thread_index_in_threadgroup; e < BM * J / V; e += WM * WN * 32) {
    int r = e / (J / V), c0 = (e % (J / V)) * V;
    if (r >= num_els) {
      break;
    }
    int t = y_row + r;
    vec<bfloat16_t, V> nv[4];
    for (int s = 0; s < 4; s++) {
      nv[s] = *((const device vec<bfloat16_t, V>*)(normed + t * 8192 + s * 2048 + j0 + c0));
    }
    vec<bfloat16_t, V> outv;
    for (int q = 0; q < V; q++) {
      bfloat16_t tot[4];
      for (int s = 0; s < 4; s++) {
        bfloat16_t u = Cs[r * BN + s * J + c0 + q];
        bfloat16_t sgm = as_type<bfloat16_t>(lu[as_type<uint16_t>(u)]);
        bfloat16_t p = hcx::Multiply()(sgm, static_cast<bfloat16_t>(nv[s][q]));
        tot[s] = hcx::SumOp()(p, z);
      }
      bfloat16_t total = tot[0];
      for (int s = 1; s < 4; s++) {
        total = hcx::SumOp()(tot[s], total);
      }
      outv[q] = hcx::Multiply()(total, quarter);
    }
    *((device vec<bfloat16_t, V>*)(mixed + t * 2048 + j0 + c0)) = outv;
  }
"""
_k = {}
_ops = {}


def _lut():
    """MLX's sigmoid of every bf16 bit pattern (uncompiled and compiled mx.sigmoid agree on all 65,536)."""
    t = _k.get("lut")
    if t is None:
        allx = mx.arange(65536, dtype=mx.uint32).astype(mx.uint16).view(mx.bfloat16)
        t = _k["lut"] = mx.sigmoid(allx)
        mx.eval(t)
    return t


def _pointwise():
    if not _ops:
        _ops["act"], _ops["mix"], _ops["gate"] = L._qwen4_hyper_pointwise(hc.HC, hc.H)
    return _ops["act"], _ops["gate"]


def upmix(a, normed, lin):
    """mean_s(sigmoid((a @ W_up^T)_s) * normed_s): a (T, 256), normed (T, 8192) bf16 -> (T, 2048) bf16."""
    k = _k.get("upmix")
    if k is None:
        hdr = mlxsrc.inline_headers(["steel/gemm/gemm.h", "quantized_utils.h", "quantized.h"]) + hc.HEADER
        src = _UPMIX_SRC.replace("BMv", str(BM)).replace("BKv", str(BK)).replace("Jv", str(J))
        k = _k["upmix"] = mx.fast.metal_kernel(
            name="fq4_hcpf_upmix", input_names=["wd", "x", "normed", "lut", "MM"],
            output_names=["mixed"], source=src, header=hdr, ensure_row_contiguous=True)
    T = a.shape[0]
    wd = mx.dequantize(lin.weight, lin.scales, lin.biases, group_size=lin.group_size, bits=lin.bits)
    return k(inputs=[wd, a, normed, _lut(), T],
             grid=(hc.H // J * 128, (T + BM - 1) // BM, 1), threadgroup=(128, 1, 1),
             output_shapes=[(T, hc.H)], output_dtypes=[mx.bfloat16])[0]


def supported(gr):
    """The upmix kernel assumes 8-bit affine weights in groups of 64 for the up projection."""
    u = gr.input_mix_weight_up
    return (getattr(u, "bits", None) == 8 and getattr(u, "group_size", None) == 64
            and getattr(u, "mode", "affine") == "affine" and u.biases is not None and "bias" not in u
            and tuple(u.weight.shape) == (hc.HH, hc.LR * 8 // 32))


def gated_residual(gr, w, hyper, branch=None, injw=None):
    """Stock Qwen4ExpGatedResidual on hyper (T, 8192) [after hyper + branch * injw]; w = hc.weights(gr).

    Returns (mixed (T, 2048), hyper (T, 8192), injection weights (T, 4) or None for the final mixer).
    """
    nw, eps = w[0], w[1]
    T = hyper.shape[0]
    if branch is not None:
        hyper, normed = hc.norm(hyper, nw, eps, branch, injw)
    else:
        normed = hc.norm(hyper, nw, eps)
    act, gate = _pointwise()
    n3 = normed.reshape(1, T, hc.HH)
    a = act(gr.input_mix_weight_down(n3))
    mixed = upmix(a.reshape(T, hc.LR), normed, gr.input_mix_weight_up)
    if "block_inject_weight" not in gr:
        return mixed, hyper, None
    injection = gate(L._row_invariant_quantized_projection(gr.block_inject_weight, n3))
    return mixed, hyper, injection.reshape(T, hc.HC)
