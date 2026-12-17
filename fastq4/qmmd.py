"""Dense quantized matmul for prompt chunks (nn.QuantizedLinear at T > 1), meant to be bit-identical to MLX 0.32.5's
qmm_t with larger tiles.

Every dense projection in Qwen4's prefill (GDN in_proj_qkv / in_proj_z / out_proj, attention q/k/v/o, the indexer's
index_qk_proj, the shared experts, the hyper-connection down projection) is an 8-bit, group-64 nn.QuantizedLinear;
for a chunk of T rows stock calls mx.quantized_matmul(transpose=True), whose GPU kernel for these shapes is
affine_qmm_t: tiles of BM x BN = 32 x 32 outputs, K in blocks of BK = 32, four SIMD groups (2 x 2), each output an
8x8 MMA fragment accumulated in float over K in ascending blocks of 8, then rounded to bf16 once.

The kernel here is qmm_t_impl's body (quantized.h) with the tile as a template parameter: the same x loader
(steel BlockLoader, a plain copy), the same weight loader (QuantizedBlockLoader: scale * q + bias in T, the same
code), the same BlockMMA (8x8 simdgroup MMAs, float accumulators) and the same K order. A larger tile changes which
threadgroup computes an output and how often x and the weights are read from memory, not the sum an output gets,
so it is exact if stock really runs qmm_t for the shape (not qmv, not split-k): bench/2026-12-07-q4-qmmd checks it
bit for bit per shape and per row count.

Only aligned shapes: N % BN == 0, K % BK == 0, K % 64 == 0; the M tail uses stock's load_safe / store_result_safe.
Everything else goes to stock (STATS counts why).

[2026-12-07, after Stage 0 (bench/2026-12-07-q4-qmmd): _stock_qmm_t is MLX 0.32.5's own dispatch rule
(mlx/backend/metal/quantized.cpp: dispatch_qmm_t, qmm_splitk; no NAX on this GPU) and qmmd runs only where it says
stock runs qmm_t; install refuses another MLX version or GPU family. 8-bit only (the bits Stage 0 tested). Calls with
fewer than MIN_M rows return to stock before any other check (decode). STATS["shapes"] counts calls per (K, N) and
route.]
"""
import math

import mlx.core as mx
import mlx.nn as nn

from . import mlxsrc

MIN_M = 64                 # fewer rows: stock (MLX runs qmv for small M; never take its place)
DEFAULT = None             # (BM, BN, BK, WM, WN) for shapes not in CFG; None = stock
CFG = {}                   # (K, N) -> (BM, BN, BK, WM, WN)
STATS = {"calls": 0, "fallbacks": 0, "small": 0, "reasons": {}, "shapes": {}}
MLX_VERSION = "0.32.5"     # the version whose dispatch rule _stock_qmm_t copies

SRC = r"""
  constexpr int BK = BKT;
  constexpr int BK_padded = BK + 16 / sizeof(T);
  constexpr int TGP = WM * WN * 32;
  using mma_t = mlx::steel::BlockMMA<T, T, BM, BN, BK, WM, WN, false, true, BK_padded, BK_padded>;
  using loader_x_t = mlx::steel::BlockLoader<T, BM, BK, BK_padded, 1, TGP>;
  using loader_w_t = QuantizedBlockLoader<T, BN, BK, BK_padded, 1, TGP, 64, BITS>;
  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];
  const ushort sg = simdgroup_index_in_threadgroup, sl = thread_index_in_simdgroup;
  constexpr int pack_factor = get_pack_factor<BITS, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<BITS>();
  constexpr int K_w = KK * bytes_per_pack / pack_factor;
  constexpr int K_g = KK / 64;
  const int M = int(x_shape[0]);
  const int y_row = int(threadgroup_position_in_grid.y) * BM;
  const int y_col = int(threadgroup_position_in_grid.x) * BN;
  const short num_els = short(min(BM, M - y_row));
  loader_x_t loader_x(x + size_t(y_row) * KK, KK, Xs, sg, sl);
  loader_w_t loader_w((const device uint8_t*)w + size_t(y_col) * K_w, scales + size_t(y_col) * K_g,
                      biases + size_t(y_col) * K_g, KK, Ws, sg, sl);
  mma_t mma_op(sg, sl);
  if (num_els < BM) {
    for (int k = 0; k < KK; k += BK) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loader_x.load_safe(short2(BK, num_els));
      loader_w.load_unsafe();
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(Xs, Ws);
      loader_x.next();
      loader_w.next();
    }
  } else {
    for (int k = 0; k < KK; k += BK) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loader_x.load_unsafe();
      loader_w.load_unsafe();
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(Xs, Ws);
      loader_x.next();
      loader_w.next();
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device T* yp = y + size_t(y_row) * NOUT + y_col;
  if (num_els < BM) {
    mma_op.store_result_safe(yp, NOUT, short2(BN, num_els));
  } else {
    mma_op.store_result(yp, NOUT);
  }
"""
_K = []


def _kern():
    if not _K:
        hdr = mlxsrc.inline_headers(["steel/gemm/gemm.h", "quantized_utils.h", "quantized.h"])
        _K.append(mx.fast.metal_kernel(name="fq4_qmmd", input_names=["x", "w", "scales", "biases"],
                                       output_names=["y"], source=SRC, header=hdr, ensure_row_contiguous=True))
    return _K[0]


def qmm(x2, w, scales, biases, bits, cfg, _grid_rows=None):
    """x2 (M, K) @ dequantized w (N, K)^T -> (M, N), as mx.quantized_matmul(transpose=True, group_size=64)."""
    bm, bn, bk, wm, wn = cfg
    M, K = x2.shape
    N = w.shape[0]
    tiles = (M + bm - 1) // bm if _grid_rows is None else _grid_rows
    return _kern()(
        inputs=[x2, w, scales, biases],
        template=[("T", x2.dtype), ("BM", bm), ("BN", bn), ("BKT", bk), ("WM", wm), ("WN", wn), ("BITS", bits),
                  ("KK", K), ("NOUT", N)],
        grid=(N // bn * wm * wn * 32, tiles, 1), threadgroup=(wm * wn * 32, 1, 1),
        output_shapes=[(M, N)], output_dtypes=[x2.dtype])[0]


def _stock_qmm_t(M, N, K, group_size=64):
    """True if MLX 0.32.5 runs affine_qmm_t (32 x 32 tiles, no K split) for this non-batched product on an M1-family
    GPU (no NAX): M at or above the qmv row limit (at most 14 on applegpu_g13; callers pass M >= MIN_M), and
    qmm_splitk choosing a split of 1."""
    tiles = ((N + 31) // 32) * ((M + 31) // 32)
    split = max(1, 512 // tiles)
    k_align = group_size if group_size > 32 else 32
    split = min(split, K // k_align)
    while split > 1 and K % (split * k_align) != 0:
        split -= 1
    return split <= 1


def _why_not(self, x):
    if getattr(self, "mode", "affine") != "affine":
        return "mode"
    if self.group_size != 64 or self.bits != 8:
        return "quant"
    if "biases" not in self or self["biases"] is None:
        return "nobias"
    w = self["weight"]
    if w.ndim != 2 or w.dtype != mx.uint32 or x.dtype != mx.bfloat16 or self["scales"].dtype != mx.bfloat16:
        return "dtype"
    if x.ndim < 2:
        return "ndim"
    if math.prod(x.shape[:-1]) < MIN_M:
        return "small"
    K, N = x.shape[-1], w.shape[0]
    cfg = CFG.get((K, N), DEFAULT)
    if cfg is None:
        return "nocfg"
    if w.shape[1] * 32 // self.bits != K or N % cfg[1] or K % cfg[2] or K % 64:
        return "align"
    if not _stock_qmm_t(x.size // K, N, K, self.group_size):
        return "splitk"
    return cfg


def _note(reason, key):
    STATS["fallbacks"] += 1
    STATS["reasons"][reason] = STATS["reasons"].get(reason, 0) + 1
    _shape(key, reason)


def _shape(key, route):
    d = STATS["shapes"].setdefault(key, {})
    d[route] = d.get(route, 0) + 1


_orig = []


def _call(self, x):
    K = x.shape[-1]
    if x.size < MIN_M * K:                 # decode and other short calls: stock, nothing else checked
        STATS["small"] += 1
        return _orig[0](self, x)
    r = _why_not(self, x)
    N = self["weight"].shape[0]
    key = f"{K}x{N}b{self.bits}"
    if isinstance(r, str):
        _note(r, key)
        return _orig[0](self, x)
    STATS["calls"] += 1
    _shape(key, "qmmd")
    y = qmm(x.reshape(-1, K), self["weight"], self["scales"], self["biases"], self.bits, r)
    y = y.reshape(*x.shape[:-1], N)
    if "bias" in self:
        y = y + self["bias"]
    return y


def install(cfg=None, default=None):
    """Route nn.QuantizedLinear calls with >= MIN_M rows through qmm (per-shape cfg dict, default tile)."""
    global DEFAULT
    arch = mx.device_info().get("architecture", "") if hasattr(mx, "device_info") else mx.metal.device_info()["architecture"]
    if mx.__version__ != MLX_VERSION or not str(arch).startswith("applegpu_g13"):
        raise RuntimeError(f"qmmd copies MLX {MLX_VERSION}'s dispatch rule on applegpu_g13; found {mx.__version__}, {arch}")
    if cfg is not None:
        CFG.clear()
        CFG.update(cfg)
    if default is not None:
        DEFAULT = default
    if not _orig:
        _orig.append(nn.QuantizedLinear.__call__)
        nn.QuantizedLinear.__call__ = _call


def uninstall():
    if _orig:
        nn.QuantizedLinear.__call__ = _orig.pop()


def stats():
    return {"calls": STATS["calls"], "fallbacks": STATS["fallbacks"], "small": STATS["small"],
            "reasons": dict(STATS["reasons"]), "shapes": {k: dict(v) for k, v in STATS["shapes"].items()}}


# Stage 1 configs (bench/2026-12-07-q4-qmmd, Stage 0): the fastest exact tile per (K, N) at M = 2,048
T128x64 = (128, 64, 32, 2, 2)
T64x64 = (64, 64, 32, 2, 2)
STAGE1 = {(2048, 8192): T128x64, (2048, 4096): T128x64, (4096, 2048): T128x64, (2048, 640): T128x64,
          (512, 2048): T128x64, (2048, 512): T64x64}
