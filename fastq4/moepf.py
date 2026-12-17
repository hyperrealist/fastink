"""Routed experts for Qwen4 prompt chunks: two gather kernels, bit-identical to stock mlx-vlm 0.8.3 on MLX 0.32.5.

Stock `SwitchGLU.__call__` for a chunk of T > 8 tokens sorts the T*8 routes by expert (argsort), gathers the rows of
x in that order, runs `gather_qmm` (sorted, transpose) for up and for gate, the compiled swiglu, `gather_qmm` for
down, then gathers the rows back into route order (argsort of the order, a take of T*8 x 2048 values).

Here (bench/2026-12-07-q4-moepf):
  up : one kernel for gate, up and swiglu. It reads each x tile once for both projections (two weight loaders, two
       accumulators), takes x's rows through the sort order (no gathered copy of x), and in the epilogue applies
       swiglu as stock's compiled kernel does: bf16 gate and up, silu(gate) from a 65,536-entry table made by stock's
       own `swiglu(g, 1)`, then a bf16 multiply. Tiles of 32 x 64; the MMAs of an 8-row fragment that lies wholly
       past the tile's last route are skipped (a switch on the live count, so each case is straight-line code).
  down: one kernel that writes each output row to its place in route order (no unsort gather). Tiles of 32 x 64.
Both are built from MLX's own BlockMMA (8x8 simdgroup MMAs, float accumulators, K blocks of 32 in order) and
QuantizedBlockLoader (4-bit, group 64), as the gather_qmm_rhs kernel stock uses for these shapes; skipped fragments
change no other fragment's sums. moe_micro.py and moe_micro2.py there checked every variant bit for bit against
stock on random and on captured model data; check_moepf.py checks this module against the stock module.

Stock runs gather_qmm_rhs only when routes / experts >= 4 (MLX 0.32.5 GatherQMM::eval_gpu; other kernels round
differently), so chunks of fewer than MIN_T tokens (or anything else unusual) go to stock.
"""
import mlx.core as mx

from . import mlxsrc

MIN_T = 128          # T*8 >= 4 * 256 routes
UP_CFG = (32, 64, 2, 2, 32, 3)     # BM, BN, WM, WN, BK, guard (0: BlockMMA::mma, 3: skip dead fragments)
DN_CFG = (32, 64, 2, 2, 32, 0)

GHDR = r"""
template <typename M, int BK, int WM, int WN, int LIVE>
METAL_FUNC void gmma(thread M& m, const threadgroup bfloat16_t* As, const threadgroup bfloat16_t* Bs) {
  using F = typename M::MMAFrag_acc_t;
  As += m.As_offset;
  Bs += m.Bs_offset;
  STEEL_PRAGMA_UNROLL
  for (short kk = 0; kk < BK; kk += 8) {
    simdgroup_barrier(mem_flags::mem_none);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < LIVE; i++) {
      F::load(m.Atile.frag_at(i, 0), &As[i * 8 * WM * M::A_str_m], mlx::steel::Int<M::A_str_m>{},
              mlx::steel::Int<M::A_str_k>{});
    }
    simdgroup_barrier(mem_flags::mem_none);
    m.Btile.template load<bfloat16_t, 1, WN, M::B_str_k, M::B_str_n>(Bs);
    simdgroup_barrier(mem_flags::mem_none);
    STEEL_PRAGMA_UNROLL
    for (short mm = 0; mm < LIVE; ++mm) {
      STEEL_PRAGMA_UNROLL
      for (short n = 0; n < M::TN; ++n) {
        short ns = (mm % 2) ? (M::TN - 1 - n) : n;
        F::mma(m.Ctile.frag_at(mm, ns), m.Atile.frag_at(mm, 0), m.Btile.frag_at(0, ns), m.Ctile.frag_at(mm, ns));
      }
    }
    As += M::tile_stride_a;
    Bs += M::tile_stride_b;
  }
}

template <typename M, int BK, int WM, int WN>
METAL_FUNC void smma(thread M& m, const threadgroup bfloat16_t* As, const threadgroup bfloat16_t* Bs, short live) {
  switch (live) {
    case 0: break;
    case 1: gmma<M, BK, WM, WN, (1 < M::TM ? 1 : M::TM)>(m, As, Bs); break;
    case 2: gmma<M, BK, WM, WN, (2 < M::TM ? 2 : M::TM)>(m, As, Bs); break;
    case 3: gmma<M, BK, WM, WN, (3 < M::TM ? 3 : M::TM)>(m, As, Bs); break;
    default: gmma<M, BK, WM, WN, M::TM>(m, As, Bs); break;
  }
}
"""

SRC = r"""
  constexpr int BK = BKT;
  constexpr int BK_padded = BK + 16 / sizeof(bfloat16_t);
  constexpr int TGP = WM * WN * 32;
  using mma_t = mlx::steel::BlockMMA<bfloat16_t, bfloat16_t, BM, BN, BK, WM, WN, false, true, BK_padded, BK_padded>;
  using loader_w_t = QuantizedBlockLoader<bfloat16_t, BN, BK, BK_padded, 1, TGP, 64, 4>;
  threadgroup bfloat16_t Xs[BM * BK_padded];
  threadgroup bfloat16_t Wa[BN * BK_padded];
  threadgroup bfloat16_t Wb[BN * BK_padded];
  const ushort sg = simdgroup_index_in_threadgroup, sl = thread_index_in_simdgroup;
  const uint lid = thread_index_in_threadgroup;
  const int RR = meta[0], NE = meta[1];
  int y_row; int group; short tgp_bm;
  if (!schedule_row_tile<BM>(offsets, NE, RR, threadgroup_position_in_grid.y, sl, y_row, group, tgp_bm)) {
    return;
  }
  const int y_col = threadgroup_position_in_grid.x * BN;
  constexpr int K_w = KK / 2;
  constexpr int K_g = KK / 64;
  const size_t stride_w = size_t(NOUT) * K_w, stride_s = size_t(NOUT) * K_g;
  loader_w_t la((const device uint8_t*)wa + group * stride_w + size_t(y_col) * K_w,
                sa + group * stride_s + y_col * K_g, ba + group * stride_s + y_col * K_g, KK, Wa, sg, sl);
  mma_t ma(sg, sl);
  const short tm0 = 8 * (sg / WN);
  short live = (tgp_bm - tm0 + 8 * WM - 1) / (8 * WM);
  live = live < 0 ? 0 : (live > mma_t::TM ? short(mma_t::TM) : live);
FUSE_DECL
  constexpr int XN = BM * BK / 8 / TGP;
  int srow[XN];
  for (int q = 0; q < XN; q++) {
    int e = lid + q * TGP;
    int r = e / (BK / 8);
    srow[q] = (r < tgp_bm) ? int(ROWSRC) : -1;
  }
  for (int k0 = 0; k0 < KK; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int q = 0; q < XN; q++) {
      int e = lid + q * TGP;
      int r = e / (BK / 8), c = (e % (BK / 8)) * 8;
      uint4 v = uint4(0);
      if (srow[q] >= 0) {
        v = *((const device uint4*)(x + size_t(srow[q]) * KK + k0 + c));
      }
      *((threadgroup uint4*)(Xs + r * BK_padded + c)) = v;
    }
    la.load_unsafe();
FUSE_LOAD
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (GUARD == 0) { ma.mma(Xs, Wa); } else { smma<mma_t, BK, WM, WN>(ma, Xs, Wa, live); }
FUSE_MMA
    la.next();
FUSE_NEXT
  }
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < mma_t::TM; i++) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < mma_t::TN; j++) {
      int r = ma.sm + i * mma_t::TM_stride;
      int c = ma.sn + j * mma_t::TN_stride;
      if (r < tgp_bm) {
        thread const auto& fa = ma.Ctile.frag_at(i, j);
FUSE_EPI
      }
    }
  }
"""
FUSE = {
    "up": dict(DECL="""  loader_w_t lb((const device uint8_t*)wb + group * stride_w + size_t(y_col) * K_w,
                sb + group * stride_s + y_col * K_g, bb + group * stride_s + y_col * K_g, KK, Wb, sg, sl);
  mma_t mb(sg, sl);
  const device uint16_t* lu = (const device uint16_t*)lut;""", LOAD="    lb.load_unsafe();",
               MMA="    if (GUARD == 0) { mb.mma(Xs, Wb); } else { smma<mma_t, BK, WM, WN>(mb, Xs, Wb, live); }",
               NEXT="    lb.next();",
               EPI="""        thread const auto& fb = mb.Ctile.frag_at(i, j);
        for (short t = 0; t < 2; t++) {
          bfloat16_t g = static_cast<bfloat16_t>(fa[t]);
          bfloat16_t u = static_cast<bfloat16_t>(fb[t]);
          bfloat16_t s = as_type<bfloat16_t>(lu[as_type<uint16_t>(g)]);
          y[size_t(y_row + r) * NOUT + y_col + c + t] = s * u;
        }""",
               ROWSRC="rows[y_row + r]"),
    "down": dict(DECL="", LOAD="", MMA="", NEXT="",
                 EPI="""        const size_t orow_ = size_t(rows[y_row + r]);
        for (short t = 0; t < 2; t++) {
          y[orow_ * NOUT + y_col + c + t] = static_cast<bfloat16_t>(fa[t]);
        }""",
                 ROWSRC="(y_row + r)"),
}
_K = {}
_LUT = []


def _kern(kind):
    if kind not in _K:
        s = SRC
        for name, val in FUSE[kind].items():
            s = s.replace(name if name == "ROWSRC" else "FUSE_" + name, val)
        hdr = mlxsrc.inline_headers(["steel/gemm/gemm.h", "quantized_utils.h", "quantized.h"]) + GHDR
        names = ["x", "rows", "offsets", "wa", "sa", "ba", "meta"]
        if kind == "up":
            names += ["wb", "sb", "bb", "lut"]
        _K[kind] = mx.fast.metal_kernel(name=f"fq4_moepf_{kind}", input_names=names, output_names=["y"], source=s,
                                        header=hdr, ensure_row_contiguous=True)
    return _K[kind]


def lut():
    """silu on every bf16 bit pattern, by stock's compiled swiglu (gate * 1 is exact)."""
    if not _LUT:
        from mlx_vlm.models.activations import swiglu
        allx = mx.arange(65536, dtype=mx.uint32).astype(mx.uint16).view(mx.bfloat16)
        t = swiglu(allx, mx.ones_like(allx))
        mx.eval(t)
        _LUT.append(t)
    return _LUT[0]


def _launch(kind, xin, rows, offsets, A, B, nout, kk, nroutes, ne, cfg):
    bm, bn, wm, wn, bk, guard = cfg
    tiles = (nroutes + bm - 1) // bm + ne
    meta = mx.array([nroutes, ne], dtype=mx.int32)
    ins = [xin, rows, offsets, A["weight"], A["scales"], A["biases"], meta]
    if kind == "up":
        ins += [B["weight"], B["scales"], B["biases"], lut()]
    return _kern(kind)(
        inputs=ins,
        template=[("BM", bm), ("BN", bn), ("WM", wm), ("WN", wn), ("KK", kk), ("NOUT", nout), ("BKT", bk),
                  ("GUARD", guard)],
        grid=(nout // bn * wm * wn * 32, tiles, 1), threadgroup=(wm * wn * 32, 1, 1),
        output_shapes=[(nroutes, nout)], output_dtypes=[mx.bfloat16])[0]


def experts(glu, x, indices, up_cfg=None, dn_cfg=None):
    """SwitchGLU(x, indices) for x (1, T, H) bf16, indices (1, T, K): (1, T, K, H), as stock."""
    T, H = x.shape[1], x.shape[2]
    K = indices.shape[-1]
    E = glu.gate_proj["weight"].shape[0]
    I = glu.gate_proj["weight"].shape[1]
    R = T * K
    flat = indices.reshape(-1)
    order = mx.argsort(flat)                        # as stock's _gather_sort
    counts = mx.zeros((E,), mx.int32).at[flat].add(mx.ones((R,), mx.int32))
    offsets = mx.cumsum(counts) - counts            # first sorted route of each expert
    rows = (order // K).astype(mx.int32)            # x row of each sorted route
    act = _launch("up", x.reshape(T, H), rows, offsets, glu.gate_proj, glu.up_proj, I, H, R, E, up_cfg or UP_CFG)
    y = _launch("down", act, order.astype(mx.int32), offsets, glu.down_proj, None, H, I, R, E, dn_cfg or DN_CFG)
    return y.reshape(1, T, K, H)


_state = {"on": False, "prev": None, "min_t": MIN_T, "raw": False, "calls": 0, "fallbacks": 0}


def _q4(p, out, inn):
    from mlx_vlm.models.switch_layers import QuantizedSwitchLinear
    return (type(p) is QuantizedSwitchLinear and p.bits == 4 and p.group_size == 64 and p.mode == "affine"
            and "bias" not in p and p.get("biases") is not None and p["scales"].dtype == mx.bfloat16
            and p["biases"].dtype == mx.bfloat16 and tuple(p["weight"].shape[1:]) == (out, inn // 8))


def fits(glu, x, indices, weights=None, shared=None, residual=None):
    from mlx_vlm.models.switch_layers import SwiGLU
    if glu.training or weights is not None or shared is not None or residual is not None:
        return False
    if x.ndim != 3 or x.shape[0] != 1 or x.shape[1] < _state["min_t"] or x.dtype != mx.bfloat16:
        return False
    if indices.ndim != 3 or tuple(indices.shape[:2]) != tuple(x.shape[:2]):
        return False
    if type(glu.activation) is not SwiGLU:
        return False
    g = glu.gate_proj
    E, I, H = g["weight"].shape[0], g["weight"].shape[1], x.shape[2]
    if g.num_experts != glu.num_experts or E > 32 * 1024 or H % 64 or I % 64:
        return False
    if indices.size < 4 * E and not _state["raw"]:   # stock's gather_qmm_rhs condition (routes / experts >= 4)
        return False
    return (_q4(g, I, H) and _q4(glu.up_proj, I, H) and _q4(glu.down_proj, H, I)
            and glu.up_proj["weight"].shape[0] == E and glu.down_proj["weight"].shape[0] == E)


def _call(self, x, indices, weights=None, shared=None, residual=None):
    if not _state["on"] or not fits(self, x, indices, weights, shared, residual):
        if _state["on"]:
            _state["fallbacks"] += 1
        return _state["prev"](self, x, indices, weights, shared, residual)
    _state["calls"] += 1
    return self._combine(experts(self, x, indices), None, None, None)


def install(min_t=MIN_T, raw=False):
    """Patch SwitchGLU.__call__ (idempotent): prompt chunks of at least min_t tokens take the kernels above.
    raw=True drops the route-count condition (for check_moepf --raw only: not exact below it)."""
    from mlx_vlm.models.switch_layers import SwitchGLU
    if _state["prev"] is None:
        _state["prev"] = SwitchGLU.__call__
        SwitchGLU.__call__ = _call
    _state.update(on=True, min_t=min_t, raw=raw)


def set_enabled(on):
    _state["on"] = bool(on)


def uninstall():
    from mlx_vlm.models.switch_layers import SwitchGLU
    if _state["prev"] is not None:
        SwitchGLU.__call__ = _state["prev"]
        _state["prev"] = None
    set_enabled(False)


def stats():
    return {k: _state[k] for k in ("calls", "fallbacks")}
