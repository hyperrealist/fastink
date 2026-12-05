"""Grouped NVFP4 / MXFP8 expert GEMMs for prefill (SparseMoE, chunks of more than 8 tokens).

Stock mlx-vlm runs SwitchGLU: sort the T*8 (token, expert) routes, gather_qmm for gate and up, the
softcapped SwiGLU, gather_qmm for down, unsort, combine. ~26 ms per NVFP4 layer visit at 1024 tokens
on the M1 Max (44 visits per forward, layers 0-19), ~30 ms per MXFP8 visit (4, layers 20-23).

Here, after the stock router:
  * meta: per-expert route offsets and 32-row tile prefix sums (one tiny kernel; routes sorted by
    expert with argsort).
  * gate+up GEMM, SwiGLU fused in the epilogue: one threadgroup per (32-row tile of one expert, 64
    columns of I). X rows are gathered straight from the token rows (no gathered copy) into
    threadgroup memory; the weights are dequantized in registers, already in the simdgroup-matrix
    fragment layout (two fp4 nibbles per thread per 8x8 step, e2m1 x e4m3 exact in half), with the
    next k-block's weights and X prefetched during the MMAs.
  * down GEMM: same kernel, one projection, rows scattered back to route order.
  * combine: weighted sum of the 8 route rows of each token in f32, as stock.
Partial row tiles (the last tile of each expert) run a code path compiled for their exact number of
8-row fragments: per-fragment branches inside the unrolled MMA loop cost ~15%.
Chunks of at most SMALL_T tokens (a few routes per expert) use 16-row tiles and NF = 2 (SMALL_CFG):
less padding and twice the threadgroups. Same arithmetic per output, so results are bit-identical.

MXFP8 (e4m3 weights, power-of-two scale per 32): the same kernel with a byte dequant, w x 2^CE in
half with a per-layer CE (_mxfp8_ce), and NF = 2.

NVFP4: 21.2 ms instead of 26.2 per visit at 1024 tokens (routing included), ~220 ms per 1k chunk;
MXFP8: ~22.2 instead of ~29.7, ~30 ms per chunk. The
result differs from stock by fp16 rounding of the projection outputs (stock rounds gate/up/down
results to fp16 with a different k summation order): ~1e-3 relative on the activations, 7e-4 on the
MoE output. Each output row depends only on its own input row and expert, with a fixed k order (no
atomics), so prefill results do not depend on chunking or batch composition.
M1-specific choices (tile sizes, what was tried): HARDWARE.md, "Prefill MoE kernel".
"""
import os

import mlx.core as mx

from mlx_vlm.models.inkling2 import language as L2

BM, WN = 32, 4         # rows per tile, simdgroups per threadgroup (n-fragments per simdgroup: FMT NF)
BK = 64                # k block (K must be a multiple)
MIN_L = 9              # shorter inputs (decode, verify) keep stock's masked / grouped paths
SMALL_CFG = (16, 2)    # (BM, NF) for chunks of at most SMALL_T tokens
SMALL_T = int(os.environ.get("INK_PF_MOE_SMALL", 112))

HEADER = r"""
#include <metal_simdgroup_matrix>
// two e2m1 nibbles (bits 0-3 and 16-19) as half values x 2^-14
inline half2 fp4x2(uint t) {
    return as_type<half2>(((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12));
}
// e4m3 byte as float x 2^-8
inline float e4m3s(uint b) {
    return float(as_type<half>(ushort(((b & 0x80u) << 8) | ((b & 0x7fu) << 7))));
}
// byte j of a at bits 8-15, byte j of b at bits 24-31 (the other bits are don't-cares for fp8x2)
inline uint pair8(uint a, uint b, int j) {
    const uint al = j == 0 ? a << 8 : a >> (8 * j - 8), bh = b << (24 - 8 * j);
    return (al & 0x0000FFFFu) | (bh & 0xFFFF0000u);
}
// the e4m3 bytes at bits 8-15 and 24-31 as half values x 2^-8
inline half2 fp8x2(uint t) {
    return as_type<half2>((t & 0x80008000u) | ((t >> 1) & 0x3F803F80u));
}
// tanh(y) from e = exp(-2 y) for |y| >= 0.05, else a short odd series (the e form loses relative
// precision near 0)
inline float tanh_e(float y, float e) {
    const float y2 = y * y;
    return fabs(y) < 0.05f ? y * (1.0f - y2 * (1.0f / 3.0f - y2 * (2.0f / 15.0f))) : (1.0f - e) / (1.0f + e);
}
// tanh(g / GC) * GC * sigmoid(g) * tanh(u / UC) * UC (stock _softcapped_swiglu). With GC = 4 one exp
// serves the gate's tanh and sigmoid: exp(-g / 2) squared is exp(-g). Matches stock's fp16 output
// on 99.99% of inputs, otherwise 1 ulp.
template <int GC, int UC>
inline float softcapped_swiglu(float g, float u) {
    const float gc = clamp(g, -15.0f * GC, 15.0f * GC), uc = clamp(u, -10.0f * UC, 10.0f * UC);
    const float ea = metal::fast::exp(-(2.0f / GC) * gc), eb = metal::fast::exp(-(2.0f / UC) * uc);
    const float sg = GC == 4 ? 1.0f / (1.0f + ea * ea) : 1.0f / (1.0f + metal::fast::exp(-gc));
    return tanh_e(g * (1.0f / GC), ea) * GC * sg * tanh_e(u * (1.0f / UC), eb) * UC;
}
"""

# meta[0..E]: first sorted route of expert e (meta[E] = R); meta[E+1+e]: first tile of expert e,
# meta[2E+1]: tile count.
META = r"""
    const int e = thread_position_in_threadgroup.x;
    const int R = sidx_shape[0];
    threadgroup int sh[E + 1];
    int lo = 0, hi = R;
    while (lo < hi) { int mid = (lo + hi) / 2; if (int(sidx[mid]) < e) lo = mid + 1; else hi = mid; }
    const int start = lo;
    hi = R;
    while (lo < hi) { int mid = (lo + hi) / 2; if (int(sidx[mid]) < e + 1) lo = mid + 1; else hi = mid; }
    sh[e] = (lo - start + BM - 1) / BM;
    meta[e] = start;
    if (e == 0) meta[E] = R;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == 0) {
        int acc = 0;
        for (int i = 0; i < E; ++i) { meta[E + 1 + i] = acc; acc += sh[i]; }
        meta[2 * E + 1] = acc;
    }
"""

# y[route rows, N] = x[rows, K] @ W[e]^T, NM = 2 (gate w0, up w1; SwiGLU epilogue) or 1 (w0).
# Simdgroup sg covers BM rows x NF 8-column fragments (NF / NM per projection). Each MMA step is an X
# fragment (8 rows x 8 k) times a W fragment (8 k x 8 n); thread (fm, fn) holds the W fragment's k-row
# fm for columns n, n + 1 (n = nb + 8 f + fn). Logical k-row j of step s in k block kb is physical k
# kb + 8 j + s, so a thread's 8 nibbles per row and block are one uint32 (word kb / 8 + fm) under one
# e4m3 scale; X is staged in threadgroup memory with the same permutation:
# Xs[m][8 s + j] = x[m][kb + 8 j + s].
GEMM = r"""
    constexpr int LDX = BK + 8, NT = 32 * WN, FPS = NF / NM, BN = WN * 8 * FPS, MF = BM / 8;
    constexpr int XPT = BM * 8 / NT;
    threadgroup half Xs[2][BM * LDX];
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const int ty = threadgroup_position_in_grid.y;
    const device int* offs = meta;
    const device int* tp = meta + E + 1;
    if (ty >= tp[E]) return;
    int lo = 0, hi = E;
    while (hi - lo > 1) { int mid = (lo + hi) / 2; if (tp[mid] <= ty) lo = mid; else hi = mid; }
    const int e = lo;
    const int r0 = offs[e] + (ty - tp[e]) * BM;
    const int nr = min(BM, offs[e + 1] - r0);
    const int nmf = (nr + 7) / 8;
    const int nb = threadgroup_position_in_grid.x * BN + sg * 8 * FPS;

    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;

    const device WTYPE* wp[NF];  // a row's 8 values of one k block: one uint (NVFP4) or uint2 (MXFP8)
    const device uchar* sp[NF];
    float gsc[NF];  // NVFP4: global scale x 2^7 (the in-register dequant leaves out 2^-7); MXFP8: 2^-CE
    _Pragma("clang loop unroll(full)")
    for (int f = 0; f < NF; ++f) {
        const int mi = f / FPS;
        const int n = nb + (f % FPS) * 8 + fn;
        wp[f] = (const device WTYPE*)(mi ? w1 : w0) + ((size_t)e * N + n) * (K / 8) + fm;
        sp[f] = (mi ? s1 : s0) + ((size_t)e * N + n) * (K / GS) + fm / (GS / 8);
        const float g = mi ? float(g1[GE1 ? e : 0]) : float(g0[GE0 ? e : 0]);
        gsc[f] = FP8 ? exp2(-float(CE)) : (mi ? GI1 : GI0) ? 128.0f / g : 128.0f * g;
    }
    const device half* xr[XPT];
    bool xok[XPT];
    _Pragma("clang loop unroll(full)")
    for (int u = 0; u < XPT; ++u) {
        const int q = tid + NT * u, m = q / 8;
        xok[u] = m < nr;
        const int r = r0 + (xok[u] ? m : 0);
        const int src = GATHER ? int(order[r]) / TOPK : r;
        xr[u] = x + (size_t)src * K + 8 * (q % 8);
    }

    simdgroup_matrix<float, 8, 8> C[NF][MF];
    _Pragma("clang loop unroll(full)")
    for (int f = 0; f < NF; ++f)
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < MF; ++i) C[f][i] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);

    WTYPE wa[NF], wb[NF];
    uchar ba[NF], bb[NF];
    uint4 xv[XPT];
    _Pragma("clang loop unroll(full)")
    for (int f = 0; f < NF; ++f) { wa[f] = wp[f][0]; wb[f] = wp[f][K / 8]; ba[f] = sp[f][0]; bb[f] = sp[f][K / GS]; }
    _Pragma("clang loop unroll(full)")
    for (int u = 0; u < XPT; ++u) xv[u] = xok[u] ? *(const device uint4*)xr[u] : uint4(0);

    for (int kb = 0; kb < K; kb += BK) {
        threadgroup half* X = Xs[(kb / BK) & 1];
        _Pragma("clang loop unroll(full)")
        for (int u = 0; u < XPT; ++u) {
            const int q = tid + NT * u;
            threadgroup half* d = X + (q / 8) * LDX + (q % 8);
            const half4 v0 = as_type<half4>(xv[u].xy), v1 = as_type<half4>(xv[u].zw);
            d[0] = v0.x; d[8] = v0.y; d[16] = v0.z; d[24] = v0.w;
            d[32] = v1.x; d[40] = v1.y; d[48] = v1.z; d[56] = v1.w;
        }
        PREP
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kb + BK < K) {
            const int k8 = (kb + BK) / 8, kg = (kb + BK) / GS;
            _Pragma("clang loop unroll(full)")
            for (int f = 0; f < NF; ++f) {
                wa[f] = wp[f][k8]; wb[f] = wp[f][K / 8 + k8]; ba[f] = sp[f][kg]; bb[f] = sp[f][K / GS + kg];
            }
            _Pragma("clang loop unroll(full)")
            for (int u = 0; u < XPT; ++u) xv[u] = xok[u] ? *(const device uint4*)(xr[u] + kb + BK) : uint4(0);
        }
        STEPS
    }

    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < MF; ++i) {
        const int m = 8 * i + fm;
        if (m < nr) {
            const int r = r0 + m;
            const int dst = SCATTER ? int(order[r]) : r;
            device half* yr = y + (size_t)dst * N + nb + fn;
            if (NM == 2) {
                _Pragma("clang loop unroll(full)")
                for (int f = 0; f < FPS; ++f) {
                    half2 o;
                    _Pragma("clang loop unroll(full)")
                    for (int c = 0; c < 2; ++c) {
                        // gate / up rounded to fp16 first, as stock
                        const float g = float(half(C[f][i].thread_elements()[c] * gsc[f]));
                        const float u = float(half(C[f + FPS][i].thread_elements()[c] * gsc[f + FPS]));
                        o[c] = half(softcapped_swiglu<GCAP, UCAP>(g, u));
                    }
                    *(device half2*)(yr + 8 * f) = o;
                }
            } else {
                _Pragma("clang loop unroll(full)")
                for (int f = 0; f < NF; ++f)
                    *(device half2*)(yr + 8 * f) = half2(half(C[f][i].thread_elements()[0] * gsc[f]),
                                                         half(C[f][i].thread_elements()[1] * gsc[f]));
            }
        }
    }
"""

# one k block of 8 MMA steps over MFC row fragments (whole-tile code; no branches inside)
STEP = r"""
            _Pragma("clang loop unroll(full)")
            for (int s = 0; s < 8; ++s) {
                simdgroup_matrix<half, 8, 8> Wf[NF];
                _Pragma("clang loop unroll(full)")
                for (int f = 0; f < NF; ++f) {
                    const half2 h = DEQ * sc[f];
                    Wf[f].thread_elements()[0] = h.x;
                    Wf[f].thread_elements()[1] = h.y;
                }
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < MFC; ++i) {
                    simdgroup_matrix<half, 8, 8> Xf;
                    simdgroup_load(Xf, X + 8 * i * LDX + 8 * s, LDX);
                    _Pragma("clang loop unroll(full)")
                    for (int f = 0; f < NF; ++f) simdgroup_multiply_accumulate(C[f][i], Xf, Wf[f], C[f][i]);
                }
            }
"""

COMBINE = r"""
    const uint i = thread_position_in_grid.x;
    const int H4 = H / 4;
    if (i >= T * H4) return;
    const int t = i / H4, c = (i % H4) * 4;
    float4 acc = 0.f;
    for (int k = 0; k < TOPK; ++k)
        acc += float4(*(const device half4*)(yu + ((size_t)t * TOPK + k) * H + c)) * float(wts[t * TOPK + k]);
    *(device half4*)(out + (size_t)t * H + c) = half4(acc);
"""

# Per-format pieces: weight word per row and k block, scale group, and the dequant of step s
# (fragment f: half2 of rows n, n + 1) from copies made before the next block's prefetch.
FMT = {
    "nvfp4": dict(NF=4, WTYPE="uint", GS="16", DEQ="fp4x2((s < 4 ? plo[f] : phi[f]) >> (4 * (s % 4)))", PREP=r"""
        // rows n (wa) and n + 1 (wb): nibble pairs (row n, row n + 1) for steps 0-3 and 4-7
        uint plo[NF], phi[NF];
        half2 sc[NF];
        _Pragma("clang loop unroll(full)")
        for (int f = 0; f < NF; ++f) {
            plo[f] = (wa[f] & 0xFFFFu) | (wb[f] << 16);
            phi[f] = (wa[f] >> 16) | (wb[f] & 0xFFFF0000u);
            sc[f] = half2(half(e4m3s(ba[f]) * 32768.0f), half(e4m3s(bb[f]) * 32768.0f));
        }"""),
    # e8m0 scale 2^(b - 127) times 2^(8 + CE), built as a half from its exponent field; values come
    # out as w x 2^CE, CE chosen per layer so that every product is a normal half (_mxfp8_ce)
    "mxfp8": dict(NF=2, WTYPE="uint2", GS="32",
                  DEQ="fp8x2(pair8(s < 4 ? ca[f].x : ca[f].y, s < 4 ? cb[f].x : cb[f].y, s % 4))", PREP=r"""
        uint2 ca[NF], cb[NF];
        half2 sc[NF];
        _Pragma("clang loop unroll(full)")
        for (int f = 0; f < NF; ++f) {
            ca[f] = wa[f];
            cb[f] = wb[f];
            sc[f] = half2(as_type<half>(ushort((uint(ba[f]) + CE - 104) << 10)),
                          as_type<half>(ushort((uint(bb[f]) + CE - 104) << 10)));
        }"""),
}

_K = {}


def _kern(name, inputs, outputs, src):
    if name not in _K:
        _K[name] = mx.fast.metal_kernel(name=name, input_names=inputs, output_names=outputs, source=src,
                                        header=HEADER, ensure_row_contiguous=True)
    return _K[name]


def _gemm_src(fmt, bm=BM):
    d = FMT[fmt]
    src = GEMM.replace("PREP", d["PREP"]).replace("STEPS", "\n".join(
        ("if" if c == bm // 8 else "else if") + f" (nmf == {c}) {{" + STEP.replace("MFC", str(c)) + "}"
        for c in range(bm // 8, 0, -1)))
    for k in ("WTYPE", "GS", "DEQ"):  # (NF and BM are template arguments)
        src = src.replace(k, d[k])
    return src


def meta(sidx, E, bm=BM):
    k = _kern("pfmoe_meta", ["sidx"], ["meta"], META)
    return k(inputs=[sidx], template=[("E", E), ("BM", bm)], grid=(E, 1, 1), threadgroup=(E, 1, 1),
             output_shapes=[(2 * E + 2,)], output_dtypes=[mx.int32])[0]


def _proj(p):
    """(weight, scales, global scale, scale is a divisor, scale is per expert) of a ScaledQuantizedSwitchLinear;
    an MXFP8 QuantizedSwitchLinear has no global scale (the scales stand in, unread)."""
    if p.mode == "mxfp8":
        return p.weight, p.scales, p.scales, False, False
    g = p.global_scale
    return p.weight, p.scales, g, p._scale_name == "weight_global_scale", g.size != 1


def gemm(x, order, mt, p0, p1, R, gather, scatter, topk, caps=(4, 25), fmt="nvfp4", ce=0, bm=BM, nf=None):
    """[R, N] fp16 rows of x @ W^T for the sorted routes; p1 given: gate p0, up p1, SwiGLU applied.
    fmt "mxfp8": ce is the layer's dequant exponent (_mxfp8_ce). mt: meta(..., bm); nf: FMT's NF if None."""
    nm = 1 if p1 is None else 2
    p1 = p0 if p1 is None else p1
    E, N, K = p0[0].shape[0], p0[0].shape[1], p0[0].shape[2] * 32 // (4 if fmt == "nvfp4" else 8)
    name = "pfmoe_gemm_" + fmt + ("" if bm == BM else f"_b{bm}")
    if name not in _K:
        _kern(name, ["x", "order", "meta", "w0", "s0", "g0", "w1", "s1", "g1"], ["y"], _gemm_src(fmt, bm))
    k = _K[name]
    nf = nf or FMT[fmt]["NF"]
    bn = WN * 8 * nf // nm
    tiles = (R + bm - 1) // bm + E  # upper bound; threadgroups past the last tile return
    return k(inputs=[x, order, mt, *p0[:3], *p1[:3]],
             template=[("NM", nm), ("NF", nf), ("WN", WN), ("BM", bm), ("BK", BK), ("E", E), ("N", N), ("K", K),
                       ("TOPK", topk), ("GATHER", gather), ("SCATTER", scatter), ("GCAP", caps[0]),
                       ("UCAP", caps[1]), ("GI0", p0[3]), ("GE0", p0[4]), ("GI1", p1[3]), ("GE1", p1[4]),
                       ("FP8", fmt == "mxfp8"), ("CE", ce)],
             grid=(N // bn * 32 * WN, tiles, 1), threadgroup=(32 * WN, 1, 1),
             output_shapes=[(R, N)], output_dtypes=[mx.float16])[0]


def combine(yu, wts, T, H, topk):
    k = _kern("pfmoe_combine", ["yu", "wts"], ["out"], COMBINE)
    return k(inputs=[yu, wts], template=[("T", T), ("H", H), ("TOPK", topk)],
             grid=(T * H // 4, 1, 1), threadgroup=(256, 1, 1),
             output_shapes=[(T, H)], output_dtypes=[mx.float16])[0]


def _nvfp4(p, E, N, K):
    return (type(p).__name__ == "ScaledQuantizedSwitchLinear" and getattr(p, "mode", None) == "nvfp4"
            and p.bits == 4 and p.group_size == 16 and p.weight.dtype == mx.uint32 and p.scales.dtype == mx.uint8
            and p.weight.shape == (E, N, K // 8) and p.scales.shape == (E, N, K // 16)
            and p.global_scale.size in (1, E) and "pre_quant_scale" not in p and "bias" not in p)


def _mxfp8(p, E, N, K):
    return (type(p).__name__ == "QuantizedSwitchLinear" and getattr(p, "mode", None) == "mxfp8"
            and p.bits == 8 and p.group_size == 32 and p.weight.dtype == mx.uint32 and p.scales.dtype == mx.uint8
            and p.weight.shape == (E, N, K // 4) and p.scales.shape == (E, N, K // 32)
            and p.get("biases") is None and "bias" not in p)


def _mxfp8_ce(sw):
    """Dequant exponent CE of an MXFP8 layer, or None if its scales span too wide a range.

    The kernel dequantizes to w x 2^CE in half: CE = 133 - (largest scale byte) puts the largest
    possible product at 448 x 2^6 (half max 65504), and each scale 2^(b - 127 + 8 + CE) must be a
    normal half, so the smallest scale byte must be within 28 of the largest. (The model's are
    113-118.) Computed once per layer (a reduction over the scales), kept on the SwitchGLU."""
    ce = getattr(sw, "_ink_mxfp8_ce", False)
    if ce is False:
        sc = [p.scales for p in (sw.gate_proj, sw.up_proj, sw.down_proj)]
        lo = min(mx.min(s).item() for s in sc)
        hi = max(mx.max(s).item() for s in sc)
        ce = 133 - hi if hi - lo <= 28 else None
        sw._ink_mxfp8_ce = ce
    return ce


def expert_format(sw):
    """"nvfp4" or "mxfp8" when this SwitchGLU's experts fit the kernel (all three projections in that
    format, the model's activation, shapes the tiles divide), else None (stock path)."""
    a = sw.activation
    g = sw.gate_proj.weight
    if g.ndim != 3 or getattr(sw.gate_proj, "mode", None) not in FMT:
        return None
    fmt = sw.gate_proj.mode
    ok, nf = _nvfp4 if fmt == "nvfp4" else _mxfp8, FMT[fmt]["NF"]
    E, I, H = g.shape[0], g.shape[1], g.shape[2] * 32 // sw.gate_proj.bits
    if not (type(a).__name__ == "SoftcappedSwiGLU" and a.gate_cap == int(a.gate_cap) and a.up_cap == int(a.up_cap)
            and ok(sw.gate_proj, E, I, H) and ok(sw.up_proj, E, I, H) and ok(sw.down_proj, E, H, I)
            and E <= 1024 and H % BK == 0 and I % BK == 0 and I % (WN * 8 * nf // 2) == 0
            and H % (WN * 8 * nf) == 0 and H % 4 == 0):
        return None
    if fmt == "mxfp8" and _mxfp8_ce(sw) is None:
        return None
    return fmt


def supported(sw):
    return expert_format(sw) is not None


def moe(sw, x, indices, weights):
    """SwitchGLU + _combine_routes for x [B, L, H] fp16, indices / weights [B, L, topk]."""
    B, L, H = x.shape
    topk = indices.shape[-1]
    T, R = B * L, B * L * topk
    flat = indices.reshape(-1)
    order = mx.argsort(flat).astype(mx.int32)
    sidx = flat[order]
    E = sw.gate_proj.weight.shape[0]
    fmt = expert_format(sw)
    ce = _mxfp8_ce(sw) if fmt == "mxfp8" else 0
    bm, nf = SMALL_CFG if T <= SMALL_T else (BM, None)
    mt = meta(sidx, E, bm)
    caps = (int(sw.activation.gate_cap), int(sw.activation.up_cap))
    act = gemm(x.reshape(T, H), order, mt, _proj(sw.gate_proj), _proj(sw.up_proj), R, True, False, topk, caps,
               fmt, ce, bm, nf)
    yu = gemm(act, order, mt, _proj(sw.down_proj), None, R, False, True, topk, fmt=fmt, ce=ce, bm=bm, nf=nf)
    return combine(yu, weights.reshape(-1), T, H, topk).reshape(B, L, H)


def _moe_call(self, x, speculative_verify=False):
    if (speculative_verify or self.training or self.sharding_group is not None or x.ndim != 3
            or x.shape[1] < MIN_L or x.dtype != mx.float16 or mx.default_device() != mx.gpu
            or expert_format(self.switch_mlp) is None):
        return _orig["moe"](self, x, speculative_verify)
    indices, weights = L2._route(x, self.gate_weight, self.e_score_correction_bias, self.top_k, self.route_scale)
    return moe(self.switch_mlp, x, indices, weights)


_orig = {}


def install():
    if not _orig:
        _orig["moe"] = L2.SparseMoE.__call__
    L2.SparseMoE.__call__ = _moe_call


def uninstall():
    if _orig:
        L2.SparseMoE.__call__ = _orig["moe"]
