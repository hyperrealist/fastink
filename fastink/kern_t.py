"""Metal kernels for the T-token verify pass (speculative decoding): the decode kernels of kern.py
over TT rows (tokens at positions pos .. pos+TT-1), sharing each weight load across the rows.

Conventions:
  - Row t of an activation is at offset t * width (TT rows stacked).
  - Conv states have 3 + TMAX rows. A verify pass reads the state at rows [nb, nb + 3) (nb = tokens
    accepted from the previous pass's history, 0 after a plain step or prefill), writes it back to rows
    [0, 3) and appends its TT inputs at rows [3, 3 + TT): after accepting n tokens the state is rows
    [n, n + 3). Each element is read and written by one thread (reads first), so this is in place.
  - ctl (int32): [pos, nb, teff]. Rows >= teff are masked: their expert pairs are skipped (the
    combine adds no MoE output for them), so they cost little; their other outputs are finite but
    meaningless. A device-resident loop sets teff per pass (spec.py: dynamic K).
"""
import mlx.core as mx
from . import kern as K
from .kern import D, kernel

TMAX = 8
ATT_ROW_GROUPS = 2   # sliding verify attention: threadgroups per (split, kv head) looping over rows (HARDWARE.md "Masked threadgroups")
MASKED_X = True      # qmv_mma2: masked rows load the last active row's x (HARDWARE.md "Masked threadgroups")

# dot16_aff4h with the unpacking hoisted out (shared by the TT rows); same products, same order.
HDR_T = r"""
// fp8 (e4m3, x 2^-8) weights unpacked to half2, exact: p[2i] = bytes (0, 2), p[2i + 1] = (1, 3) of word i.
inline void unpack_fp8(uint4 w, thread half2* p) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) { uint t = w[i]; p[2 * i] = fp8x2(t); p[2 * i + 1] = fp8x2(t >> 8); }
}
inline void unpack_aff4h(uint2 w, thread half2* p) {
    const half2 o = half2(1024.h, 1024.h);
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        uint t = k ? w.y : w.x;
        p[4 * k + 0] = as_type<half2>((t & 0x000F000Fu) | 0x64006400u) - o;
        p[4 * k + 1] = as_type<half2>((t & 0x00F000F0u) | 0x64006400u) - o;
        p[4 * k + 2] = as_type<half2>(((t >> 8) & 0x000F000Fu) | 0x64006400u) - o;
        p[4 * k + 3] = as_type<half2>(((t >> 8) & 0x00F000F0u) | 0x64006400u) - o;
    }
}
inline float dot16_pre(thread const half2* p, thread const float* x) {
    float a = 0.f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        thread const float* xx = x + 8 * k;
        thread const half2* q = p + 4 * k;
        a += float(q[0].x) * xx[0]; a += float(q[1].x) * xx[1]; a += float(q[2].x) * xx[2]; a += float(q[3].x) * xx[3];
        a += float(q[0].y) * xx[4]; a += float(q[1].y) * xx[5]; a += float(q[2].y) * xx[6]; a += float(q[3].y) * xx[7];
    }
    return a;
}
"""

_tcache = {}


def tkernel(name, inputs, outputs, source):
    if name not in _tcache:
        _tcache[name] = mx.fast.metal_kernel(name=name, input_names=inputs, output_names=outputs,
                                             source=source, header=K.HEADER + HDR_T)
    return _tcache[name]


# --------------------------------------------------------------------------------------
# Affine 4-bit matvec over TT rows (QMV_H_SRC per row: bit-identical). x: [TT, NX, DIN] bf16.
# EPI 0: bf16-rounded [TT, N]; EPI 2: softcapped logits; EPI 1: attn_sconv over the rows + residual,
# conv state in cst [3 + TMAX, N] (see module doc).
QMVT_SRC = r"""
    constexpr int NG = DIN / 64, NW = DIN / 8, RPS = 32 / LPR, STEP = LPR * 16, NB = (DIN + STEP - 1) / STEP;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    uint sub = lane / LPR, j = lane % LPR;
    int row0 = (threadgroup_position_in_grid.x * NSG + sg) * R * RPS;
    if (row0 >= N) return;
    int xi = (NX > 1) ? ((row0 >= B2) ? 2 : (row0 >= B1) ? 1 : 0) : 0;
    float acc[TT][R];
    #pragma unroll
    for (int t = 0; t < TT; ++t)
        #pragma unroll
        for (int r = 0; r < R; ++r) acc[t][r] = 0.f;
    for (int b = 0; b < NB; ++b) {
        int col = b * STEP + j * 16;
        if (DIN % STEP == 0 || col < DIN) {
            half2 wp[R][8];
            float s[R], bb[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                int row = min(row0 + RPS * r + (int)sub, N - 1);
                uint2 wv = ((const device uint2*)(w + (size_t)row * NW))[col / 16];
                s[r] = float(scales[(size_t)row * NG + col / 64]);
                bb[r] = float(biases[(size_t)row * NG + col / 64]);
                unpack_aff4h(wv, wp[r]);
            }
            #pragma unroll
            for (int t = 0; t < TT; ++t) {
                float xr[16];
                load16b(x + (size_t)(t * NX + xi) * DIN + col, xr);
                float xs = 0.f;
                #pragma unroll
                for (int q = 0; q < 16; ++q) xs += xr[q];
                #pragma unroll
                for (int q = 1; q < 16; q += 2) xr[q] *= 0.0625f;
                #pragma unroll
                for (int r = 0; r < R; ++r) acc[t][r] += s[r] * dot16_pre(wp[r], xr) + bb[r] * xs;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float v[TT];
        #pragma unroll
        for (int t = 0; t < TT; ++t) {
            v[t] = acc[t][r];
            #pragma unroll
            for (int o = LPR / 2; o > 0; o >>= 1) v[t] += simd_shuffle_xor(v[t], (ushort)o);
        }
        int row = row0 + RPS * r + (int)sub;
        if (j == 0 && row < N) {
            if (EPI == 0) {
                #pragma unroll
                for (int t = 0; t < TT; ++t) out[t * N + row] = bf16r(v[t]);
            } else if (EPI == 2) {
                #pragma unroll
                for (int t = 0; t < TT; ++t) out[t * N + row] = metal::precise::tanh(v[t] / 30.f) * 30.f;
            } else {
                device float* st = const_cast<device float*>(cst);
                int nb = ctl[1];
                float t0 = st[nb * N + row], t1 = st[(nb + 1) * N + row], t2 = st[(nb + 2) * N + row];
                st[row] = t0; st[N + row] = t1; st[2 * N + row] = t2;
                #pragma unroll
                for (int t = 0; t < TT; ++t) {
                    float a = bf16r(v[t]);
                    float val = 0.f;
                    val = val + t0 * float(cw[row * 4 + 0]);
                    val = val + t1 * float(cw[row * 4 + 1]);
                    val = val + t2 * float(cw[row * 4 + 2]);
                    val = val + a * float(cw[row * 4 + 3]);
                    float res = bf16r((val + a) / 2.236068f);
                    if (HAS_RES) res += resid[t * N + row];
                    out[t * N + row] = res;
                    st[(3 + t) * N + row] = a;
                    t0 = t1; t1 = t2; t2 = a;
                }
            }
        }
    }
"""


def qmv_t(x, w, scales, biases, tt, nx=1, b1=0, b2=0, epi=0, cst=None, cw=None, resid=None, ctl=None,
          lpr=None, nsg=None, R=None):
    """x: [tt * nx, DIN] bf16 -> [tt, N] f32 (see QMVT_SRC)."""
    N, NW = w.shape
    din = NW * 8
    if lpr is None:
        if din % 512:  # 2304-wide rows (qkv, lm_head)
            lpr, nsg, R = 16, 2, (4 if N > 65536 else 2)
        else:  # o_proj (3072)
            lpr, nsg, R = 32, 4, 1
    has_res = resid is not None
    dummy = K._dummy()
    k = tkernel("ink_qmv_t", ["x", "w", "scales", "biases", "cst", "cw", "resid", "ctl"], ["out"], QMVT_SRC)
    rows = nsg * R * (32 // lpr)
    tgs = (N + rows - 1) // rows
    return k(inputs=[x, w, scales, biases, cst if cst is not None else dummy,
                     cw if cw is not None else mx.zeros((4,), mx.bfloat16), resid if has_res else dummy,
                     ctl if ctl is not None else mx.zeros((2,), mx.int32)],
             template=[("DIN", din), ("N", N), ("NX", nx), ("B1", b1), ("B2", b2), ("EPI", epi),
                       ("HAS_RES", has_res), ("NSG", nsg), ("R", R), ("LPR", lpr), ("TT", tt)],
             grid=(tgs * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
             output_shapes=[(tt, N)], output_dtypes=[mx.float32])[0]


# --------------------------------------------------------------------------------------
# Affine 4-bit matvec over up to 8 rows with simdgroup 8x8 MMA: C[8 rows x 8 tokens] = W . X^T,
# rows = output features. Fragment layout (as MLX steel): lane owns C[fm][fn], C[fm][fn + 1].
# K order inside a 64-group is permuted (step i takes k = 8 * kappa + i), so a lane's weights are
# the 8 nibbles of 2 whole words (row fm, words fn, fn + 1) and its x values 8 contiguous floats.
# x: float32 [TT, NX, DIN] (bf16-rounded values). Not bit-identical to the scalar kernels
# (dequantized weights, other summation order). KS simdgroups split K for the same row tiles.
QMV_MMA_SRC = r"""
    constexpr int NG = DIN / 64, NW = DIN / 8, NT = (N + 7) / 8;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    const int rg = sg / KS, ks = sg % KS;
    const int tile0 = (threadgroup_position_in_grid.x * (NSG / KS) + rg) * RT;
    int ta = min((int)fn, TT - 1), tb = min((int)fn + 1, TT - 1);
    int xis[RT];
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        int r0 = (tile0 + rt) * 8;
        xis[rt] = (NX > 1) ? ((r0 >= B2) ? 2 : (r0 >= B1) ? 1 : 0) : 0;
    }
    simdgroup_float8x8 acc[RT];
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) acc[rt] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    const device uint2* wrow[RT];
    const device bfloat16_t* srow[RT];
    const device bfloat16_t* brow[RT];
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        int row = min((tile0 + rt) * 8 + fm, N - 1);
        wrow[rt] = (const device uint2*)(w + (size_t)row * NW) + fn / 2;
        srow[rt] = scales + (size_t)row * NG;
        brow[rt] = biases + (size_t)row * NG;
    }
    if (tile0 < NT) {
        for (int g = ks; g < NG; g += KS) {
            uint2 wv[RT];
            float s[RT], bb[RT];
            #pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
                wv[rt] = wrow[rt][g * 4];
                s[rt] = float(srow[rt][g]);
                bb[rt] = float(brow[rt][g]);
            }
            float xa8[8], xb8[8];
            int cur = -1;
            #pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
                if (xis[rt] != cur) {  // uniform across the simdgroup
                    cur = xis[rt];
                    const device float4* pa = (const device float4*)(x + (size_t)(ta * NX + cur) * DIN + 8 * fm + g * 64);
                    const device float4* pb = (const device float4*)(x + (size_t)(tb * NX + cur) * DIN + 8 * fm + g * 64);
                    float4 a0 = pa[0], a1 = pa[1], b0 = pb[0], b1 = pb[1];
                    xa8[0] = a0.x; xa8[1] = a0.y; xa8[2] = a0.z; xa8[3] = a0.w; xa8[4] = a1.x; xa8[5] = a1.y; xa8[6] = a1.z; xa8[7] = a1.w;
                    xb8[0] = b0.x; xb8[1] = b0.y; xb8[2] = b0.z; xb8[3] = b0.w; xb8[4] = b1.x; xb8[5] = b1.y; xb8[6] = b1.z; xb8[7] = b1.w;
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    simdgroup_float8x8 B, A;
                    B.thread_elements()[0] = xa8[i];
                    B.thread_elements()[1] = xb8[i];
                    A.thread_elements()[0] = float((wv[rt].x >> (4 * i)) & 15u) * s[rt] + bb[rt];
                    A.thread_elements()[1] = float((wv[rt].y >> (4 * i)) & 15u) * s[rt] + bb[rt];
                    simdgroup_multiply_accumulate(acc[rt], A, B, acc[rt]);
                }
            }
        }
    }
    threadgroup float red[NSG][RT][64];
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) simdgroup_store(acc[rt], &red[sg][rt][0], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks != 0 || (int)lane >= 8 * RT) return;
    int rt = lane / 8, ri = lane % 8;
    int row = (tile0 + rt) * 8 + ri;
    if (tile0 + rt >= NT || row >= N) return;
    float v[TT];
    #pragma unroll
    for (int t = 0; t < TT; ++t) {
        float a = 0.f;
        for (int q = 0; q < KS; ++q) a += red[rg * KS + q][rt][ri * 8 + t];
        v[t] = a;
    }
    if (EPI == 0) {
        #pragma unroll
        for (int t = 0; t < TT; ++t) out[t * N + row] = bf16r(v[t]);
    } else if (EPI == 2) {
        #pragma unroll
        for (int t = 0; t < TT; ++t) out[t * N + row] = metal::precise::tanh(v[t] / 30.f) * 30.f;
    } else {
        device float* st = const_cast<device float*>(cst);
        int nb = ctl[1];
        float t0 = st[nb * N + row], t1 = st[(nb + 1) * N + row], t2 = st[(nb + 2) * N + row];
        st[row] = t0; st[N + row] = t1; st[2 * N + row] = t2;
        #pragma unroll
        for (int t = 0; t < TT; ++t) {
            float a = bf16r(v[t]);
            float val = 0.f;
            val = val + t0 * float(cw[row * 4 + 0]);
            val = val + t1 * float(cw[row * 4 + 1]);
            val = val + t2 * float(cw[row * 4 + 2]);
            val = val + a * float(cw[row * 4 + 3]);
            float res = bf16r((val + a) / 2.236068f);
            if (HAS_RES) res += resid[t * N + row];
            out[t * N + row] = res;
            st[(3 + t) * N + row] = a;
            t0 = t1; t1 = t2; t2 = a;
        }
    }
"""


def qmv_mma(x, w, scales, biases, tt, nx=1, b1=0, b2=0, epi=0, cst=None, cw=None, resid=None, ctl=None,
            nsg=4, RT=2, KS=1):
    """x: float32 [tt * nx, DIN] -> [tt, N] f32 (see QMV_MMA_SRC)."""
    N, NW = w.shape
    din = NW * 8
    assert tt <= 8 and din % 64 == 0 and nsg % KS == 0
    assert b1 % 8 == 0 and b2 % 8 == 0
    has_res = resid is not None
    dummy = K._dummy()
    k = tkernel("ink_qmv_mma", ["x", "w", "scales", "biases", "cst", "cw", "resid", "ctl"], ["out"], QMV_MMA_SRC)
    tiles_per_tg = nsg // KS * RT
    tgs = ((N + 7) // 8 + tiles_per_tg - 1) // tiles_per_tg
    return k(inputs=[x, w, scales, biases, cst if cst is not None else dummy,
                     cw if cw is not None else mx.zeros((4,), mx.bfloat16), resid if has_res else dummy,
                     ctl if ctl is not None else mx.zeros((2,), mx.int32)],
             template=[("DIN", din), ("N", N), ("NX", nx), ("B1", b1), ("B2", b2), ("EPI", epi),
                       ("HAS_RES", has_res), ("NSG", nsg), ("RT", RT), ("KS", KS), ("TT", tt)],
             grid=(tgs * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
             output_shapes=[(tt, N)], output_dtypes=[mx.float32])[0]


# v2: A fragments are raw 4-bit codes as half (1024-magic unpack, exact), B is float x; per 64-group
# g the lane scales its own C row: acc += s * (A . B)_g + b * sum_k x_g. K order inside a group: column
# j = 2c + o at step i <-> k = 16c + 8(i >> 2) + (i & 3) + 4o (c = lane's word pair, nibbles n, n + 4).
QMV_MMA2_SRC = r"""
    constexpr int NG = DIN / 64, NW = DIN / 8, NT = (N + 7) / 8;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    const int rg = sg / KS, ks = sg % KS;
    const int tile0 = (threadgroup_position_in_grid.x * (NSG / KS) + rg) * RT;
    // masked rows (TE: ctl[2] = teff) load the last active row's x: one row's loads, not TT rows',
    // which at T = 8 are most of this kernel's memory traffic (every threadgroup reads all of x)
    const int te_ = TE ? max(1, min(ctl[2], TT)) : TT;
    int ta = min((int)fn, te_ - 1), tb = min((int)fn + 1, te_ - 1);
    const int xoff = 16 * (fm >> 1) + 4 * (fm & 1);
    int xis[RT];
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        int r0 = (tile0 + rt) * 8;
        xis[rt] = (NX > 1) ? ((r0 >= B2) ? 2 : (r0 >= B1) ? 1 : 0) : 0;
    }
    simdgroup_float8x8 acc[RT];
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) acc[rt] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    const device uint2* wrow[RT];
    const device bfloat16_t* srow[RT];
    const device bfloat16_t* brow[RT];
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        int row = min((tile0 + rt) * 8 + fm, N - 1);
        wrow[rt] = (const device uint2*)(w + (size_t)row * NW) + fn / 2;
        srow[rt] = scales + (size_t)row * NG;
        brow[rt] = biases + (size_t)row * NG;
    }
    const half2 mg = half2(1024.h, 1024.h);
    if (tile0 < NT) {
        for (int g0 = ks * GU; g0 < NG; g0 += KS * GU) {
            uint2 wvu[GU][RT];
            float su[GU][RT], bbu[GU][RT];
            #pragma unroll
            for (int u = 0; u < GU; ++u) {
                int gg = min(g0 + u, NG - 1);
                #pragma unroll
                for (int rt = 0; rt < RT; ++rt) {
                    wvu[u][rt] = wrow[rt][gg * 4];
                    su[u][rt] = float(srow[rt][gg]);
                    bbu[u][rt] = float(brow[rt][gg]);
                }
            }
          #pragma unroll
          for (int u = 0; u < GU; ++u) {
            const int g = g0 + u;
            if (NG % (KS * GU) != 0 && g >= NG) break;
            thread uint2* wv = wvu[u];
            thread float* s = su[u];
            thread float* bb = bbu[u];
            float4 xa0, xa1, xb0, xb1;
            float sa = 0.f, sb = 0.f;
            int cur = -1;
            #pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
                if (xis[rt] != cur) {  // uniform across the simdgroup
                    cur = xis[rt];
                    const device float* pa = x + (size_t)(ta * NX + cur) * DIN + g * 64 + xoff;
                    const device float* pb = x + (size_t)(tb * NX + cur) * DIN + g * 64 + xoff;
                    xa0 = *(const device float4*)pa; xa1 = *(const device float4*)(pa + 8);
                    xb0 = *(const device float4*)pb; xb1 = *(const device float4*)(pb + 8);
                    sa = (xa0.x + xa0.y) + (xa0.z + xa0.w) + ((xa1.x + xa1.y) + (xa1.z + xa1.w));
                    sb = (xb0.x + xb0.y) + (xb0.z + xb0.w) + ((xb1.x + xb1.y) + (xb1.z + xb1.w));
                    sa += simd_shuffle_xor(sa, 2); sb += simd_shuffle_xor(sb, 2);
                    sa += simd_shuffle_xor(sa, 4); sb += simd_shuffle_xor(sb, 4);
                    sa += simd_shuffle_xor(sa, 16); sb += simd_shuffle_xor(sb, 16);
                }
                simdgroup_float8x8 cg = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    simdgroup_float8x8 B;
                    simdgroup_half8x8 A;
                    float4 va = (i < 4) ? xa0 : xa1, vb = (i < 4) ? xb0 : xb1;
                    B.thread_elements()[0] = va[i & 3];
                    B.thread_elements()[1] = vb[i & 3];
                    uint t = (i < 4) ? wv[rt].x : wv[rt].y;
                    half2 q = as_type<half2>(((t >> (4 * (i & 3))) & 0x000F000Fu) | 0x64006400u) - mg;
                    A.thread_elements()[0] = q.x;
                    A.thread_elements()[1] = q.y;
                    simdgroup_multiply_accumulate(cg, A, B, cg);
                }
                acc[rt].thread_elements()[0] += s[rt] * cg.thread_elements()[0] + bb[rt] * sa;
                acc[rt].thread_elements()[1] += s[rt] * cg.thread_elements()[1] + bb[rt] * sb;
            }
          }
        }
    }
"""
# epilogue shared with v1 (reduction over KS + EPI 0/1/2)
QMV_MMA2_SRC += QMV_MMA_SRC[QMV_MMA_SRC.index("    threadgroup float red[NSG][RT][64];"):]


def qmv_mma2(x, w, scales, biases, tt, nx=1, b1=0, b2=0, epi=0, cst=None, cw=None, resid=None, ctl=None,
             nsg=4, RT=2, KS=1, GU=1):
    N, NW = w.shape
    din = NW * 8
    assert tt <= 8 and din % 64 == 0 and nsg % KS == 0 and b1 % 8 == 0 and b2 % 8 == 0
    has_res = resid is not None
    te = MASKED_X and ctl is not None and ctl.shape[0] >= 3   # [pos, nb, teff]: masked rows' x loads collapse
    dummy = K._dummy()
    k = tkernel("ink_qmv_mma2", ["x", "w", "scales", "biases", "cst", "cw", "resid", "ctl"], ["out"], QMV_MMA2_SRC)
    tiles_per_tg = nsg // KS * RT
    tgs = ((N + 7) // 8 + tiles_per_tg - 1) // tiles_per_tg
    return k(inputs=[x, w, scales, biases, cst if cst is not None else dummy,
                     cw if cw is not None else mx.zeros((4,), mx.bfloat16), resid if has_res else dummy,
                     ctl if ctl is not None else mx.zeros((2,), mx.int32)],
             template=[("DIN", din), ("N", N), ("NX", nx), ("B1", b1), ("B2", b2), ("EPI", epi),
                       ("HAS_RES", has_res), ("NSG", nsg), ("RT", RT), ("KS", KS), ("TT", tt), ("GU", GU),
                       ("TE", te)],
             grid=(tgs * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
             output_shapes=[(tt, N)], output_dtypes=[mx.float32])[0]


# --------------------------------------------------------------------------------------
# Per-pair experts. The T tokens' 8T (token, expert) pairs run as 8T slots ordered by expert id, so
# pairs that share an expert are adjacent along grid.x (the fastest-varying axis) and read its
# weights from cache, not DRAM. One pair per slot: there is no per-token accumulator array, so
# registers don't grow with T. (M1 Max, HARDWARE.md: at T > 1 the multi-token union kernels were
# ALU-bound on unpack + per-token dots; this layout plus a LUT unpack and fp16 dots was 1.1-1.25x
# the one-row union lower bound.)
#   order: slot -> pair p = t * 8 + k (int32 [8T]).
#   x16:   normed x, fp16 [T, D]; h16: fp16 [8T, I]; y: f32 [8T, D] per-pair down output (x router
#          weight); then a combine kernel sums the 8 pairs per token in k order and applies the
#          conv history + residual epilogue.
# Expert slots of a verify pass: order = the tt * 8 (token, expert) pairs sorted by expert, then pair
# index; uinfo = [nslots, (expert, first index into order, pair count) x nslots], each slot <= C pairs
# of one expert (an expert's pairs split into chunks of C, the last one shorter), slots in expert order.
SLOTS_SRC = r"""
    constexpr int NE = TT * 8;
    const int p = thread_position_in_grid.x;
    const int TA = min(ctl[2], TT), NA = TA * 8;      // active pairs: p < NA (rows below teff)
    threadgroup int ss[64];
    threadgroup int nch[64];
    const bool act = p < NA;                          // masked rows' pairs: no slot, sorted last (rank p)
    const int e = act ? sel[p] : (1 << 20);
    ss[p] = e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int rank = act ? 0 : p, start = 0, cnt = 0, first = 1;
    if (act) {
        for (int r = 0; r < TT; ++r) {                // runtime row bound, unrolled 8 pairs per row
            if (r >= TA) break;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int q = r * 8 + j;
                int f = ss[q];
                rank += (f < e || (f == e && q < p)) ? 1 : 0;
                start += f < e ? 1 : 0;
                cnt += f == e ? 1 : 0;
                first = (f == e && q < p) ? 0 : first;
            }
        }
    }
    nch[p] = (act && first) ? (cnt + C - 1) / C : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p < NE) {
        order[rank] = p;
        if (act && first) {
            int s0 = 0;
            for (int r = 0; r < TT; ++r) {
                if (r >= TA) break;
                #pragma unroll
                for (int j = 0; j < 8; ++j) s0 += (ss[r * 8 + j] < e) ? nch[r * 8 + j] : 0;
            }
            for (int k = 0; k * C < cnt; ++k) {
                uinfo[1 + 3 * (s0 + k)] = e; uinfo[2 + 3 * (s0 + k)] = start + k * C;
                uinfo[3 + 3 * (s0 + k)] = min(C, cnt - k * C);
            }
        }
    }
    if (p == 0) {
        int n = 0;
        for (int r = 0; r < TT; ++r) {
            if (r >= TA) break;
            #pragma unroll
            for (int j = 0; j < 8; ++j) n += nch[r * 8 + j];
        }
        uinfo[0] = n;
    }
"""

# nvfp4 weights unpack to fp16 e2m1 values x 2^LUT_M (KSC = 2^(8 - LUT_M) undoes it with e4m3s's 2^-8).
# 2^-2 keeps the fp16 products of the verify dots out of subnormals (the decode kernels' 2^-14 bit trick
# put most of them there: rel err 3.5e-3) while 8-term half sums stay far from 65504 (|x| < ~5000).
LUT_M = -2


def _e2m1_bits(m):
    import struct
    return [struct.unpack("<H", struct.pack("<e", v * 2.0 ** m))[0] for v in (0, .5, 1, 1.5, 2, 3, 4, 6)]


_LUT4 = r"""
    // byte -> half2 of its two e2m1 nibbles (low nibble = lower element), x 2^LUT_M
    threadgroup uint lut[256];
    {
        const ushort E[8] = {%s};
        for (uint i = simdgroup_index_in_threadgroup * 32 + thread_index_in_simdgroup; i < 256; i += NSG * 32) {
            uint lo = i & 15, hi = i >> 4;
            lut[i] = (E[lo & 7] | ((lo & 8) << 12)) | ((E[hi & 7] | ((hi & 8) << 12)) << 16);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
""" % ", ".join(f"0x{b:04x}" for b in _e2m1_bits(LUT_M))
KSC = f"{2.0 ** (8 - LUT_M):.1f}f"

_PAIR_GATE = "    if (order[threadgroup_position_in_grid.x] >= ctl[2] * 8) return;   // masked row\n"

GU_P_NVFP4 = _PAIR_GATE + _LUT4 + f"    const float KSC = {KSC};\n" + r"""
    constexpr int NG = D / 16, NI = NG / 16;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const int p = order[threadgroup_position_in_grid.x];
    const int e = sel[p];
    uint half_ = lane >> 4, j = lane & 15;
    int row0 = (threadgroup_position_in_grid.y * NSG + sg) * 2 * R;
    const device uint2* Wg = (const device uint2*)gw + ((size_t)e * I + row0 + half_) * NG + j;
    const device uint2* Wu = (const device uint2*)uw + ((size_t)e * I + row0 + half_) * NG + j;
    const device uchar* Sg = gs + ((size_t)e * I + row0 + half_) * NG + j;
    const device uchar* Su = us + ((size_t)e * I + row0 + half_) * NG + j;
    const device half* xp = x16 + (p / 8) * D + j * 16;
    float ag[R], au[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) { ag[r] = 0.f; au[r] = 0.f; }
    half2 xh[8], wg[8], wu[8];
    for (int i = 0; i < NI; ++i) {
        int g = i * 16;
        load8h(xp + g * 16, xh);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            unpack_lut(Wg[2 * r * NG + g], wg, lut); unpack_lut(Wu[2 * r * NG + g], wu, lut);
            ag[r] += e4m3s(Sg[2 * r * NG + g]) * dot16_hh(wg, xh);
            au[r] += e4m3s(Su[2 * r * NG + g]) * dot16_hh(wu, xh);
        }
    }
    float gsc = gg[e] * KSC, usc = ug[e] * KSC;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float G = ag[r], U = au[r];
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) { G += simd_shuffle_xor(G, o); U += simd_shuffle_xor(U, o); }
        if (j == 0) h16[p * I + row0 + 2 * r + half_] = half(bf16r(softcap_swiglu(bf16r(G * gsc), bf16r(U * usc))));
    }
"""

GU_P_MXFP8 = _PAIR_GATE + r"""
    constexpr int NU = D / 4, NI = D / 256;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const int p = order[threadgroup_position_in_grid.x];
    const int e = sel[p];
    uint half_ = lane >> 4, j = lane & 15;
    int row0 = (threadgroup_position_in_grid.y * NSG + sg) * 2 * R;
    const device uint* Wg = gw + ((size_t)e * I + row0 + half_) * NU;
    const device uint* Wu = uw + ((size_t)e * I + row0 + half_) * NU;
    const device uchar* Sg = gs + ((size_t)e * I + row0 + half_) * (D / 32);
    const device uchar* Su = us + ((size_t)e * I + row0 + half_) * (D / 32);
    const device half* xp = x16 + (p / 8) * D;
    float ag[R], au[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) { ag[r] = 0.f; au[r] = 0.f; }
    half2 xh[8], w[8];
    for (int i = 0; i < NI; ++i) {
        int col = i * 256 + j * 16;
        load8h(xp + col, xh);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            unpack_fp8(*((const device uint4*)(Wg + 2 * r * NU + col / 4)), w);
            ag[r] += exp2(float(Sg[2 * r * (D / 32) + col / 32]) - 119.f) * dot16_fp8hh(w, xh);
            unpack_fp8(*((const device uint4*)(Wu + 2 * r * NU + col / 4)), w);
            au[r] += exp2(float(Su[2 * r * (D / 32) + col / 32]) - 119.f) * dot16_fp8hh(w, xh);
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float G = ag[r], U = au[r];
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) { G += simd_shuffle_xor(G, o); U += simd_shuffle_xor(U, o); }
        if (j == 0) h16[p * I + row0 + 2 * r + half_] = half(bf16r(softcap_swiglu(bf16r(G), bf16r(U))));
    }
"""

# down: LPR lanes per row (consecutive 16-input groups), 32 / LPR rows per simdgroup per r
DN_P_NVFP4 = _PAIR_GATE + _LUT4 + f"    const float KSC = {KSC};\n" + r"""
    constexpr int NG = I / 16, NI = NG / LPR, QR = 32 / LPR;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const int p = order[threadgroup_position_in_grid.x];
    const int e = sel[p];
    uint q = lane / LPR, j = lane % LPR;
    int row0 = (threadgroup_position_in_grid.y * NSG + sg) * QR * R;
    const device uint2* W = (const device uint2*)dw + ((size_t)e * D + row0 + q) * NG + j;
    const device uchar* Sc = ds + ((size_t)e * D + row0 + q) * NG + j;
    const device half* hp = h16 + p * I + j * 16;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    half2 xh[8], w[8];
    for (int i = 0; i < NI; ++i) {
        int g = i * LPR;
        load8h(hp + g * 16, xh);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            unpack_lut(W[QR * r * NG + g], w, lut);
            acc[r] += e4m3s(Sc[QR * r * NG + g]) * dot16_hh(w, xh);
        }
    }
    const float f = rw[p] * dg[e] * KSC;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float s = acc[r];
        #pragma unroll
        for (int o = LPR / 2; o > 0; o >>= 1) s += simd_shuffle_xor(s, o);
        if (j == 0) y[p * D + row0 + QR * r + q] = s * f;
    }
"""

DN_P_MXFP8 = _PAIR_GATE + r"""
    constexpr int NU = I / 4, NS = I / 32, CH = I / 16, NI = CH / LPR, QR = 32 / LPR;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const int p = order[threadgroup_position_in_grid.x];
    const int e = sel[p];
    uint q = lane / LPR, j = lane % LPR;
    int row0 = (threadgroup_position_in_grid.y * NSG + sg) * QR * R;
    const device half* hp = h16 + p * I;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    half2 xh[8], w[8];
    for (int i = 0; i < NI; ++i) {
        int c = i * LPR + j;
        load8h(hp + c * 16, xh);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            size_t ro = (size_t)e * D + row0 + QR * r + q;
            unpack_fp8(*((const device uint4*)(dw + ro * NU + c * 4)), w);
            acc[r] += exp2(float(ds[ro * NS + c / 2]) - 119.f) * dot16_fp8hh(w, xh);
        }
    }
    const float f = rw[p];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float s = acc[r];
        #pragma unroll
        for (int o = LPR / 2; o > 0; o >>= 1) s += simd_shuffle_xor(s, o);
        if (j == 0) y[p * D + row0 + QR * r + q] = s * f;
    }
"""

# sum the 8 pairs per token (k order) -> bf16 -> mlp_sconv over the T rows (conv history) -> + resid.
# Every load comes before the first store (stores through st may alias, so later loads would wait on
# them); masked rows write zeros and no conv state (rows from teff on are never read back).
COMBINE_SRC = r"""
    const int row = thread_position_in_grid.x;
    device float* st = const_cast<device float*>(cst);
    const int nb = ctl[1];
    const int teff = ctl[2];
    float t0 = st[nb * D + row], t1 = st[(nb + 1) * D + row], t2 = st[(nb + 2) * D + row];
    float a[TT], rs[TT];
    const float c0 = float(cw[row * 4 + 0]), c1 = float(cw[row * 4 + 1]);
    const float c2 = float(cw[row * 4 + 2]), c3 = float(cw[row * 4 + 3]);
    #pragma unroll
    for (int t = 0; t < TT; ++t) {
        float v = 0.f;
        if (t < teff) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) v += y[(t * 8 + k) * D + row];
            rs[t] = resid[t * D + row];
        }
        a[t] = bf16r(v);
    }
    st[row] = t0; st[D + row] = t1; st[2 * D + row] = t2;
    #pragma unroll
    for (int t = 0; t < TT; ++t) {
        if (t >= teff) {
            out[t * D + row] = 0.f;
            continue;
        }
        float val = 0.f;
        val = val + t0 * c0;
        val = val + t1 * c1;
        val = val + t2 * c2;
        val = val + a[t] * c3;
        out[t * D + row] = bf16r(bf16r((val + a[t]) / 2.236068f) + rs[t]);
        st[(3 + t) * D + row] = a[t];
        t0 = t1; t1 = t2; t2 = a[t];
    }
"""

HDR_T += r"""
inline void load8h(const device half* x, thread half2* xh) {   // 16 consecutive fp16 -> 8 half2
    uint4 a = *(const device uint4*)x, b = *(const device uint4*)(x + 8);
    xh[0] = as_type<half2>(a.x); xh[1] = as_type<half2>(a.y); xh[2] = as_type<half2>(a.z); xh[3] = as_type<half2>(a.w);
    xh[4] = as_type<half2>(b.x); xh[5] = as_type<half2>(b.y); xh[6] = as_type<half2>(b.z); xh[7] = as_type<half2>(b.w);
}
inline float dot16_hh(thread const half2* p, thread const half2* xh) {   // fp16 products and sums
    half2 a = p[0] * xh[0];
    #pragma unroll
    for (int s = 1; s < 8; ++s) a = fma(p[s], xh[s], a);
    return float(a.x) + float(a.y);
}
inline void unpack_lut(uint2 w, thread half2* p, threadgroup const uint* lut) {
    // byte k of w.x -> elements (2k, 2k + 1), of w.y -> (8 + 2k, 9 + 2k): natural order
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        p[k] = as_type<half2>(lut[extract_bits(w.x, 8 * k, 8)]);
        p[4 + k] = as_type<half2>(lut[extract_bits(w.y, 8 * k, 8)]);
    }
}
inline float e4m3p(uint b) {   // e4m3s for a byte with its sign bit clear
    return float(as_type<half>(ushort(b << 7)));
}
inline float dot16_fp8hh(thread const half2* p, thread const half2* xh) {
    // p from unpack_fp8: p[2i] = (byte 0, byte 2), p[2i + 1] = (byte 1, byte 3) of word i; xh natural
    half2 a = half2(p[0].x, p[1].x) * xh[0];
    a = fma(half2(p[0].y, p[1].y), xh[1], a);
    #pragma unroll
    for (int i = 1; i < 4; ++i) {
        a = fma(half2(p[2 * i].x, p[2 * i + 1].x), xh[2 * i], a);
        a = fma(half2(p[2 * i].y, p[2 * i + 1].y), xh[2 * i + 1], a);
    }
    return float(a.x) + float(a.y);
}
"""

GU_P_CFG = {"nvfp4": (4, 2), "mxfp8": (4, 1)}        # (simdgroups, R): 2 * R rows per simdgroup
DN_P_CFG = {"nvfp4": (2, 4, 8), "mxfp8": (2, 2, 8)}  # (simdgroups, R, LPR): 32 / LPR * R rows per simdgroup


# Per-slot variants ("v"): one threadgroup per expert slot (expert_slots) unpacks each weight group
# once for all of the slot's 1..CMAX pairs. Each pair count has its own compile-time path, picked
# by the slot's count (uniform per threadgroup): runtime row guards or rows padded with copies
# made the compiler's code far slower (HARDWARE.md "Verify experts"). Per pair, the arithmetic and its
# order match the per-pair kernels exactly. CMAX 3-4 lose: the largest path sets the registers and
# so the occupancy of all of them. PS (template): every nvfp4 scale byte has its sign bit clear
# (Engine checks at load), so e4m3 -> half is one shift.
CMAX = 2
_SLOT_HEAD = r"""
    const int u = threadgroup_position_in_grid.x;
    if (u >= uinfo[0]) return;
"""


def _paths(pre, body):
    out = pre + "    const int e = uinfo[1 + 3 * u], st = uinfo[2 + 3 * u], cnt = uinfo[3 + 3 * u];\n"
    for c in range(1, CMAX + 1):
        out += f"    {'if' if c == 1 else 'else if'} (cnt == {c}) {{\n        constexpr int CC = {c};\n" + body + "    }\n"
    return out


_PP = r"""
        int pp[CC];
        #pragma unroll
        for (int c = 0; c < CC; ++c) pp[c] = order[st + c];
"""

GU_V_NVFP4 = _SLOT_HEAD + _LUT4 + f"    const float KSC = {KSC};\n" + _paths(r"""
    constexpr int NG = D / 16, NI = NG / 16;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    uint half_ = lane >> 4, j = lane & 15;
    int row0 = (threadgroup_position_in_grid.y * NSG + sg) * 2 * R;
""", _PP + r"""
        const device uint2* Wg = (const device uint2*)gw + ((size_t)e * I + row0 + half_) * NG + j;
        const device uint2* Wu = (const device uint2*)uw + ((size_t)e * I + row0 + half_) * NG + j;
        const device uchar* Sg = gs + ((size_t)e * I + row0 + half_) * NG + j;
        const device uchar* Su = us + ((size_t)e * I + row0 + half_) * NG + j;
        const device half* xp[CC];
        #pragma unroll
        for (int c = 0; c < CC; ++c) xp[c] = x16 + (pp[c] / 8) * D + j * 16;
        float ag[CC][R], au[CC][R];
        #pragma unroll
        for (int c = 0; c < CC; ++c)
            #pragma unroll
            for (int r = 0; r < R; ++r) { ag[c][r] = 0.f; au[c][r] = 0.f; }
        half2 xh[CC][8], w[8];
        for (int i = 0; i < NI; ++i) {
            int g = i * 16;
            #pragma unroll
            for (int c = 0; c < CC; ++c) load8h(xp[c] + g * 16, xh[c]);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                unpack_lut(Wg[2 * r * NG + g], w, lut);
                float s = PS ? e4m3p(Sg[2 * r * NG + g]) : e4m3s(Sg[2 * r * NG + g]);
                #pragma unroll
                for (int c = 0; c < CC; ++c) ag[c][r] += s * dot16_hh(w, xh[c]);
                unpack_lut(Wu[2 * r * NG + g], w, lut);
                s = PS ? e4m3p(Su[2 * r * NG + g]) : e4m3s(Su[2 * r * NG + g]);
                #pragma unroll
                for (int c = 0; c < CC; ++c) au[c][r] += s * dot16_hh(w, xh[c]);
            }
        }
        float gsc = gg[e] * KSC, usc = ug[e] * KSC;
        #pragma unroll
        for (int c = 0; c < CC; ++c) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                float G = ag[c][r], U = au[c][r];
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) { G += simd_shuffle_xor(G, o); U += simd_shuffle_xor(U, o); }
                if (j == 0) h16[pp[c] * I + row0 + 2 * r + half_] = half(bf16r(softcap_swiglu(bf16r(G * gsc), bf16r(U * usc))));
            }
        }
""")

GU_V_MXFP8 = _SLOT_HEAD + _paths(r"""
    constexpr int NU = D / 4, NI = D / 256;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    uint half_ = lane >> 4, j = lane & 15;
    int row0 = (threadgroup_position_in_grid.y * NSG + sg) * 2 * R;
""", _PP + r"""
        const device uint* Wg = gw + ((size_t)e * I + row0 + half_) * NU;
        const device uint* Wu = uw + ((size_t)e * I + row0 + half_) * NU;
        const device uchar* Sg = gs + ((size_t)e * I + row0 + half_) * (D / 32);
        const device uchar* Su = us + ((size_t)e * I + row0 + half_) * (D / 32);
        float ag[CC][R], au[CC][R];
        #pragma unroll
        for (int c = 0; c < CC; ++c)
            #pragma unroll
            for (int r = 0; r < R; ++r) { ag[c][r] = 0.f; au[c][r] = 0.f; }
        half2 xh[CC][8], w[8];
        for (int i = 0; i < NI; ++i) {
            int col = i * 256 + j * 16;
            #pragma unroll
            for (int c = 0; c < CC; ++c) load8h(x16 + (pp[c] / 8) * D + col, xh[c]);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                unpack_fp8(*((const device uint4*)(Wg + 2 * r * NU + col / 4)), w);
                float s = exp2(float(Sg[2 * r * (D / 32) + col / 32]) - 119.f);
                #pragma unroll
                for (int c = 0; c < CC; ++c) ag[c][r] += s * dot16_fp8hh(w, xh[c]);
                unpack_fp8(*((const device uint4*)(Wu + 2 * r * NU + col / 4)), w);
                s = exp2(float(Su[2 * r * (D / 32) + col / 32]) - 119.f);
                #pragma unroll
                for (int c = 0; c < CC; ++c) au[c][r] += s * dot16_fp8hh(w, xh[c]);
            }
        }
        #pragma unroll
        for (int c = 0; c < CC; ++c) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                float G = ag[c][r], U = au[c][r];
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) { G += simd_shuffle_xor(G, o); U += simd_shuffle_xor(U, o); }
                if (j == 0) h16[pp[c] * I + row0 + 2 * r + half_] = half(bf16r(softcap_swiglu(bf16r(G), bf16r(U))));
            }
        }
""")

# down: unlike gate/up, all R weight groups are unpacked first and each pair's h row loaded in turn
DN_V_NVFP4 = _SLOT_HEAD + _LUT4 + f"    const float KSC = {KSC};\n" + _paths(r"""
    constexpr int NG = I / 16, NI = NG / LPR, QR = 32 / LPR;
    static_assert(NG % LPR == 0, "LPR must divide I / 16");
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    uint q = lane / LPR, j = lane % LPR;
    int row0 = (threadgroup_position_in_grid.y * NSG + sg) * QR * R;
""", _PP + r"""
        const device uint2* W = (const device uint2*)dw + ((size_t)e * D + row0 + q) * NG + j;
        const device uchar* Sc = ds + ((size_t)e * D + row0 + q) * NG + j;
        float acc[CC][R];
        #pragma unroll
        for (int c = 0; c < CC; ++c)
            #pragma unroll
            for (int r = 0; r < R; ++r) acc[c][r] = 0.f;
        half2 xh[8], w[R][8];
        float sc[R];
        for (int i = 0; i < NI; ++i) {
            int g = i * LPR;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                unpack_lut(W[QR * r * NG + g], w[r], lut);
                sc[r] = PS ? e4m3p(Sc[QR * r * NG + g]) : e4m3s(Sc[QR * r * NG + g]);
            }
            #pragma unroll
            for (int c = 0; c < CC; ++c) {
                load8h(h16 + pp[c] * I + j * 16 + g * 16, xh);
                #pragma unroll
                for (int r = 0; r < R; ++r) acc[c][r] += sc[r] * dot16_hh(w[r], xh);
            }
        }
        #pragma unroll
        for (int c = 0; c < CC; ++c) {
            const float f = rw[pp[c]] * dg[e] * KSC;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                float s = acc[c][r];
                #pragma unroll
                for (int o = LPR / 2; o > 0; o >>= 1) s += simd_shuffle_xor(s, o);
                if (j == 0) y[pp[c] * D + row0 + QR * r + q] = s * f;
            }
        }
""")

GU_V_CFG = {"nvfp4": (2, 2), "mxfp8": (4, 1)}  # (simdgroups, R)
DN_V_CFG = {"nvfp4": (2, 4, 8)}                # (simdgroups, R, LPR)
# smallest T that uses the per-slot kernels (M1 Max, real routing; below it they tie or lose: mostly
# single-pair slots, and the 2-pair path's registers cost occupancy). mxfp8 down never gains.
V_MIN_T = {("gu", "nvfp4"): 4, ("dn", "nvfp4"): 4, ("gu", "mxfp8"): 6}


def expert_slots(sel, ctl, tt):
    """sel int32 [tt * 8], ctl [pos, nb, teff] -> (order int32 [tt * 8], uinfo int32 [1 + 3 * tt * 8]); see SLOTS_SRC."""
    k = tkernel("ink_slots", ["sel", "ctl"], ["order", "uinfo"], SLOTS_SRC)
    return k(inputs=[sel, ctl], template=[("TT", tt), ("C", CMAX)], grid=(64, 1, 1), threadgroup=(64, 1, 1),
             output_shapes=[(tt * 8,), (1 + 3 * tt * 8,)], output_dtypes=[mx.int32, mx.int32])


def _use_v(kind, mode, tt, v):
    return (kind, mode) in V_MIN_T and (tt >= V_MIN_T[kind, mode] if v is None else v)


def experts_p(x16, sel, slots, rw, sw, cst, cw, resid, ctl, mode, tt, ps=False, v=None, gu_cfg=None,
              dn_cfg=None, combine=True):
    """MoE over tt rows. x16 fp16 [tt, D] (normed); sel int32 [tt * 8]; slots from expert_slots;
    rw f32 [tt * 8]; cst f32 [3 + TMAX, D] conv history (ctl = [pos, nb, teff]); resid f32 [tt, D];
    ps: no nvfp4 scale byte has its sign bit set -> new x f32 [tt, D] (combine=False: the per-pair y
    f32 [tt * 8, D]). Gate/up and down each run per pair or per slot as V_MIN_T says (v: force)."""
    order, uinfo = slots
    g, up, d = sw.gate_proj, sw.up_proj, sw.down_proj
    E, I, _ = g.weight.shape
    nv = mode == "nvfp4"
    wn = ["gw", "gs"] + ["gg"] * nv + ["uw", "us"] + ["ug"] * nv
    w = [g.weight, g.scales, g.weight_scale_2, up.weight, up.scales, up.weight_scale_2] if nv else \
        [g.weight, g.scales, up.weight, up.scales]
    if _use_v("gu", mode, tt, v):
        nsg, R = gu_cfg or GU_V_CFG[mode]
        kg = tkernel("ink_gu_v_" + mode, ["x16", "order", "uinfo"] + wn, ["h16"], GU_V_NVFP4 if nv else GU_V_MXFP8)
        ins, tmpl = [x16, order, uinfo] + w, [("PS", bool(ps))] * nv
    else:
        nsg, R = gu_cfg or GU_P_CFG[mode]
        kg = tkernel("ink_gu_p_" + mode, ["x16", "sel", "order", "ctl"] + wn, ["h16"], GU_P_NVFP4 if nv else GU_P_MXFP8)
        ins, tmpl = [x16, sel, order, ctl] + w, []
    h16 = kg(inputs=ins, template=[("D", D), ("I", I), ("NSG", nsg), ("R", R)] + tmpl,
             grid=(tt * 8 * nsg * 32, I // (nsg * R * 2), 1), threadgroup=(nsg * 32, 1, 1),
             output_shapes=[(tt * 8, I)], output_dtypes=[mx.float16])[0]
    wn = ["dw", "ds"] + ["dg"] * nv
    w = [d.weight, d.scales, d.weight_scale_2] if nv else [d.weight, d.scales]
    if _use_v("dn", mode, tt, v):
        nsg, R, lpr = dn_cfg or DN_V_CFG[mode]
        kd = tkernel("ink_dn_v_" + mode, ["h16", "order", "uinfo", "rw"] + wn, ["y"], DN_V_NVFP4)
        ins, tmpl = [h16, order, uinfo, rw] + w, [("PS", bool(ps))]
    else:
        nsg, R, lpr = dn_cfg or DN_P_CFG[mode]
        kd = tkernel("ink_dn_p_" + mode, ["h16", "sel", "order", "rw", "ctl"] + wn, ["y"], DN_P_NVFP4 if nv else DN_P_MXFP8)
        ins, tmpl = [h16, sel, order, rw, ctl] + w, []
    y = kd(inputs=ins, template=[("D", D), ("I", I), ("NSG", nsg), ("R", R), ("LPR", lpr)] + tmpl,
           grid=(tt * 8 * nsg * 32, D // (nsg * (32 // lpr) * R), 1), threadgroup=(nsg * 32, 1, 1),
           output_shapes=[(tt * 8, D)], output_dtypes=[mx.float32])[0]
    if not combine:
        return y
    kc = tkernel("ink_combine_p", ["y", "cst", "cw", "resid", "ctl"], ["out"], COMBINE_SRC)
    return kc(inputs=[y, cst, cw, resid, ctl], template=[("D", D), ("TT", tt)],
              grid=(D, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(tt, D)], output_dtypes=[mx.float32])[0]


# --------------------------------------------------------------------------------------
# The per-row kernels of kern.py over TT rows. Each per-row argument NAME is passed as NAME_T and
# offset by row * S_NAME (template constant; 0 = shared by all rows); the row is grid y (these
# kernels use only grid x), or for the split attention kernels interleaved into grid x (row =
# tg.x % TT_), so the TT threadgroups of one split are adjacent and share their K/V reads in cache.
# Outputs that feed qmv_mma2 are float32 (bf16-rounded values) instead of bf16.
def _rowk(name, src, ins, outs, rows, pre=None, repl=(), mask=""):
    """mask: code run after the row pointers are set (masked rows: see ctl in the module doc)."""
    key = "t_" + name
    k = _tcache.get(key)
    if k is None:
        for a, b in repl:
            assert a in src, (name, a)
            src = src.replace(a, b)
        p = "    const int tt_ = threadgroup_position_in_grid.y;\n" if pre is None else pre
        for n in rows:
            p += f"    auto {n} = {n}_T + tt_ * S_{n};\n"
        p += mask
        k = mx.fast.metal_kernel(name=key, input_names=[n + "_T" if n in rows else n for n in ins],
                                 output_names=[n + "_T" if n in rows else n for n in outs],
                                 source=p + src, header=K.HEADER + HDR_T)
        _tcache[key] = k
    return k


def embed_t(toks, w, scales, biases, gamma):
    tt = toks.shape[0]
    k = _rowk("embed", K.EMB_SRC, ["tok", "w", "scales", "biases", "gamma"], ["out"], ["tok", "out"])
    return k(inputs=[toks, w, scales, biases, gamma], template=[("D", D), ("S_tok", 1), ("S_out", D)],
             grid=(256, tt, 1), threadgroup=(256, 1, 1), output_shapes=[(tt, D)], output_dtypes=[mx.float32])[0]


def _mix_mask(zero):
    w = " ".join(f"{o}[c] = 0.f;" for o in zero)
    return (f"""    if (tt_ >= ctl[2]) {{   // masked row: zeros in the outputs read downstream, nothing else
        for (int j = 0; j < D / 256; ++j) {{
            int c = threadgroup_position_in_grid.x * D + thread_position_in_threadgroup.x + 256 * j;
            {w}
        }}
        return;
    }}
""")


def mix_t(states, query, gammas, tt, nq=1, raw=False, q_rows=False, ctl=None, zero=("mixed_out", "normed", "pn")):
    """kern.mix over tt rows: states [tt, D] each; query shared ([nq, D]) or per row (q_rows).
    -> mixed f32, normed f32 (bf16-rounded), pn f32, each [tt, nq, D].
    ctl: masked rows (from ctl[2] on) write zeros to the outputs named in zero and leave the others
    unwritten (the zero stores are most of a masked row's cost: 0.2 ms per pass at teff 1-2)."""
    ns = len(states)
    s = list(states) + [states[0]] * (5 - ns)
    g = list(gammas) + [gammas[0]] * (3 - len(gammas))
    m = ctl is not None
    zero = tuple(o for o in ("mixed_out", "normed", "pn") if o in zero)
    k = _rowk("mix" + ("m_" + "".join(o[0] for o in zero) if m else ""), K.MIX_SRC,
              ["s0", "s1", "s2", "s3", "s4", "query", "g0", "g1", "g2"] + ["ctl"] * m,
              ["mixed_out", "normed", "pn"], ["s0", "s1", "s2", "s3", "s4", "query", "mixed_out", "normed", "pn"],
              repl=[("normed[c] = bfloat16_t(n * gg[j]);", "normed[c] = float(bfloat16_t(n * gg[j]));")],
              mask=_mix_mask(zero) if m else "")
    tmpl = [("D", D), ("NS", ns), ("NQ", nq), ("RAW", raw)] + [(f"S_s{i}", D) for i in range(5)]
    tmpl += [("S_query", D if q_rows else 0), ("S_mixed_out", nq * D), ("S_normed", nq * D), ("S_pn", nq * D)]
    return k(inputs=[*s, query, *g] + [ctl] * m, template=tmpl, grid=(256 * nq, tt, 1), threadgroup=(256, 1, 1),
             output_shapes=[(tt, nq, D)] * 3, output_dtypes=[mx.float32] * 3)


def norm_t(x, gammas, tt):
    """kern.norm over tt rows: x [tt, nc, D] -> f32 (bf16-rounded) [tt, nc, D]."""
    nc = x.shape[1]
    g = list(gammas) + [gammas[0]] * (3 - len(gammas))
    k = _rowk("norm", K.NORM_SRC, ["x", "g0", "g1", "g2"], ["out"], ["x", "out"],
              repl=[("out[q * D + tid + T * j] = bfloat16_t(v[j] * inv * g[j]);",
                     "out[q * D + tid + T * j] = float(bfloat16_t(v[j] * inv * g[j]));")])
    return k(inputs=[x, *g], template=[("D", D), ("S_x", nc * D), ("S_out", nc * D)], grid=(256 * nc, tt, 1),
             threadgroup=(256, 1, 1), output_shapes=[(tt, nc, D)], output_dtypes=[mx.float32])[0]


def messages_t(a, b, mq, tt):
    rows = mq.shape[0] * mq.shape[1]
    k = _rowk("msg", K.MSG_SRC, ["a", "b", "mq"], ["msg", "msgn"], ["a", "b", "msg", "msgn"])
    return k(inputs=[a, b, mq], template=[("D", D), ("S_a", D), ("S_b", D), ("S_msg", rows * D), ("S_msgn", rows * D)],
             grid=(256 * rows, tt, 1), threadgroup=(256, 1, 1),
             output_shapes=[(tt, rows, D)] * 2, output_dtypes=[mx.float32] * 2)


_MASK_EXIT = "    if (tt_ >= ctl[2]) return;   // masked row\n"


def controllers_t(pn, mixed, msg, msgn, moff, dw, fw, gw, nc, nq, mlp, tt, ctl):
    """Masked rows (ctl[2]) -> zeros."""
    mrows = msg.shape[1]
    t = [("D", D), ("NQ", nq), ("MLP", mlp), ("MOFF", moff)]
    k1 = _rowk("ctl1", K.CTL1_SRC, ["pn", "msgn", "dw", "ctl"], ["hid"], ["pn", "msgn", "hid"], mask=_MASK_EXIT)
    hid = k1(inputs=[pn, msgn, dw, ctl], template=t + [("S_pn", nq * D), ("S_msgn", mrows * D), ("S_hid", nc * 64)],
             grid=(nc * 64 * 288, tt, 1), threadgroup=(288, 1, 1),
             output_shapes=[(tt, nc * 64)], output_dtypes=[mx.float32])[0]
    k2 = _rowk("ctl2", K.CTL2_SRC, ["hid", "fw", "gw", "mixed", "msg", "ctl"], ["out"], ["hid", "mixed", "msg", "out"],
               mask="    if (tt_ >= ctl[2]) {   // masked row: zeros\n        if (thread_position_in_grid.x % 8 == 0) "
                    "out[thread_position_in_grid.x / 8] = 0.f;\n        return;\n    }\n")
    return k2(inputs=[hid, fw, gw, mixed, msg, ctl],
              template=t + [("S_hid", nc * 64), ("S_mixed", nq * D), ("S_msg", mrows * D), ("S_out", nc * D)],
              grid=(nc * D * 8, tt, 1), threadgroup=(256, 1, 1),
              output_shapes=[(tt, nc, D)], output_dtypes=[mx.float32])[0]


def routerp_t(states, query, gamma, w, ebias, scratch, mode, tt, ctl):
    """kern.routerp over tt rows (scratch: int32 [>= tt * 160], zeros) -> sel int32 [tt * 8],
    rw f32 [tt * 8], xn fp16 [tt, D] (the bf16-rounded normed row, for experts_p). Masked rows
    (ctl[2]) are not written (experts_p skips them)."""
    ns = len(states)
    st = list(states) + [states[0]] * (5 - ns)
    assert w.shape[0] == 128
    k = _rowk("routerp", K.ROUTERP_SRC, ["s0", "s1", "s2", "s3", "s4", "query", "g0", "w", "ebias", "scratch", "ctl"],
              ["sel", "rw", "xn"], ["s0", "s1", "s2", "s3", "s4", "query", "scratch", "sel", "rw", "xn"],
              repl=[("xn[c] = bfloat16_t(x);", "xn[c] = half(x);")], mask=_MASK_EXIT)
    tmpl = [("D", D), ("NS", ns), ("MODE", mode), ("NTG", 16)] + [(f"S_s{i}", D) for i in range(5)]
    tmpl += [("S_query", D if mode == 2 else 0), ("S_scratch", 160), ("S_sel", 8), ("S_rw", 8), ("S_xn", D)]
    return k(inputs=[*st, query, gamma, w, ebias, scratch, ctl], template=tmpl,
             grid=(16 * 256, tt, 1), threadgroup=(256, 1, 1),
             output_shapes=[(tt * 8,), (tt * 8,), (tt, D)], output_dtypes=[mx.int32, mx.float32, mx.float16])


# ---- prep over TT rows: q / r heads one (slot, row) per simdgroup; each k / v head's short conv runs
# over the rows in order in one simdgroup (conv history in kst / vst, see the module doc) and writes
# the rows' K / V at positions pos .. pos + TT - 1.
_PREP_T_HEAD = r"""
    uint lane = thread_index_in_simdgroup;
    int s = threadgroup_position_in_grid.x;
    int tt_ = threadgroup_position_in_grid.y;
    if (s < 24 || s >= 40) {
        int pos = ctl[0] + tt_;
        const device float* pr = proj + (size_t)tt_ * NP;
        float tau = 1.f;
        if (GLOBAL) tau = 1.f + 0.1f * metal::precise::log(max(float(pos + 1) / 8192.f, 1.f));
        if (s < 24) {
            int h = s;
            float xs[4], ss = 0.f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int c = h * 128 + lane * 4 + i;
                xs[i] = pr[c] * float(q_scale[c]);
                ss += xs[i] * xs[i];
            }
            ss = simd_sum(ss);
            float f = 22.627416997969522f / (metal::precise::sqrt(ss) + 1e-6f);
            f = f > 1.f ? 1.f : f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v = bf16r(xs[i] * f);
                if (GLOBAL) v = bf16r(v * tau);
                qo[tt_ * 3072 + h * 128 + lane * 4 + i] = v;
            }
        } else {
            int h = s - 40;
            if (lane >= 16) return;
            float ss = 0.f, own = 0.f;
            for (int i = 0; i < 16; ++i) {
                float v = pr[3072 + h * 16 + i] * float(rel_scale[h * 16 + i]);
                ss += v * v;
                if (i == (int)lane) own = v;
            }
            float f = 8.f / (metal::precise::sqrt(ss) + 1e-6f);
            f = f > 1.f ? 1.f : f;
            float v = bf16r(own * f);
            if (GLOBAL) v = bf16r(v * tau);
            ro[tt_ * 384 + h * 16 + lane] = v;
        }
        return;
    }
    if (tt_ != 0) return;
    bool isv = s >= 32;
    int h = s - (isv ? 32 : 24);
    int off = isv ? V_OFF : K_OFF;
    device float* st = const_cast<device float*>(isv ? vst : kst);
    const device bfloat16_t* cwp = isv ? vcw : kcw;
    const int nb = ctl[1];
    float h0[4], h1[4], h2[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = h * 128 + lane * 4 + i;
        h0[i] = st[nb * 1024 + c]; h1[i] = st[(nb + 1) * 1024 + c]; h2[i] = st[(nb + 2) * 1024 + c];
    }
    // every load before the first store (st and the cache writes may alias the inputs); rows from
    // teff on are skipped: their K / V and conv state are never read (the slots keep older finite values)
    const int te = min(ctl[2], TT);
    float xin_[TT][4], dw_[TT][4];
    #pragma unroll
    for (int t = 0; t < TT; ++t) {            // all rows (unused past teff): no wait on ctl first
        const device float* pr = proj + (size_t)t * NP;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            xin_[t][i] = pr[off + h * 128 + lane * 4 + i];
            if (GLOBAL) dw_[t][i] = pr[(isv ? VW_OFF : KW_OFF) + h * 4 + i];
        }
    }
    float cw_[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = h * 128 + lane * 4 + i;
        #pragma unroll
        for (int j = 0; j < 4; ++j) cw_[i][j] = GLOBAL ? float(cwp[j * 1024 + c]) : float(cwp[c * 4 + j]);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = h * 128 + lane * 4 + i;
        st[c] = h0[i]; st[1024 + c] = h1[i]; st[2048 + c] = h2[i];
    }
    #pragma unroll
    for (int t = 0; t < TT; ++t) {
        if (t >= te) break;
        const int pos = ctl[0] + t;
        float y[4], ss = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int c = h * 128 + lane * 4 + i;
            float xin = xin_[t][i];
            float t0 = h0[i], t1 = h1[i], t2 = h2[i];
            float o;
            if (GLOBAL) {
                float w0 = cw_[i][0] + dw_[t][0];
                float w1 = cw_[i][1] + dw_[t][1];
                float w2 = cw_[i][2] + dw_[t][2];
                float w3 = cw_[i][3] + dw_[t][3];
                float acc = 0.f;
                acc = acc + xin * w0;
                acc = acc + t2 * w1;
                acc = acc + t1 * w2;
                acc = acc + t0 * w3;
                o = bf16r((acc + xin) / 3.f);
            } else {
                float acc = 0.f;
                acc = acc + t0 * cw_[i][0];
                acc = acc + t1 * cw_[i][1];
                acc = acc + t2 * cw_[i][2];
                acc = acc + xin * cw_[i][3];
                o = bf16r((acc + xin) / 2.236068f);
            }
            st[(3 + t) * 1024 + c] = xin;
            h0[i] = t1; h1[i] = t2; h2[i] = xin;
            y[i] = o;
            ss += o * o;
        }
        ss = simd_sum(ss);
        float f;
        if (isv) {
            f = metal::precise::rsqrt(ss / 128.f + 1e-6f);
        } else {
            f = 22.627416997969522f / (metal::precise::sqrt(ss) + 1e-6f);
            f = f > 1.f ? 1.f : f;
        }
"""
PREP_T_SRC = _PREP_T_HEAD + K._PREP_BF16_WRITE + "    }\n"
PREP_QT_SRC = _PREP_T_HEAD + K._PREP_Q_WRITE + "    }\n"


def prep_t(proj, ctl, q_scale, rel_scale, kcw, vcw, kst, vst, kc, vc, ks, vs, glob, cap, offs, vb, tt):
    """proj f32 [tt, NP] -> q f32 [tt, 3072], r f32 [tt, 384]; K / V rows written in place. ks / vs
    None: bf16 cache, else the quantized (global) cache."""
    t = [("GLOBAL", glob), ("CAP", cap), ("K_OFF", offs["k"]), ("V_OFF", offs["v"]),
         ("KW_OFF", offs.get("kw", 0)), ("VW_OFF", offs.get("vw", 0)), ("NP", proj.shape[1]), ("TT", tt)]
    names = ["proj", "ctl", "q_scale", "rel_scale", "kcw", "vcw", "kst", "vst", "kc", "vc"]
    ins = [proj, ctl, q_scale, rel_scale, kcw, vcw, kst, vst, kc, vc]
    if ks is None:
        k = tkernel("ink_prep_t", names, ["qo", "ro"], PREP_T_SRC)
    else:
        k = tkernel("ink_prep_qt", names + ["ks", "vs"], ["qo", "ro"], PREP_QT_SRC)
        ins += [ks, vs]
        t += [("VB", vb)]
    return k(inputs=ins, template=t, grid=(64 * 32, tt, 1), threadgroup=(32, 1, 1),
             output_shapes=[(tt, 3072), (tt, 384)], output_dtypes=[mx.float32] * 2)


# ---- attention for TT query rows at positions pos .. pos + TT - 1 (each causal up to its own
# position; sliding rows each over their own window): the decode split kernels with the row
# interleaved into grid x, then the split combine per row.
_ATT_PRE = r"""
    const int tt_ = threadgroup_position_in_grid.x % TT_;
    const int tgx_ = threadgroup_position_in_grid.x / TT_, ngx_ = threadgroups_per_grid.x / TT_;
    const int posv[1] = {posv_T[0] + tt_};
    if (tt_ >= posv_T[2]) return;   // masked row (the combine writes zeros)
"""
_ATT_REPL = [("threadgroup_position_in_grid.x", "tgx_"), ("threadgroups_per_grid.x", "ngx_")]


def _att_rows_src():
    """ATTN_SPLIT_G_SRC with each threadgroup looping over rows rg_, rg_ + RG_, ... below teff: a pass
    with masked rows launches no threadgroups for them. (Launching ~450 threadgroups that only return
    cost ~1.2 ms per T=8 pass with one active row: each one still reserves its ~7.7 KB of threadgroup
    memory.) Rows are computed exactly as one threadgroup per row would compute them."""
    src = K.ATTN_SPLIT_G_SRC
    for a, b in _ATT_REPL:
        assert a in src, a
        src = src.replace(a, b)
    decl = [l for l in src.splitlines() if l.strip().startswith("threadgroup float")]
    assert len(decl) == 4, decl
    for l in decl:   # threadgroup memory: declared once, at kernel scope
        src = src.replace(l + "\n", "")
    pre = ("    const int rg_ = threadgroup_position_in_grid.x % RG_;\n"
           "    const int tgx_ = threadgroup_position_in_grid.x / RG_, ngx_ = threadgroups_per_grid.x / RG_;\n"
           + "\n".join(decl) + "\n"
           "    const int te_ = min(posv_T[2], TT_);\n"
           "    for (int tt_ = rg_; tt_ < te_; tt_ += RG_) {\n"
           "    const int posv[1] = {posv_T[0] + tt_};\n"
           "    auto q = q_T + tt_ * S_q; auto r = r_T + tt_ * S_r; auto part = part_T + tt_ * S_part;\n"
           "    {\n")
    return pre + src + "    }\n    threadgroup_barrier(mem_flags::mem_threadgroup);   // before the next row reuses sacc\n    }\n"


def attention_t(q, r, proj, rel_proj, kc, vc, ks, vs, ctl, glob, cap, n, vb, tt, nsg=4, keys_per_split=256,
                max_splits=64):
    """q [tt, 3072], r [tt, 384], proj [tt, NP]; n = keys of the last row -> f32 (bf16-rounded) [tt, 3072]."""
    ns = max(1, min(max_splits, -(-n // keys_per_split)))
    if ks is None:
        # rows looped over by RG_ = min(tt, 2) threadgroups per (split, kv head); HARDWARE.md, "Masked threadgroups"
        k = _tcache.get("t_attn_rows_g")
        if k is None:
            k = _tcache["t_attn_rows_g"] = mx.fast.metal_kernel(
                name="t_attn_rows_g", input_names=["q_T", "r_T", "rel_proj", "kc", "vc", "posv_T"],
                output_names=["part_T"], source=_att_rows_src(), header=K.HEADER + HDR_T)
        rg = min(tt, ATT_ROW_GROUPS)
        sp = 24 * ns * 132
        part = k(inputs=[q, r, rel_proj, kc, vc, ctl],
                 template=[("GLOBAL", glob), ("CAP", cap), ("WIN", 1024), ("NSG", nsg), ("LPK", 4), ("TT_", tt),
                           ("RG_", rg), ("S_q", 3072), ("S_r", 384), ("S_part", sp)],
                 grid=(ns * rg * nsg * 32, 8, 1), threadgroup=(nsg * 32, 1, 1),
                 output_shapes=[(tt * sp,)], output_dtypes=[mx.float32])[0]
        return _attn_combine(part, proj, ns, tt, ctl)
    else:
        assert vb == 8
        k1 = _rowk("attn_split_qg8", K.ATTN_SPLIT_QG8_SRC, ["q", "r", "rel_proj", "kc", "vc", "ks", "vs", "posv_T"],
                   ["part"], ["q", "r", "part"], pre=_ATT_PRE, repl=_ATT_REPL)
        ins = [q, r, rel_proj, kc, vc, ks, vs, ctl]
        tmpl = [("CAP", cap), ("NSG", nsg), ("VB", vb)]
    sp = 24 * ns * 132
    part = k1(inputs=ins, template=tmpl + [("TT_", tt), ("S_q", 3072), ("S_r", 384), ("S_part", sp)],
              grid=(ns * tt * nsg * 32, 8, 1), threadgroup=(nsg * 32, 1, 1),
              output_shapes=[(tt * sp,)], output_dtypes=[mx.float32])[0]
    return _attn_combine(part, proj, ns, tt, ctl)


def _attn_combine(part, proj, ns, tt, ctl):
    """part [tt, 24 heads, ns, 132] split partials (M, L, -, -, O[128]) -> f32 (bf16-rounded) [tt, 3072]
    (masked rows: zeros)."""
    sp = 24 * ns * 132
    k2 = _rowk("attn_comb", K.ATTN_COMBINE_SRC, ["part", "proj", "ctl"], ["out"], ["part", "proj", "out"],
               mask="    if (tt_ >= ctl[2]) { out[thread_position_in_grid.x] = 0.f; return; }   // masked row\n",
               repl=[("out[h * 128 + tid] = bfloat16_t(o * (1.f / (1.f + metal::precise::exp(-gt))));",
                      "out[h * 128 + tid] = float(bfloat16_t(o * (1.f / (1.f + metal::precise::exp(-gt)))));")])
    return k2(inputs=[part, proj, ctl], template=[("NS", ns), ("SINK_OFF", 6528), ("GATE_OFF", 3456), ("S_part", sp),
                                             ("S_proj", proj.shape[1]), ("S_out", 3072)],
              grid=(24 * 128, tt, 1), threadgroup=(128, 1, 1),
              output_shapes=[(tt, 3072)], output_dtypes=[mx.float32])[0]


# rel-position bias of every (row, head, distance < 1024), bf16-rounded as the decode kernels add it.
REL_BIAS_T_SRC = r"""
    uint dd = thread_position_in_grid.x, th = thread_position_in_grid.y;   // th = t * 24 + h
    const device float* rr = r + (th / 24) * 384 + (th % 24) * 16;
    float a = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) a += rr[i] * float(rel_proj[i * 1024 + dd]);
    rb[th * 1024 + dd] = bf16r(a);
"""


def rel_bias_t(r, rel_proj, tt):
    """r f32 [tt, 384] -> f32 [tt * 24, 1024]."""
    k = tkernel("ink_rel_bias_t", ["r", "rel_proj"], ["rb"], REL_BIAS_T_SRC)
    return k(inputs=[r, rel_proj], grid=(1024, tt * 24, 1), threadgroup=(256, 1, 1),
             output_shapes=[(tt * 24, 1024)], output_dtypes=[mx.float32])[0]


# ---- T-query attention over the k8v8 global cache: one threadgroup per (split, kv head) runs all
# 3 * TT query rows (row q = t * 3 + g: draft row t, head g of the kv head's group) through
# simdgroup MMA against each block of 32 keys, so K / V are read once for all rows instead of once
# per row. Simdgroup qt owns query rows 8 qt .. 8 qt + 7 (rows past 3 TT are padding).
# Fragment layout (MLX steel): lane owns C[fm][fn], C[fm][fn + 1]. Inner indices are permuted so a
# lane's operands are contiguous bytes:
#   scores S[q][key] = sum Q[q][d] K[key][d]: step dt, inner index c <-> dim 16 c + dt, so the lane
#     reads the 16-byte chunk fm of keys fn, fn + 1 (key tile kt: keys b + 8 kt ..);
#   output O[q][d] += P[q][key] V[key][d]: V tile dt covers dims 32 G + 8 (fn / 2) + 2 (dt % 4) +
#     {0, 1}, G = dt / 4 (one V scale group), so the lane reads 8 contiguous bytes of key fm per
#     group. The group's scale multiplies P (one A operand per group), not V.
# K and V bytes become exact half B operands (c4h: one magic-number int8x4 -> half4 per 4 MMAs);
# Q, P and the accumulators stay float. Blocks of 32 keys that every row sees in full, without rel
# bias (p <= pos - 1024), run a copy of the loop with no masks or clamps (_tq_interior). Register
# pressure decides the speed (HARDWARE.md): K is loaded per key tile, nothing is prefetched, and
# fragments are plain float2 registers.
# Row t sees keys p <= pos + t; rel bias for dd = pos + t - p < 1024 as decode.
ATTN_TQ_SRC = r"""
    uint lane = thread_index_in_simdgroup;
    const int qt = simdgroup_index_in_threadgroup;
    if (qt * 8 >= 3 * posv_T[2]) return;   // all 8 rows masked (no barriers: the simdgroup just leaves)
    const int s = threadgroup_position_in_grid.x, NS = threadgroups_per_grid.x;
    const int kvh = threadgroup_position_in_grid.y, h0 = kvh * 3;
    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    const int pos = posv_T[0];
    const int n = pos + TT;
    const int ch = ((n + NS - 1) / NS + 31) & ~31;
    const int a0 = s * ch, a1 = min(n, a0 + ch);
    const int qi = qt * 8 + fm;
    const bool qv = qi < 3 * TT;
    const int t = qv ? qi / 3 : 0, g = qi % 3;
    const int lim = qv ? pos + t : -1;
    const device float* qrow = q + t * 3072 + (h0 + g) * 128;
    const device float* rbrow = rb + (t * 24 + h0 + g) * 1024;
    float2 qa[16];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt)
        qa[dt] = qv ? 0.08838834764831845f * float2(qrow[fn * 16 + dt], qrow[(fn + 1) * 16 + dt]) : float2(0.f);
    float m = -1e30f, l = 0.f;
    float2 O[16];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) O[dt] = 0.f;
    const size_t base = (size_t)kvh * CAP;
    const device uchar* kb = (const device uchar*)kc + base * 128;
    const device uchar* vb = (const device uchar*)vc + base * 128;
    const device float* ksb = ks + base;
    const device float4* vsb = (const device float4*)(vs + base * 4);
    for (int b = a0; b < a1; b += 32) {
        // ---- scores
        simdgroup_float8x8 C[4];
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            C[kt] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
            uint4 kr[2];
            #pragma unroll
            for (int e = 0; e < 2; ++e)
                kr[e] = ((const device uint4*)(kb + (size_t)min(b + kt * 8 + fn + e, a1 - 1) * 128))[fm];
            #pragma unroll
            for (int d4 = 0; d4 < 4; ++d4) {
                const half4 k0 = c4h(kr[0][d4]), k1 = c4h(kr[1][d4]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    simdgroup_float8x8 A;
                    A.thread_elements()[0] = qa[4 * d4 + i].x;
                    A.thread_elements()[1] = qa[4 * d4 + i].y;
                    simdgroup_half8x8 B;
                    B.thread_elements()[0] = k0[i];
                    B.thread_elements()[1] = k1[i];
                    simdgroup_multiply_accumulate(C[kt], A, B, C[kt]);
                }
            }
        }
        // ---- scale, rel bias, causal mask, online softmax (a row's 32 keys sit in the 4 lanes
        // that share fm: lane bits 0 and 3)
        float2 S[4];
        float bm = -1e30f;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt)
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int p = b + kt * 8 + fn + e;
                float v = -1e30f;
                if (p <= lim && p < a1) {
                    v = C[kt].thread_elements()[e] * ksb[p];
                    const int dd = pos + t - p;
                    if (dd < 1024) v += rbrow[dd];
                }
                S[kt][e] = v;
                bm = max(bm, v);
            }
        bm = max(bm, simd_shuffle_xor(bm, (ushort)1));
        bm = max(bm, simd_shuffle_xor(bm, (ushort)8));
        const float mn = max(m, bm);
        const float f = metal::fast::exp(m - mn);
        float es = 0.f;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt)
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int p = b + kt * 8 + fn + e;
                const float pe = (p <= lim && p < a1) ? metal::fast::exp(S[kt][e] - mn) : 0.f;
                S[kt][e] = pe;
                es += pe;
            }
        es += simd_shuffle_xor(es, (ushort)1);
        es += simd_shuffle_xor(es, (ushort)8);
        l = l * f + es;
        m = mn;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) O[dt] *= f;
        // ---- values
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const size_t pv = (size_t)min(b + kt * 8 + fm, a1 - 1);
            const device uint2* vp = (const device uint2*)(vb + pv * 128 + (fn / 2) * 8);
            uint2 vr[4];
            #pragma unroll
            for (int G = 0; G < 4; ++G) vr[G] = vp[G * 4];
            const float4 s0 = vsb[min(b + kt * 8 + fn, a1 - 1)], s1 = vsb[min(b + kt * 8 + fn + 1, a1 - 1)];
            #pragma unroll
            for (int G = 0; G < 4; ++G) {
                simdgroup_float8x8 A;
                A.thread_elements()[0] = S[kt].x * s0[G];
                A.thread_elements()[1] = S[kt].y * s1[G];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const half4 h = c4h(vr[G][j]);
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int dt = 4 * G + 2 * j + i;
                        simdgroup_half8x8 B;
                        B.thread_elements()[0] = h[2 * i];
                        B.thread_elements()[1] = h[2 * i + 1];
                        simdgroup_float8x8 Cv;
                        Cv.thread_elements()[0] = O[dt].x;
                        Cv.thread_elements()[1] = O[dt].y;
                        simdgroup_multiply_accumulate(Cv, A, B, Cv);
                        O[dt] = float2(Cv.thread_elements()[0], Cv.thread_elements()[1]);
                    }
                }
            }
        }
    }
    if (qv) {
        device float* po = part + (size_t)t * (24 * NS * 132) + ((size_t)(h0 + g) * NS + s) * 132;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt)
            *((device float2*)(po + 4 + 32 * (dt / 4) + 8 * (fn / 2) + 2 * (dt % 4))) = O[dt];
        if (fn == 0) { po[0] = m; po[1] = l; }
    }
"""


def _tq_interior(src):
    """Split the key loop: interior blocks (all 32 keys visible to every row, no rel bias, inside the
    split) take a copy with the causal mask, rel bias and index clamps removed; the same values."""
    LOOP, END = "    for (int b = a0; b < a1; b += 32) {\n", "    }\n    if (qv) {\n"
    i0, i1 = src.index(LOOP) + len(LOOP), src.index(END)
    body = fb = src[i0:i1]
    for a, b in [("(size_t)min(b + kt * 8 + fn + e, a1 - 1)", "(size_t)(b + kt * 8 + fn + e)"),
                 ("""                float v = -1e30f;
                if (p <= lim && p < a1) {
                    v = C[kt].thread_elements()[e] * ksb[p];
                    const int dd = pos + t - p;
                    if (dd < 1024) v += rbrow[dd];
                }
""", "                const float v = C[kt].thread_elements()[e] * ksb[p];\n"),
                 ("const float pe = (p <= lim && p < a1) ? metal::fast::exp(S[kt][e] - mn) : 0.f;",
                  "const float pe = metal::fast::exp(S[kt][e] - mn);"),
                 ("(size_t)min(b + kt * 8 + fm, a1 - 1)", "(size_t)(b + kt * 8 + fm)"),
                 ("vsb[min(b + kt * 8 + fn, a1 - 1)], s1 = vsb[min(b + kt * 8 + fn + 1, a1 - 1)]",
                  "vsb[b + kt * 8 + fn], s1 = vsb[b + kt * 8 + fn + 1]")]:
        assert fb.count(a) == 1, a
        fb = fb.replace(a, b)
    loops = ("    // interior blocks end where the rel bias (dd < 1024 for row 0) or the split's end begins\n"
             "    const int bi = a0 + max(0, min(a1, pos - 1023) - a0) / 32 * 32;\n"
             "    for (int b = a0; b < bi; b += 32) {\n" + fb + "    }\n"
             "    for (int b = bi; b < a1; b += 32) {\n" + body)
    return src[:src.index(LOOP)] + loops + src[i1:]


ATTN_TQ_SRC = _tq_interior(ATTN_TQ_SRC)


def tq_splits(n, tt):
    """Key splits for attention_tq (M1 Max sweep at 2.5k / 16k / 64k, HARDWARE.md)."""
    kps = 128 if n <= 8192 else 256
    return max(1, min(128, -(-n // kps)))


def attention_tq(q, r, proj, rel_proj, kc, vc, ks, vs, ctl, cap, n, tt, ns=None):
    """attention_t for the k8v8 global cache (vb 8) with all TT rows per threadgroup (ATTN_TQ_SRC)."""
    ns = ns or tq_splits(n, tt)
    qt = -(-3 * tt // 8)
    rb = rel_bias_t(r, rel_proj, tt)
    k1 = tkernel("ink_attn_tq", ["q", "rb", "kc", "vc", "ks", "vs", "posv_T"], ["part"], ATTN_TQ_SRC)
    part = k1(inputs=[q, rb, kc, vc, ks, vs, ctl], template=[("CAP", cap), ("TT", tt)],
              grid=(ns * qt * 32, 8, 1), threadgroup=(qt * 32, 1, 1),
              output_shapes=[(tt * 24 * ns * 132,)], output_dtypes=[mx.float32])[0]
    return _attn_combine(part, proj, ns, tt, ctl)


# qmv_mma2 shapes per projection (nsg, RT, KS, GU): tools sweep at T 2-8 (M1 Max, HARDWARE.md)
QKV_CFG = dict(nsg=8, RT=2, KS=8, GU=1)
O_CFG = dict(nsg=4, RT=2, KS=4, GU=1)
HEAD_CFG = dict(nsg=4, RT=2, KS=1, GU=2)


# --------------------------------------------------------------------------------------
# Sampling. Gumbel-max over the rows of lg [TT, V]: token = argmax(lg * isc + G), G = -log(-log(u)) with u
# hashed from (seed, the row's position, token). Exact sampling from softmax(lg * isc); a position's
# noise is the same in every pass that samples it, which is fine: a row past a round's first mismatch
# is never emitted and decides nothing. One pass over the logits (8 rows: ~0.03 ms) instead of
# mx.random.categorical's bits / log / log / add / argmax over all rows (0.31 ms, + 0.08 for / T).
GSAMP_SRC = r"""
    const uint t = threadgroup_position_in_grid.y, b = threadgroup_position_in_grid.x, NB = threadgroups_per_grid.x;
    const uint tid = thread_position_in_threadgroup.x, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float bz[32];
    threadgroup uint bi[32];
    if ((int)t >= min(te[0], TT)) return;     // rows past teff: never read
    const uint per = (V + NB - 1) / NB, v0 = b * per, v1 = min((uint)V, v0 + per);
    const uint key = ink_fmix(ink_fmix(seed[0] ^ 0x9E3779B9u) ^ (uint)(pos[0] + (int)t));
    const float sc = isc[0];
    float best = -INFINITY;
    uint bidx = v0;
    for (uint v = v0 + tid; v < v1; v += NT) {
        const uint h = ink_fmix(ink_fmix(key ^ (v * 0x9E3779B1u)) + key);   // a bijection of v per row
        // 23 bits: (2^23 - 1) + 0.5 is exact in float; with 24 the top value rounds to u = 1 and the noise
        // to +inf (a uniformly random token in ~1% of 201k-token rows)
        const float u = (float(h >> 9) + 0.5f) * (1.f / 8388608.f);
        const float z = float(lg[t * V + v]) * sc - metal::precise::log(-metal::precise::log(u));
        if (z > best) { best = z; bidx = v; }
    }
    for (ushort o = 16; o; o >>= 1) {
        const float oz = simd_shuffle_xor(best, o);
        const uint oi = simd_shuffle_xor(bidx, o);
        if (oz > best || (oz == best && oi < bidx)) { best = oz; bidx = oi; }
    }
    if (lane == 0) { bz[sg] = best; bi[sg] = bidx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        best = lane < NT / 32 ? bz[lane] : -INFINITY;
        bidx = lane < NT / 32 ? bi[lane] : 0u;
        for (ushort o = 16; o; o >>= 1) {
            const float oz = simd_shuffle_xor(best, o);
            const uint oi = simd_shuffle_xor(bidx, o);
            if (oz > best || (oz == best && oi < bidx)) { best = oz; bidx = oi; }
        }
        if (lane == 0) { pz[t * NB + b] = best; pi[t * NB + b] = bidx; }
    }
"""
GSAMP_FIN_SRC = r"""
    const uint t = threadgroup_position_in_grid.y, lane = thread_index_in_simdgroup;
    if ((int)t >= min(te[0], TT)) { if (lane == 0) tok[t] = 0; return; }
    float best = lane < NB ? pz[t * NB + lane] : -INFINITY;
    uint bidx = lane < NB ? pi[t * NB + lane] : 0u;
    for (ushort o = 16; o; o >>= 1) {
        const float oz = simd_shuffle_xor(best, o);
        const uint oi = simd_shuffle_xor(bidx, o);
        if (oz > best || (oz == best && oi < bidx)) { best = oz; bidx = oi; }
    }
    if (lane == 0) tok[t] = (int)bidx;
"""
HDR_T += r"""
inline uint ink_fmix(uint h) { h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16; return h; }
"""


def gumbel_sample(lg, pos, seed, isc, te=None, nb=16):
    """One token per row of lg [T, V] (int32 [T]): a sample from softmax(lg * isc), row t at position
    pos + t (int or int32 device scalar). seed: uint32 [1]; isc: float32 [1], 1 / temperature. Rows >= te
    (int32 device scalar, or all rows) are not sampled and get 0."""
    T, V = lg.shape
    pos = mx.array([pos], mx.int32) if isinstance(pos, int) else pos.reshape(1)
    te = mx.array([T], mx.int32) if te is None else te.reshape(1)
    k1 = tkernel("ink_gsamp", ["lg", "pos", "te", "seed", "isc"], ["pz", "pi"], GSAMP_SRC)
    pz, pi = k1(inputs=[lg, pos, te, seed, isc], template=[("V", V), ("TT", T), ("NT", 1024)],
                grid=(nb * 1024, T, 1), threadgroup=(1024, 1, 1),
                output_shapes=[(T, nb), (T, nb)], output_dtypes=[mx.float32, mx.uint32])
    k2 = tkernel("ink_gsamp_fin", ["pz", "pi", "te"], ["tok"], GSAMP_FIN_SRC)
    return k2(inputs=[pz, pi, te], template=[("NB", nb), ("TT", T)], grid=(32, T, 1), threadgroup=(32, 1, 1),
              output_shapes=[(T,)], output_dtypes=[mx.int32])[0]
