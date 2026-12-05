"""Metal kernels for the Inkling 2 single-token decode path.

All activations are passed as float32 buffers holding bf16-rounded values where
the reference rounds to bf16, so the kernels never need bf16 arithmetic.
"""
import math
import mlx.core as mx

D = 2304

# shared by kern_t (HDR_T follows HEADER) and band_attn
C4H = r"""
// int8 x4 -> half4, exact: (b ^ 0x80) in the low mantissa byte of fp16 1024 is 1152 + b. Same values as
// half4(as_type<char4>(w)) at a fraction of the ALU cost (M1: conversions do not overlap the MMA,
// HARDWARE.md "T-query global attention", "Magic-number conversion"; decode: "Decode global attention kernel";
// prefill: "Fused prefill attention kernel").
inline half4 c4h(uint w) {
    const half2 lo = as_type<half2>((w & 0x00FF00FFu) ^ 0x64806480u) - half2(1152.h);
    const half2 hi = as_type<half2>(((w >> 8) & 0x00FF00FFu) ^ 0x64806480u) - half2(1152.h);
    return half4(lo.x, hi.x, lo.y, hi.y);
}
"""

HEADER = C4H + r"""
inline float bf16r(float v) { return float(bfloat16_t(v)); }
inline half2 fp4x2(uint t) {
    return as_type<half2>(((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12));
}
inline float e4m3s(uint b) {
    return float(as_type<half>(ushort(((b & 0x80u) << 8) | ((b & 0x7fu) << 7))));
}
inline half2 fp8x2(uint t) {
    return as_type<half2>(((t & 0x00800080u) << 8) | ((t & 0x007f007fu) << 7));
}
inline void load16(const device float* x, thread float* xr) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float4 v = ((const device float4*)x)[j];
        xr[4*j] = v.x; xr[4*j+1] = v.y; xr[4*j+2] = v.z; xr[4*j+3] = v.w;
    }
}
inline float dot16_fp4(uint2 w, thread const float* x) {
    float a = 0.f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        half2 v0 = fp4x2(w.x >> (4 * s));
        half2 v1 = fp4x2(w.y >> (4 * s));
        a += float(v0.x) * x[s] + float(v0.y) * x[s + 4]
           + float(v1.x) * x[8 + s] + float(v1.y) * x[12 + s];
    }
    return a;
}
// 16 e4m3 bytes in a uint4; byte j of word i is element 4i+j. Result scaled 2^-8.
inline float dot16_fp8(uint4 w, thread const float* x) {
    float a = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint t = w[i];
        half2 p = fp8x2(t), q = fp8x2(t >> 8);
        a += float(p.x) * x[4*i] + float(q.x) * x[4*i+1] + float(p.y) * x[4*i+2] + float(q.y) * x[4*i+3];
    }
    return a;
}
inline float dot16_aff4(uint2 w, thread const float* x) {
    float a = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) a += float((w.x >> (4 * j)) & 15u) * x[j];
    #pragma unroll
    for (int j = 0; j < 8; ++j) a += float((w.y >> (4 * j)) & 15u) * x[8 + j];
    return a;
}
// Same dot as dot16_aff4, for x with its odd elements pre-scaled by 1/16 (x[1] / 16, x[3] / 16...):
// (t & 0x000F000F) | 0x64006400 is half2(1024 + nibble 0, 1024 + nibble 4), and with mask 0x00F000F0
// half2(1024 + 16 * nibble 1, 1024 + 16 * nibble 5); minus 1024 is exact. 2 integer ops per 2
// weights instead of a shift, a mask and a conversion per weight: the decode projections were
// limited by this arithmetic, not by memory (HARDWARE.md). The products and their order are the
// same as dot16_aff4's (scaling by 16 is exact), so the result is bit-identical.
inline float dot16_aff4h(uint2 w, thread const float* x) {
    const half2 o = half2(1024.h, 1024.h);
    float a = 0.f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        uint t = k ? w.y : w.x;
        thread const float* xx = x + 8 * k;
        half2 p0 = as_type<half2>((t & 0x000F000Fu) | 0x64006400u) - o;
        half2 p1 = as_type<half2>((t & 0x00F000F0u) | 0x64006400u) - o;
        half2 p2 = as_type<half2>(((t >> 8) & 0x000F000Fu) | 0x64006400u) - o;
        half2 p3 = as_type<half2>(((t >> 8) & 0x00F000F0u) | 0x64006400u) - o;
        a += float(p0.x) * xx[0]; a += float(p1.x) * xx[1]; a += float(p2.x) * xx[2]; a += float(p3.x) * xx[3];
        a += float(p0.y) * xx[4]; a += float(p1.y) * xx[5]; a += float(p2.y) * xx[6]; a += float(p3.y) * xx[7];
    }
    return a;
}
inline void load16b(const device bfloat16_t* x, thread float* xr) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint4 v = ((const device uint4*)x)[j];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            xr[8*j + 2*i] = as_type<float>(v[i] << 16);
            xr[8*j + 2*i + 1] = as_type<float>(v[i] & 0xffff0000u);
        }
    }
}
inline void load16t(const threadgroup float* x, thread float* xr) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float4 v = ((const threadgroup float4*)x)[j];
        xr[4*j] = v.x; xr[4*j+1] = v.y; xr[4*j+2] = v.z; xr[4*j+3] = v.w;
    }
}
// Threadgroup-wide sum of N values per thread (all threads get the result).
template <int N>
inline void tg_sum(thread float* v, threadgroup float* sh, uint sg, uint lane, uint nsg) {
    #pragma unroll
    for (int i = 0; i < N; ++i) v[i] = simd_sum(v[i]);
    if (lane == 0) {
        #pragma unroll
        for (int i = 0; i < N; ++i) sh[sg * N + i] = v[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        float s = 0.f;
        for (uint g = 0; g < nsg; ++g) s += sh[g * N + i];
        v[i] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
inline float softcap_swiglu(float G, float U) {
    return metal::precise::tanh(G / 4.f) * 4.f * (1.f / (1.f + metal::precise::exp(-G)))
         * metal::precise::tanh(U / 25.f) * 25.f;
}
"""

_cache = {}
import os
SKIP = set(filter(None, os.environ.get("INK_SKIP", "").split(",")))


def kernel(name, inputs, outputs, source):
    if name in SKIP:
        source = "if (true) return;\n" + source
    if name not in _cache:
        _cache[name] = mx.fast.metal_kernel(
            name=name, input_names=inputs, output_names=outputs, source=source, header=HEADER
        )
    return _cache[name]


# --------------------------------------------------------------------------------------
# Attention-residual mix (+ RMSNorm), one threadgroup of 256 threads per query row (row qi uses
# query[qi] and gamma g<qi>). _MIX_ROW leaves the mixed row in mixed[] and its RMS scale in inv;
# ink_routerp reuses it. All loads of a row are issued before its first reduction (these small
# kernels are bound by memory latency, not bandwidth: HARDWARE.md, "Small decode kernels").
# outputs: mixed [NQ, D] f32, normed [NQ, D] (bf16 rounded, with gamma), pn [NQ, D] (no gamma)
_MIX_ROW = r"""
    float mixed[E], qq[E], gg[E];
    #pragma unroll
    for (int j = 0; j < E; ++j) { qq[j] = RAW ? 0.f : query[qi * D + tid + T * j]; gg[j] = float(gq[tid + T * j]); }
    if (RAW) {
        #pragma unroll
        for (int j = 0; j < E; ++j) mixed[j] = S[0][tid + T * j];
    } else {
        float v[NS][E];
        float ss[NS];
        #pragma unroll
        for (int i = 0; i < NS; ++i) {
            ss[i] = 0.f;
            #pragma unroll
            for (int j = 0; j < E; ++j) { v[i][j] = S[i][tid + T * j]; ss[i] += v[i][j] * v[i][j]; }
        }
        tg_sum<NS>(ss, sh, sg, lane, 8);
        #pragma unroll
        for (int i = 0; i < NS; ++i) {
            float inv = metal::precise::rsqrt(ss[i] / float(D) + 1e-6f);
            #pragma unroll
            for (int j = 0; j < E; ++j) v[i][j] *= inv;
        }
        float dt[NS];
        #pragma unroll
        for (int i = 0; i < NS; ++i) {
            float a = 0.f;
            #pragma unroll
            for (int j = 0; j < E; ++j) a += v[i][j] * qq[j];
            dt[i] = a;
        }
        tg_sum<NS>(dt, sh, sg, lane, 8);
        const float sc = metal::precise::rsqrt(float(D));
        float m = -1e30f;
        #pragma unroll
        for (int i = 0; i < NS; ++i) { dt[i] *= sc; m = max(m, dt[i]); }
        float tot = 0.f;
        #pragma unroll
        for (int i = 0; i < NS; ++i) { dt[i] = metal::precise::exp(dt[i] - m); tot += dt[i]; }
        #pragma unroll
        for (int j = 0; j < E; ++j) {
            float a = 0.f;
            #pragma unroll
            for (int i = 0; i < NS; ++i) a += (dt[i] / tot) * v[i][j];
            mixed[j] = a;
        }
    }
    float ms[1] = {0.f};
    #pragma unroll
    for (int j = 0; j < E; ++j) ms[0] += mixed[j] * mixed[j];
    tg_sum<1>(ms, sh, sg, lane, 8);
    float inv = metal::precise::rsqrt(ms[0] / float(D) + 1e-6f);
"""
MIX_SRC = r"""
    constexpr int T = 256, E = D / T;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    int qi = threadgroup_position_in_grid.x;
    threadgroup float sh[8 * 5];
    const device float* S[5] = {s0, s1, s2, s3, s4};
    const device bfloat16_t* gq = qi == 0 ? g0 : qi == 1 ? g1 : g2;
""" + _MIX_ROW + r"""
    #pragma unroll
    for (int j = 0; j < E; ++j) {
        int c = qi * D + tid + T * j;
        float n = mixed[j] * inv;
        mixed_out[c] = mixed[j];
        pn[c] = n;
        normed[c] = bfloat16_t(n * gg[j]);
    }
"""


def mix(states, query, gammas, nq=1, raw=False):
    ns = len(states)
    s = list(states) + [states[0]] * (5 - ns)
    g = list(gammas) + [gammas[0]] * (3 - len(gammas))
    k = kernel("ink_mix", ["s0", "s1", "s2", "s3", "s4", "query", "g0", "g1", "g2"],
               ["mixed_out", "normed", "pn"], MIX_SRC)
    return k(inputs=[*s, query, *g], template=[("D", D), ("NS", ns), ("NQ", nq), ("RAW", raw)],
             grid=(256 * nq, 1, 1), threadgroup=(256, 1, 1),
             output_shapes=[(nq, D)] * 3, output_dtypes=[mx.float32, mx.bfloat16, mx.float32])


# --------------------------------------------------------------------------------------
# Plain RMSNorm of rows with per-row gamma (after message controllers), one threadgroup per row.
NORM_SRC = r"""
    constexpr int T = 256, E = D / T;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    int q = threadgroup_position_in_grid.x;
    threadgroup float sh[8];
    const device bfloat16_t* gq = q == 0 ? g0 : q == 1 ? g1 : g2;
    float v[E], g[E], ms[1] = {0.f};
    #pragma unroll
    for (int j = 0; j < E; ++j) { v[j] = x[q * D + tid + T * j]; g[j] = float(gq[tid + T * j]); }
    #pragma unroll
    for (int j = 0; j < E; ++j) ms[0] += v[j] * v[j];
    tg_sum<1>(ms, sh, sg, lane, 8);
    float inv = metal::precise::rsqrt(ms[0] / float(D) + 1e-6f);
    #pragma unroll
    for (int j = 0; j < E; ++j) out[q * D + tid + T * j] = bfloat16_t(v[j] * inv * g[j]);
"""


def norm(x, gammas):
    nc = x.shape[0]
    g = list(gammas) + [gammas[0]] * (3 - len(gammas))
    k = kernel("ink_norm", ["x", "g0", "g1", "g2"], ["out"], NORM_SRC)
    return k(inputs=[x, *g], template=[("D", D)], grid=(256 * nc, 1, 1), threadgroup=(256, 1, 1),
             output_shapes=[(nc, D)], output_dtypes=[mx.bfloat16])[0]


# --------------------------------------------------------------------------------------
# Loop messages for a whole pass: bank = rmsnorm([a, b]); msg[l,j] = softmax(q·bank) @ bank
MSG_SRC = r"""
    constexpr int T = 256, E = D / T;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    uint row = threadgroup_position_in_grid.x;   // l*4 + j
    threadgroup float sh[24 * 4];
    float va[E], vb[E], ss[2] = {0.f, 0.f};
    #pragma unroll
    for (int j = 0; j < E; ++j) { va[j] = a[tid + T * j]; vb[j] = b[tid + T * j]; ss[0] += va[j] * va[j]; ss[1] += vb[j] * vb[j]; }
    tg_sum<2>(ss, sh, sg, lane, 8);
    float ia = metal::precise::rsqrt(ss[0] / float(D) + 1e-6f), ib = metal::precise::rsqrt(ss[1] / float(D) + 1e-6f);
    float dt[2] = {0.f, 0.f};
    #pragma unroll
    for (int j = 0; j < E; ++j) {
        va[j] *= ia; vb[j] *= ib;
        float qv = mq[row * D + tid + T * j];
        dt[0] += qv * va[j]; dt[1] += qv * vb[j];
    }
    tg_sum<2>(dt, sh, sg, lane, 8);
    const float sc = metal::precise::rsqrt(float(D));
    float s0 = dt[0] * sc, s1 = dt[1] * sc, m = max(s0, s1);
    float e0 = metal::precise::exp(s0 - m), e1 = metal::precise::exp(s1 - m), t = e0 + e1;
    float w0 = e0 / t, w1 = e1 / t;
    float mv[E], ms[1] = {0.f};
    #pragma unroll
    for (int j = 0; j < E; ++j) { mv[j] = w0 * va[j] + w1 * vb[j]; ms[0] += mv[j] * mv[j]; }
    tg_sum<1>(ms, sh, sg, lane, 8);
    float im = metal::precise::rsqrt(ms[0] / float(D) + 1e-6f);
    #pragma unroll
    for (int j = 0; j < E; ++j) { int c = tid + T * j; msg[row * D + c] = mv[j]; msgn[row * D + c] = mv[j] * im; }
"""


def messages(a, b, mq):
    rows = mq.shape[0] * mq.shape[1]
    k = kernel("ink_msg", ["a", "b", "mq"], ["msg", "msgn"], MSG_SRC)
    return k(inputs=[a, b, mq], template=[("D", D)], grid=(256 * rows, 1, 1), threadgroup=(256, 1, 1),
             output_shapes=[(rows, D)] * 2, output_dtypes=[mx.float32] * 2)


# --------------------------------------------------------------------------------------
# Controller down projection: hidden[c, r] = bf16(dot(bf16(concat(pn[part c], msgn[msg c])), down[c, r]))
# One row per threadgroup of 9 simdgroups; simdgroup s sums chunks s, s+9 (2 x 32 uint4 per row).
CTL1_SRC = r"""
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    int row = threadgroup_position_in_grid.x;
    int c = row / 64;
    int part = MLP ? 0 : min(c, NQ - 1);
    int mi = MLP ? 3 : c;
    const device float4* xa = (const device float4*)(pn + part * D);
    const device float4* xb = (const device float4*)(msgn + (MOFF + mi) * D);
    const device uint4* w = (const device uint4*)(dw + (size_t)row * (2 * D));
    constexpr int K = 2 * D / 8 / 32, SPLIT = 9, KS = K / SPLIT, B = 1;
    threadgroup float sh[SPLIT];
    float acc = 0.f;
    for (int u0 = 0; u0 < KS; u0 += B) {
        uint4 wv[B];
        float4 x0[B], x1[B];
        #pragma unroll
        for (int u = 0; u < B; ++u) {
            int i = lane + 32 * (int(sg) + SPLIT * (u0 + u));
            wv[u] = w[i];
            if (i < D / 8) { x0[u] = xa[2 * i]; x1[u] = xa[2 * i + 1]; }
            else { x0[u] = xb[2 * (i - D / 8)]; x1[u] = xb[2 * (i - D / 8) + 1]; }
        }
        #pragma unroll
        for (int u = 0; u < B; ++u) {
            float xs[8] = {x0[u].x, x0[u].y, x0[u].z, x0[u].w, x1[u].x, x1[u].y, x1[u].z, x1[u].w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint t = wv[u][j];
                acc += bf16r(xs[2 * j]) * as_type<float>(t << 16) + bf16r(xs[2 * j + 1]) * as_type<float>(t & 0xffff0000u);
            }
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) sh[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float s = 0.f;
        #pragma unroll
        for (int k = 0; k < SPLIT; ++k) s += sh[k];
        hid[row] = bf16r(s);
    }
"""

# Controller up projections + gate: 8 lanes per output, each reads one uint4 of both weight rows.
CTL2_SRC = r"""
    uint gid = thread_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    int od = gid / 8, sub = gid % 8;
    int c = od / D, d = od % D;
    int part = MLP ? 0 : min(c, NQ - 1);
    int mi = MLP ? 3 : c;
    uint4 fv = ((const device uint4*)(fw + (size_t)od * 64))[sub];
    uint4 gv = ((const device uint4*)(gw + (size_t)od * 64))[sub];
    float xv = mixed[part * D + d], mv = msg[(MOFF + mi) * D + d];
    threadgroup float hs[64];
    if (tid < 64) hs[tid] = hid[c * 64 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float fs = 0.f, gs = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float h0 = hs[8 * sub + 2 * j], h1 = hs[8 * sub + 2 * j + 1];
        fs += h0 * as_type<float>(fv[j] << 16) + h1 * as_type<float>(fv[j] & 0xffff0000u);
        gs += h0 * as_type<float>(gv[j] << 16) + h1 * as_type<float>(gv[j] & 0xffff0000u);
    }
    #pragma unroll
    for (ushort o = 1; o < 8; o <<= 1) { fs += simd_shuffle_xor(fs, o); gs += simd_shuffle_xor(gs, o); }
    if (sub == 0) out[c * D + d] = (1.f - metal::precise::tanh(fs)) * xv + metal::precise::tanh(gs) * mv;
"""


def controllers(pn, mixed, msg, msgn, moff, dw, fw, gw, nc, nq, mlp):
    t = [("D", D), ("NQ", nq), ("MLP", mlp), ("MOFF", moff)]
    k1 = kernel("ink_ctl1", ["pn", "msgn", "dw"], ["hid"], CTL1_SRC)
    hid = k1(inputs=[pn, msgn, dw], template=t, grid=(nc * 64 * 288, 1, 1), threadgroup=(288, 1, 1),
             output_shapes=[(nc * 64,)], output_dtypes=[mx.float32])[0]
    k2 = kernel("ink_ctl2", ["hid", "fw", "gw", "mixed", "msg"], ["out"], CTL2_SRC)
    return k2(inputs=[hid, fw, gw, mixed, msg], template=t, grid=(nc * D * 8, 1, 1), threadgroup=(256, 1, 1),
              output_shapes=[(nc, D)], output_dtypes=[mx.float32])[0]


# --------------------------------------------------------------------------------------
# Affine 4-bit (g64) matrix-vector product, MLX qmv_fast layout. Rows [0,B1) use x[0],
# [B1,B2) x[1], [B2,N) x[2].  EPI 0: bf16 store; 1: short-conv residual epilogue; 2: softcap.
QMV_SRC = r"""
    constexpr int NG = DIN / 64, NW = DIN / 8, NB = (DIN + 511) / 512;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    int row0 = (threadgroup_position_in_grid.x * NSG + sg) * R;
    if (row0 >= N) return;
    int xi = (NX > 1) ? ((row0 >= B2) ? 2 : (row0 >= B1) ? 1 : 0) : 0;
    const device bfloat16_t* xp = x + xi * DIN;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int b = 0; b < NB; ++b) {
        int col = b * 512 + lane * 16;
        if (col < DIN) {
            float xr[16];
            load16b(xp + col, xr);
            float xs = 0.f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) xs += xr[j];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                int row = min(row0 + r, N - 1);
                uint2 wv = ((const device uint2*)(w + (size_t)row * NW))[col / 16];
                float s = float(scales[(size_t)row * NG + col / 64]);
                float bb = float(biases[(size_t)row * NG + col / 64]);
                acc[r] += s * dot16_aff4(wv, xr) + bb * xs;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = simd_sum(acc[r]);
        int row = row0 + r;
        if (lane == 0 && row < N) {
            if (EPI == 0) {
                out[row] = bf16r(v);
            } else if (EPI == 2) {
                out[row] = metal::precise::tanh(v / 30.f) * 30.f;
            } else {
                // attn_sconv: conv over [s0, s1, s2, a] then residual (fp32 output)
                float a = bf16r(v);
                device float* st = const_cast<device float*>(cst);
                float t0 = st[row], t1 = st[N + row], t2 = st[2 * N + row];
                float val = 0.f;
                val = val + t0 * float(cw[row * 4 + 0]);
                val = val + t1 * float(cw[row * 4 + 1]);
                val = val + t2 * float(cw[row * 4 + 2]);
                val = val + a * float(cw[row * 4 + 3]);
                float res = bf16r((val + a) / 2.236068f);
                if (HAS_RES) res += resid[row];
                out[row] = res;
                st[row] = t1; st[N + row] = t2; st[2 * N + row] = a;
            }
        }
    }
"""


# Like QMV_SRC but LPR lanes per row (16: a 2304-wide row is 9 passes of 256 with no idle lanes);
# a simdgroup handles (32 / LPR) * R rows: row = row0 + (32 / LPR) * r + sub.
QMV_H_SRC = r"""
    constexpr int NG = DIN / 64, NW = DIN / 8, RPS = 32 / LPR, STEP = LPR * 16, NB = (DIN + STEP - 1) / STEP;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    uint sub = lane / LPR, j = lane % LPR;
    int row0 = (threadgroup_position_in_grid.x * NSG + sg) * R * RPS;
    if (row0 >= N) return;
    int xi = (NX > 1) ? ((row0 >= B2) ? 2 : (row0 >= B1) ? 1 : 0) : 0;
    const device bfloat16_t* xp = x + xi * DIN;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int b = 0; b < NB; ++b) {
        int col = b * STEP + j * 16;
        if (DIN % STEP == 0 || col < DIN) {
            float xr[16];
            load16b(xp + col, xr);
            float xs = 0.f;
            #pragma unroll
            for (int q = 0; q < 16; ++q) xs += xr[q];
            #pragma unroll
            for (int q = 1; q < 16; q += 2) xr[q] *= 0.0625f;  // for dot16_aff4h
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                int row = min(row0 + RPS * r + (int)sub, N - 1);
                uint2 wv = ((const device uint2*)(w + (size_t)row * NW))[col / 16];
                float s = float(scales[(size_t)row * NG + col / 64]);
                float bb = float(biases[(size_t)row * NG + col / 64]);
                acc[r] += s * dot16_aff4h(wv, xr) + bb * xs;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
        #pragma unroll
        for (int o = LPR / 2; o > 0; o >>= 1) v += simd_shuffle_xor(v, (ushort)o);
        int row = row0 + RPS * r + (int)sub;
        if (j == 0 && row < N) {
            if (EPI == 0) {
                out[row] = bf16r(v);
            } else if (EPI == 2) {
                out[row] = metal::precise::tanh(v / 30.f) * 30.f;
            } else {
                float a = bf16r(v);
                device float* st = const_cast<device float*>(cst);
                float t0 = st[row], t1 = st[N + row], t2 = st[2 * N + row];
                float val = 0.f;
                val = val + t0 * float(cw[row * 4 + 0]);
                val = val + t1 * float(cw[row * 4 + 1]);
                val = val + t2 * float(cw[row * 4 + 2]);
                val = val + a * float(cw[row * 4 + 3]);
                float res = bf16r((val + a) / 2.236068f);
                if (HAS_RES) res += resid[row];
                out[row] = res;
                st[row] = t1; st[N + row] = t2; st[2 * N + row] = a;
            }
        }
    }
"""


_DUMMY = []
QMV_OLD = bool(os.environ.get("INK_QMV_OLD"))
# exploration override, e.g. INK_QMV_CFG="o=16,2,4;qkv=16,2,2" (lanes per row, simdgroups, R)
QMV_CFG = {k: tuple(int(t) for t in v.split(",")) for k, v in
           (kv.split("=") for kv in filter(None, os.environ.get("INK_QMV_CFG", "").split(";")))}


def _dummy():
    if not _DUMMY:
        _DUMMY.append(mx.zeros((3 * D,), mx.float32))
    return _DUMMY[0]


def qmv(x, w, scales, biases, nx=1, b1=0, b2=0, epi=0, cst=None, cw=None, resid=None, nsg=2, R=4, lpr=None):
    N, NW = w.shape
    din = NW * 8
    has_res = resid is not None
    dummy = _dummy()
    tmpl = []
    if lpr is None and not QMV_OLD:
        kind = "head" if epi == 2 else "o" if epi == 1 else "qkv"
        if kind in QMV_CFG:
            lpr, nsg, R = QMV_CFG[kind]
        elif din % 512:  # 2304-wide rows (qkv, lm_head): 16 lanes per row, no idle lanes
            lpr, nsg, R = 16, 2, (4 if N > 65536 else 2)
        else:  # o_proj (3072): full simdgroup per row, 4 rows per threadgroup
            lpr, nsg, R = 32, 4, 1
    if lpr is None:
        k = kernel("ink_qmv", ["x", "w", "scales", "biases", "cst", "cw", "resid"], ["out"], QMV_SRC)
        rows = nsg * R
    else:
        k = kernel("ink_qmv_h", ["x", "w", "scales", "biases", "cst", "cw", "resid"], ["out"], QMV_H_SRC)
        rows = nsg * R * (32 // lpr)
        tmpl = [("LPR", lpr)]
    tgs = (N + rows - 1) // rows
    return k(inputs=[x, w, scales, biases, cst if cst is not None else dummy,
                     cw if cw is not None else mx.zeros((4,), mx.bfloat16), resid if has_res else dummy],
             template=[("DIN", din), ("N", N), ("NX", nx), ("B1", b1), ("B2", b2), ("EPI", epi),
                       ("HAS_RES", has_res), ("NSG", nsg), ("R", R)] + tmpl,
             grid=(tgs * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
             output_shapes=[(N,)], output_dtypes=[mx.float32])[0]


# --------------------------------------------------------------------------------------
# Head preparation: k/v short-conv (static or dynamic), clip/norm, KV-cache write, q/r clip.
# slots: [0,24) q heads, [24,32) k heads, [32,40) v heads, [40,64) r heads. One simdgroup each.
PREP_SRC = r"""
    uint lane = thread_index_in_simdgroup;
    int s = threadgroup_position_in_grid.x;
    int pos = posv[0];
    float tau = 1.f;
    if (GLOBAL) tau = 1.f + 0.1f * metal::precise::log(max(float(pos + 1) / 8192.f, 1.f));
    if (s < 24) {
        int h = s;
        float xs[4], ss = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int c = h * 128 + lane * 4 + i;
            xs[i] = proj[c] * float(q_scale[c]);
            ss += xs[i] * xs[i];
        }
        ss = simd_sum(ss);
        float f = 22.627416997969522f / (metal::precise::sqrt(ss) + 1e-6f);
        f = f > 1.f ? 1.f : f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = bf16r(xs[i] * f);
            if (GLOBAL) v = bf16r(v * tau);
            qo[h * 128 + lane * 4 + i] = v;
        }
    } else if (s < 40) {
        bool isv = s >= 32;
        int h = s - (isv ? 32 : 24);
        int off = isv ? V_OFF : K_OFF;
        device float* st = const_cast<device float*>(isv ? vst : kst);
        const device bfloat16_t* cwp = isv ? vcw : kcw;
        float y[4], ss = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int c = h * 128 + lane * 4 + i;
            float xin = proj[off + c];
            float t0 = st[c], t1 = st[1024 + c], t2 = st[2048 + c];
            float o;
            if (GLOBAL) {
                int woff = isv ? VW_OFF : KW_OFF;
                float w0 = float(cwp[0 * 1024 + c]) + proj[woff + h * 4 + 0];
                float w1 = float(cwp[1 * 1024 + c]) + proj[woff + h * 4 + 1];
                float w2 = float(cwp[2 * 1024 + c]) + proj[woff + h * 4 + 2];
                float w3 = float(cwp[3 * 1024 + c]) + proj[woff + h * 4 + 3];
                float acc = 0.f;
                acc = acc + xin * w0;
                acc = acc + t2 * w1;
                acc = acc + t1 * w2;
                acc = acc + t0 * w3;
                o = bf16r((acc + xin) / 3.f);
            } else {
                float acc = 0.f;
                acc = acc + t0 * float(cwp[c * 4 + 0]);
                acc = acc + t1 * float(cwp[c * 4 + 1]);
                acc = acc + t2 * float(cwp[c * 4 + 2]);
                acc = acc + xin * float(cwp[c * 4 + 3]);
                o = bf16r((acc + xin) / 2.236068f);
            }
            st[c] = t1; st[1024 + c] = t2; st[2048 + c] = xin;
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
        int slot = GLOBAL ? pos : (pos % CAP);
        device bfloat16_t* cache = const_cast<device bfloat16_t*>(isv ? vc : kc);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            cache[((size_t)h * CAP + slot) * 128 + lane * 4 + i] = bfloat16_t(y[i] * f);
    } else {
        int h = s - 40;
        if (lane >= 16) return;
        float ss = 0.f, own = 0.f;
        for (int i = 0; i < 16; ++i) {
            float v = proj[3072 + h * 16 + i] * float(rel_scale[h * 16 + i]);
            ss += v * v;
            if (i == (int)lane) own = v;
        }
        float f = 8.f / (metal::precise::sqrt(ss) + 1e-6f);
        f = f > 1.f ? 1.f : f;
        float v = bf16r(own * f);
        if (GLOBAL) v = bf16r(v * tau);
        ro[h * 16 + lane] = v;
    }
"""


def prep(proj, pos, q_scale, rel_scale, kcw, vcw, kst, vst, kc, vc, glob, cap, offs):
    k = kernel("ink_prep", ["proj", "posv", "q_scale", "rel_scale", "kcw", "vcw", "kst", "vst", "kc", "vc"],
               ["qo", "ro"], PREP_SRC)
    return k(inputs=[proj, pos, q_scale, rel_scale, kcw, vcw, kst, vst, kc, vc],
             template=[("GLOBAL", glob), ("CAP", cap), ("K_OFF", offs["k"]), ("V_OFF", offs["v"]),
                       ("KW_OFF", offs.get("kw", 0)), ("VW_OFF", offs.get("vw", 0))],
             grid=(64 * 32, 1, 1), threadgroup=(32, 1, 1),
             output_shapes=[(24 * 128,), (24 * 16,)], output_dtypes=[mx.float32] * 2)


# --------------------------------------------------------------------------------------
# Decode attention: one threadgroup per query head, NSG simdgroups split the keys.
ATTN_SRC = r"""
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    uint tid = thread_position_in_threadgroup.x;
    int h = threadgroup_position_in_grid.x;
    int kvh = h / 3;
    int pos = posv[0];
    int p0 = GLOBAL ? 0 : max(0, pos - (WIN - 1));
    int n = pos - p0 + 1;
    threadgroup float bias[1024];
    threadgroup float sm[NSG], sl[NSG];
    threadgroup float sacc[NSG * 128];
    {
        float rr[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) rr[i] = r[h * 16 + i];
        int nb = min(n, 1024);
        for (int d = tid; d < nb; d += NSG * 32) {
            float a = 0.f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) a += rr[i] * float(rel_proj[i * 1024 + d]);
            bias[d] = bf16r(a);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = 0.08838834764831845f;
    float qv[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = scale * q[h * 128 + lane * 4 + i];
    float m = -1e30f, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    const device bfloat16_t* kb = kc + (size_t)kvh * CAP * 128 + lane * 4;
    const device bfloat16_t* vb = vc + (size_t)kvh * CAP * 128 + lane * 4;
    for (int p = p0 + sg; p <= pos; p += NSG) {
        int slot = GLOBAL ? p : (p % CAP);
        const device bfloat16_t* kp = kb + (size_t)slot * 128;
        float sdot = qv[0] * float(kp[0]) + qv[1] * float(kp[1]) + qv[2] * float(kp[2]) + qv[3] * float(kp[3]);
        sdot = simd_sum(sdot);
        int d = pos - p;
        sdot += (d < 1024) ? bias[d] : 0.f;
        float mn = max(m, sdot);
        float f = metal::fast::exp(m - mn), e = metal::fast::exp(sdot - mn);
        l = l * f + e;
        const device bfloat16_t* vp = vb + (size_t)slot * 128;
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = acc[i] * f + e * float(vp[i]);
        m = mn;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sacc[sg * 128 + lane * 4 + i] = acc[i];
    if (lane == 0) { sm[sg] = m; sl[sg] = l; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) {
        float sink = proj[SINK_OFF + h];
        float M = sink;
        for (int g = 0; g < NSG; ++g) M = max(M, sm[g]);
        float L = metal::fast::exp(sink - M), O = 0.f;
        for (int g = 0; g < NSG; ++g) {
            float f = metal::fast::exp(sm[g] - M);
            L += sl[g] * f;
            O += sacc[g * 128 + tid] * f;
        }
        float o = bf16r(O / L);
        float gt = proj[GATE_OFF + h * 128 + tid];
        out[h * 128 + tid] = bfloat16_t(o * (1.f / (1.f + metal::precise::exp(-gt))));
    }
"""


def attention(q, r, proj, rel_proj, kc, vc, pos, glob, cap, nsg=16):
    k = kernel("ink_attn", ["q", "r", "proj", "rel_proj", "kc", "vc", "posv"], ["out"], ATTN_SRC)
    return k(inputs=[q, r, proj, rel_proj, kc, vc, pos],
             template=[("GLOBAL", glob), ("CAP", cap), ("WIN", 1024), ("NSG", nsg),
                       ("SINK_OFF", 6528), ("GATE_OFF", 3456)],
             grid=(24 * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
             output_shapes=[(24 * 128,)], output_dtypes=[mx.bfloat16])[0]


# --------------------------------------------------------------------------------------
# Router logits: score[e] = sigmoid(x · W[e])   (x fp32, W bf16)
ROUTER_SRC = r"""
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    uint tid = thread_position_in_threadgroup.x;
    int row = threadgroup_position_in_grid.x * 4 + sg;
    const device bfloat16_t* wr = w + (size_t)row * D;
    float acc = 0.f;
    for (int i = lane * 4; i < D; i += 128) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc += x[i + j] * float(wr[i + j]);
    }
    acc = simd_sum(acc);
    device atomic_uint* sc = (device atomic_uint*)const_cast<device int*>(scratch);
    device atomic_uint* cnt = sc + 128;
    if (lane == 0) atomic_store_explicit(sc + row, as_type<uint>(1.f / (1.f + metal::precise::exp(-acc))), memory_order_relaxed);
    // Release the scores before counting this threadgroup, acquire them in the last one. Without the
    // device-scope fences the last threadgroup sometimes read a stale score (the previous layer's) for
    // an expert: ~1 step in 100-250 routed differently and decode wasn't deterministic (HARDWARE.md).
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint last;
    if (tid == 0) last = atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed) == NTG - 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!last || sg != 0) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    float scv[4], key[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        scv[j] = as_type<float>(atomic_load_explicit(sc + lane * 4 + j, memory_order_relaxed));
        key[j] = scv[j] + ebias[lane * 4 + j];
    }
    float tot = 0.f, mys = 0.f; int mye = 0;
    for (int t = 0; t < 8; ++t) {
        float lm = key[0]; int li = 0;
        #pragma unroll
        for (int j = 1; j < 4; ++j) if (key[j] > lm) { lm = key[j]; li = j; }
        float gm = simd_max(lm);
        int win = simd_min((lm == gm) ? int(lane) * 4 + li : 100000);
        bool own = int(lane) == win / 4;
        int wj = win % 4;
        float ws = simd_sum(own ? scv[wj] : 0.f);
        if (own) key[wj] = -1e30f;
        tot += ws;
        if ((int)lane == t) { mye = win; mys = ws; }
    }
    if (lane < 8) { sel[lane] = mye; rw[lane] = mys / (tot + 1e-20f) * 8.f; }
    if (lane == 0) atomic_store_explicit(cnt, 0u, memory_order_relaxed);
"""


def router(x, w, ebias, scratch):
    E = w.shape[0]
    k = kernel("ink_router", ["x", "w", "ebias", "scratch"], ["sel", "rw"], ROUTER_SRC)
    return k(inputs=[x, w, ebias, scratch], template=[("D", D), ("NTG", E // 4)], grid=(E // 4 * 128, 1, 1),
             threadgroup=(128, 1, 1), output_shapes=[(8,), (8,)], output_dtypes=[mx.int32, mx.float32])


# --------------------------------------------------------------------------------------
TOPK = r"""
    int e = sel[k];
"""

GU_NVFP4_SRC = r"""
    constexpr int NG = D / 16, NB = (NG + 31) / 32;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint k = threadgroup_position_in_grid.y;
""" + TOPK + r"""
    int row0 = (threadgroup_position_in_grid.x * NSG + sg) * R;
    const device uint2* Wg = (const device uint2*)gw + ((size_t)e * I + row0) * NG;
    const device uint2* Wu = (const device uint2*)uw + ((size_t)e * I + row0) * NG;
    const device uchar* Sg = gs + ((size_t)e * I + row0) * NG;
    const device uchar* Su = us + ((size_t)e * I + row0) * NG;
    float ag[R], au[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) { ag[r] = 0.f; au[r] = 0.f; }
    float xr[16];
    for (int b = 0; b < NB; ++b) {
        int g = b * 32 + lane;
        if (g < NG) {
            load16b(x + g * 16, xr);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                ag[r] += e4m3s(Sg[r * NG + g]) * dot16_fp4(Wg[r * NG + g], xr);
                au[r] += e4m3s(Su[r * NG + g]) * dot16_fp4(Wu[r * NG + g], xr);
            }
        }
    }
    const float K22 = 4194304.0f;
    float gsc = gg[e] * K22, usc = ug[e] * K22;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float G = simd_sum(ag[r]), U = simd_sum(au[r]);
        if (lane == 0) h[k * I + row0 + r] = bfloat16_t(softcap_swiglu(bf16r(G * gsc), bf16r(U * usc)));
    }
"""

GU_MXFP8_SRC = r"""
    constexpr int NU = D / 4, NB = (D + 511) / 512;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint k = threadgroup_position_in_grid.y;
""" + TOPK + r"""
    int row0 = (threadgroup_position_in_grid.x * NSG + sg) * R;
    const device uint* Wg = gw + ((size_t)e * I + row0) * NU;
    const device uint* Wu = uw + ((size_t)e * I + row0) * NU;
    const device uchar* Sg = gs + ((size_t)e * I + row0) * (D / 32);
    const device uchar* Su = us + ((size_t)e * I + row0) * (D / 32);
    float ag[R], au[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) { ag[r] = 0.f; au[r] = 0.f; }
    float xr[16];
    for (int b = 0; b < NB; ++b) {
        int col = b * 512 + lane * 16;
        if (col < D) {
            load16b(x + col, xr);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                uint4 wg4 = *((const device uint4*)(Wg + r * NU + col / 4));
                uint4 wu4 = *((const device uint4*)(Wu + r * NU + col / 4));
                ag[r] += exp2(float(Sg[r * (D / 32) + col / 32]) - 119.f) * dot16_fp8(wg4, xr);
                au[r] += exp2(float(Su[r * (D / 32) + col / 32]) - 119.f) * dot16_fp8(wu4, xr);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float G = simd_sum(ag[r]), U = simd_sum(au[r]);
        if (lane == 0) h[k * I + row0 + r] = bfloat16_t(softcap_swiglu(bf16r(G), bf16r(U)));
    }
"""

# Half a simdgroup per row (16 lanes x 9 iterations, no idle lanes); 2R rows per simdgroup.
GU_NVFP4_H16 = r"""
    constexpr int NG = D / 16, NI = NG / 16;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint k = threadgroup_position_in_grid.y;
    uint half_ = lane >> 4, j = lane & 15;
""" + TOPK + r"""
    int row0 = (threadgroup_position_in_grid.x * NSG + sg) * 2 * R;
    const device uint2* Wg = (const device uint2*)gw + ((size_t)e * I + row0 + half_) * NG + j;
    const device uint2* Wu = (const device uint2*)uw + ((size_t)e * I + row0 + half_) * NG + j;
    const device uchar* Sg = gs + ((size_t)e * I + row0 + half_) * NG + j;
    const device uchar* Su = us + ((size_t)e * I + row0 + half_) * NG + j;
    float ag[R], au[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) { ag[r] = 0.f; au[r] = 0.f; }
    float xr[16];
    for (int i = 0; i < NI; ++i) {
        int g = i * 16;
        load16b(x + (g + j) * 16, xr);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            ag[r] += e4m3s(Sg[2 * r * NG + g]) * dot16_fp4(Wg[2 * r * NG + g], xr);
            au[r] += e4m3s(Su[2 * r * NG + g]) * dot16_fp4(Wu[2 * r * NG + g], xr);
        }
    }
    const float K22 = 4194304.0f;
    float gsc = gg[e] * K22, usc = ug[e] * K22;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float G = ag[r], U = au[r];
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) { G += simd_shuffle_xor(G, o); U += simd_shuffle_xor(U, o); }
        if (j == 0) h[k * I + row0 + 2 * r + half_] = bfloat16_t(softcap_swiglu(bf16r(G * gsc), bf16r(U * usc)));
    }
"""

GU_MXFP8_H16 = r"""
    constexpr int NU = D / 4, NI = D / 256;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint k = threadgroup_position_in_grid.y;
    uint half_ = lane >> 4, j = lane & 15;
""" + TOPK + r"""
    int row0 = (threadgroup_position_in_grid.x * NSG + sg) * 2 * R;
    const device uint* Wg = gw + ((size_t)e * I + row0 + half_) * NU;
    const device uint* Wu = uw + ((size_t)e * I + row0 + half_) * NU;
    const device uchar* Sg = gs + ((size_t)e * I + row0 + half_) * (D / 32);
    const device uchar* Su = us + ((size_t)e * I + row0 + half_) * (D / 32);
    float ag[R], au[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) { ag[r] = 0.f; au[r] = 0.f; }
    float xr[16];
    for (int i = 0; i < NI; ++i) {
        int col = i * 256 + j * 16;
        load16b(x + col, xr);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            uint4 wg4 = *((const device uint4*)(Wg + 2 * r * NU + col / 4));
            uint4 wu4 = *((const device uint4*)(Wu + 2 * r * NU + col / 4));
            ag[r] += exp2(float(Sg[2 * r * (D / 32) + col / 32]) - 119.f) * dot16_fp8(wg4, xr);
            au[r] += exp2(float(Su[2 * r * (D / 32) + col / 32]) - 119.f) * dot16_fp8(wu4, xr);
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float G = ag[r], U = au[r];
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) { G += simd_shuffle_xor(G, o); U += simd_shuffle_xor(U, o); }
        if (j == 0) h[k * I + row0 + 2 * r + half_] = bfloat16_t(softcap_swiglu(bf16r(G), bf16r(U)));
    }
"""

# Down kernels: S simdgroups share the same R rows and split each row's K * (I / 16) work items
# (more loads in flight per row without re-reading h per row); NSG / S row groups per threadgroup.
DN_PRO = r"""
    constexpr int NBS = (NB + S - 1) / S;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint s = sg % S, rg = sg / S;
    int row0 = (threadgroup_position_in_grid.x * (NSG / S) + rg) * R;
    int b0 = s * NBS, b1 = min(NB, b0 + NBS);
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    float xr[16];
"""

DN_EPI = r"""
    threadgroup float red[NSG][R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = simd_sum(acc[r]);
        if (lane == 0) red[sg][r] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s != 0) return;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = 0.f;
        for (int q = 0; q < S; ++q) v += red[rg * S + q][r];
        int row = row0 + r;
        if (lane == 0) {
            // combine (bf16) -> mlp_sconv -> + residual -> bf16
            float a = bf16r(v);
            device float* st = const_cast<device float*>(cst);
            float t0 = st[row], t1 = st[D + row], t2 = st[2 * D + row];
            float val = 0.f;
            val = val + t0 * float(cw[row * 4 + 0]);
            val = val + t1 * float(cw[row * 4 + 1]);
            val = val + t2 * float(cw[row * 4 + 2]);
            val = val + a * float(cw[row * 4 + 3]);
            out[row] = bf16r(bf16r((val + a) / 2.236068f) + resid[row]);
            st[row] = t1; st[D + row] = t2; st[2 * D + row] = a;
        }
    }
"""

DN_NVFP4_SRC = r"""
    constexpr int NG = I / 16, ITEMS = K * NG, NB = (ITEMS + 31) / 32;
""" + DN_PRO + r"""
    const float K22 = 4194304.0f;
    for (int b = b0; b < b1; ++b) {
        int it = b * 32 + lane;
        if (it < ITEMS) {
            int kk = it / NG, g = it - kk * NG;
            int e = sel[kk];
            load16b(h + kk * I + g * 16, xr);
            float f = rw[kk] * dg[e] * K22;
            size_t o = ((size_t)e * D + row0) * NG + g;
            #pragma unroll
            for (int r = 0; r < R; ++r)
                acc[r] += f * e4m3s(ds[o + r * NG]) * dot16_fp4(((const device uint2*)dw)[o + r * NG], xr);
        }
    }
""" + DN_EPI

DN_MXFP8_SRC = r"""
    constexpr int NU = I / 4, NS = I / 32, CH = I / 16, ITEMS = K * CH, NB = (ITEMS + 31) / 32;
""" + DN_PRO + r"""
    for (int b = b0; b < b1; ++b) {
        int it = b * 32 + lane;
        if (it < ITEMS) {
            int kk = it / CH, c = it - kk * CH;     // chunk of 16 inputs
            int e = sel[kk];
            load16b(h + kk * I + c * 16, xr);
            float f = rw[kk];
            size_t ro = (size_t)e * D + row0;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                uint4 w4 = *((const device uint4*)(dw + (ro + r) * NU + c * 4));
                acc[r] += f * exp2(float(ds[(ro + r) * NS + c / 2]) - 119.f) * dot16_fp8(w4, xr);
            }
        }
    }
""" + DN_EPI


GU_CFG = {"nvfp4": (4, 2), "mxfp8": (8, 1)}  # (simdgroups per threadgroup, R) for the h16 kernels
# down: (simdgroups per threadgroup, rows per simdgroup R, simdgroups splitting each row's items S)
DN_CFG = {"nvfp4": (9, 4, 3), "mxfp8": (2, 4, 1)}


def experts(x, sel, rw, sw, cst, cw, resid, mode, nsg=None, R=None, dn_cfg=None, h16=not os.environ.get("INK_GU_OLD")):
    """Fused MoE: top-k + gate/up/act, then down + combine + mlp_sconv + residual -> new x."""
    g, u, d = sw.gate_proj, sw.up_proj, sw.down_proj
    E, I, _ = g.weight.shape
    K = 8
    if nsg is None:
        nsg, R = GU_CFG[mode] if h16 else (8, 2)
    sfx = "_h16" if h16 else ""
    if mode == "nvfp4":
        kg = kernel("ink_gu_nvfp4" + sfx, ["x", "sel", "gw", "gs", "gg", "uw", "us", "ug"],
                    ["h"], GU_NVFP4_H16 if h16 else GU_NVFP4_SRC)
        ins = [x, sel, g.weight, g.scales, g.weight_scale_2, u.weight, u.scales, u.weight_scale_2]
    else:
        kg = kernel("ink_gu_mxfp8" + sfx, ["x", "sel", "gw", "gs", "uw", "us"], ["h"],
                    GU_MXFP8_H16 if h16 else GU_MXFP8_SRC)
        ins = [x, sel, g.weight, g.scales, u.weight, u.scales]
    rows = nsg * R * (2 if h16 else 1)
    h = kg(inputs=ins, template=[("D", D), ("I", I), ("NSG", nsg), ("R", R)],
                    grid=(I // rows * nsg * 32, K, 1), threadgroup=(nsg * 32, 1, 1),
                    output_shapes=[(K, I)], output_dtypes=[mx.bfloat16])[0]
    if mode == "nvfp4":
        kd = kernel("ink_dn_nvfp4", ["h", "sel", "rw", "dw", "ds", "dg", "cst", "cw", "resid"], ["out"], DN_NVFP4_SRC)
        ins = [h, sel, rw, d.weight, d.scales, d.weight_scale_2, cst, cw, resid]
    else:
        kd = kernel("ink_dn_mxfp8", ["h", "sel", "rw", "dw", "ds", "cst", "cw", "resid"], ["out"], DN_MXFP8_SRC)
        ins = [h, sel, rw, d.weight, d.scales, cst, cw, resid]
    nsg, R, S = dn_cfg or DN_CFG[mode]
    return kd(inputs=ins, template=[("D", D), ("I", I), ("K", K), ("NSG", nsg), ("R", R), ("S", S)],
              grid=(D // (nsg // S * R) * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
              output_shapes=[(D,)], output_dtypes=[mx.float32])[0]


# --------------------------------------------------------------------------------------
# Embedding lookup (affine 4-bit g64) + embed RMSNorm (bf16 semantics)
EMB_SRC = r"""
    constexpr int T = 256, E = D / T;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    threadgroup float sh[24];
    int t = tok[0];
    float v[E], ss[1] = {0.f};
    #pragma unroll
    for (int j = 0; j < E; ++j) {
        int c = tid + T * j;
        uint word = w[(size_t)t * (D / 8) + c / 8];
        float q = float((word >> (4 * (c % 8))) & 15u);
        float s = float(scales[(size_t)t * (D / 64) + c / 64]), b = float(biases[(size_t)t * (D / 64) + c / 64]);
        v[j] = bf16r(bf16r(s * q) + b);
        ss[0] += v[j] * v[j];
    }
    tg_sum<1>(ss, sh, sg, lane, 8);
    float inv = metal::precise::rsqrt(ss[0] / float(D) + 1e-6f);
    #pragma unroll
    for (int j = 0; j < E; ++j) { int c = tid + T * j; out[c] = bf16r(bf16r(v[j] * inv) * float(gamma[c])); }
"""


def embed(tok, w, scales, biases, gamma):
    k = kernel("ink_embed", ["tok", "w", "scales", "biases", "gamma"], ["out"], EMB_SRC)
    return k(inputs=[tok, w, scales, biases, gamma], template=[("D", D)], grid=(256, 1, 1),
             threadgroup=(256, 1, 1), output_shapes=[(D,)], output_dtypes=[mx.float32])[0]


# --------------------------------------------------------------------------------------
# Prologue shared by row kernels: build the normalized bf16 input row in threadgroup memory.
#   MODE 1: attention-residual mix over NS states with query row qv, RMSNorm, gamma
#   MODE 2: RMSNorm of row S[0], gamma
PROLOGUE = r"""
    {
        constexpr int NSG_ = TT / 32;
        float inv_m;
        if (MODE == 2) {
            float ss[1] = {0.f};
            for (int c = tid; c < D; c += TT) { float v = S[0][c]; xs[c] = v; ss[0] += v * v; }
            tg_sum<1>(ss, sh, sg, lane, NSG_);
            inv_m = metal::precise::rsqrt(ss[0] / float(D) + 1e-6f);
        } else {
            float r[2 * NS];
            #pragma unroll
            for (int i = 0; i < 2 * NS; ++i) r[i] = 0.f;
            for (int c = tid; c < D; c += TT) {
                float qc = qv[c];
                #pragma unroll
                for (int i = 0; i < NS; ++i) { float v = S[i][c]; r[i] += v * v; r[NS + i] += v * qc; }
            }
            tg_sum<2 * NS>(r, sh, sg, lane, NSG_);
            float cw_[NS], m = -1e30f, tot = 0.f;
            const float sc = metal::precise::rsqrt(float(D));
            #pragma unroll
            for (int i = 0; i < NS; ++i) {
                float iv = metal::precise::rsqrt(r[i] / float(D) + 1e-6f);
                r[i] = iv;
                cw_[i] = r[NS + i] * iv * sc;
                m = max(m, cw_[i]);
            }
            #pragma unroll
            for (int i = 0; i < NS; ++i) { cw_[i] = metal::precise::exp(cw_[i] - m); tot += cw_[i]; }
            #pragma unroll
            for (int i = 0; i < NS; ++i) cw_[i] = (cw_[i] / tot);
            float ms[1] = {0.f};
            for (int c = tid; c < D; c += TT) {
                float a = 0.f;
                #pragma unroll
                for (int i = 0; i < NS; ++i) a += cw_[i] * (S[i][c] * r[i]);
                xs[c] = a; ms[0] += a * a;
            }
            tg_sum<1>(ms, sh, sg, lane, NSG_);
            inv_m = metal::precise::rsqrt(ms[0] / float(D) + 1e-6f);
        }
        for (int c = tid; c < D; c += TT) xs[c] = bf16r(xs[c] * inv_m * float(gam[c]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

# Fused (mix|norm) + affine-4bit qmv over the concatenated attention input projections.
QKVP_SRC = r"""
    constexpr int NG = D / 64, NW = D / 8, NB = (D + 511) / 512, TT = NSG * 32;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    uint tid = thread_position_in_threadgroup.x;
    threadgroup float xs[D];
    threadgroup float sh[NSG * 10];
    int tg_row0 = threadgroup_position_in_grid.x * NSG * R;
    int xi = (NX > 1) ? ((tg_row0 >= B2) ? 2 : (tg_row0 >= B1) ? 1 : 0) : 0;
    const device float* S[5] = {s0 + (MODE == 2 ? xi * D : 0), s1, s2, s3, s4};
    const device float* qv = query + (NQ > 1 ? xi * D : 0);
    const device bfloat16_t* gam = (xi == 0) ? g0 : (xi == 1) ? g1 : g2;
""" + PROLOGUE + r"""
    int row0 = tg_row0 + sg * R;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int b = 0; b < NB; ++b) {
        int col = b * 512 + lane * 16;
        if (col < D) {
            float xr[16];
            load16t(xs + col, xr);
            float xsum = 0.f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) xsum += xr[j];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                int row = row0 + r;
                uint2 wv = ((const device uint2*)(w + (size_t)row * NW))[col / 16];
                float sc = float(scales[(size_t)row * NG + col / 64]);
                float bb = float(biases[(size_t)row * NG + col / 64]);
                acc[r] += sc * dot16_aff4(wv, xr) + bb * xsum;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = simd_sum(acc[r]);
        if (lane == 0) out[row0 + r] = bf16r(v);
    }
"""


def qkvp(states, query, gammas, w, scales, biases, mode, nx, b1, b2, nq, nsg=2, R=4):
    ns = len(states)
    st = list(states) + [states[0]] * (5 - ns)
    g = list(gammas) + [gammas[0]] * (3 - len(gammas))
    N = w.shape[0]
    assert N % (nsg * R) == 0 and b1 % (nsg * R) == 0 and b2 % (nsg * R) == 0
    k = kernel("ink_qkvp", ["s0", "s1", "s2", "s3", "s4", "query", "g0", "g1", "g2", "w", "scales", "biases"],
               ["out"], QKVP_SRC)
    return k(inputs=[*st, query, *g, w, scales, biases],
             template=[("D", D), ("NS", ns), ("NQ", nq), ("MODE", mode), ("NX", nx), ("B1", b1), ("B2", b2),
                       ("NSG", nsg), ("R", R)],
             grid=(N // (nsg * R) * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
             output_shapes=[(N,)], output_dtypes=[mx.float32])[0]


# Fused (mix|norm) + router + top-k (last threadgroup). Also emits the normalized row xn.
# MODE 1: mix NS states with query; MODE 2: RMSNorm of s0. 8 router rows per threadgroup;
# each threadgroup redoes the (cheap) mix, so no extra launch or device round trip is needed.
ROUTERP_SRC = r"""
    constexpr int T = 256, E = D / T;
    constexpr bool RAW = MODE == 2;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    uint tid = thread_position_in_threadgroup.x;
    int row = threadgroup_position_in_grid.x * 8 + sg;
    const device uint4* wr4 = (const device uint4*)(w + (size_t)row * D);
    threadgroup float xs[D];
    threadgroup float sh[8 * 5];
    const device float* S[5] = {s0, s1, s2, s3, s4};
    const int qi = 0;
    const device bfloat16_t* gq = g0;
""" + _MIX_ROW + r"""
    #pragma unroll
    for (int j = 0; j < E; ++j) {
        int c = tid + T * j;
        float x = bf16r(mixed[j] * inv * gg[j]);
        xs[c] = x;
        if (threadgroup_position_in_grid.x == 0) xn[c] = bfloat16_t(x);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint4 wv[D / 256];
    #pragma unroll
    for (int k = 0; k < D / 256; ++k) wv[k] = wr4[lane + 32 * k];
    float acc = 0.f;
    #pragma unroll
    for (int k = 0; k < D / 256; ++k) {
        int c = (lane + 32 * k) * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc += xs[c + 2 * j] * as_type<float>(wv[k][j] << 16) + xs[c + 2 * j + 1] * as_type<float>(wv[k][j] & 0xffff0000u);
    }
    acc = simd_sum(acc);
""" + ROUTER_SRC[ROUTER_SRC.index("    device atomic_uint* sc"):]


def routerp(states, query, gamma, w, ebias, scratch, mode):
    ns = len(states)
    st = list(states) + [states[0]] * (5 - ns)
    assert w.shape[0] == 128  # the top-k tail takes 4 experts per lane
    k = kernel("ink_routerp", ["s0", "s1", "s2", "s3", "s4", "query", "g0", "w", "ebias", "scratch"],
               ["sel", "rw", "xn"], ROUTERP_SRC)
    return k(inputs=[*st, query, gamma, w, ebias, scratch],
             template=[("D", D), ("NS", ns), ("MODE", mode), ("NTG", 16)],
             grid=(16 * 256, 1, 1), threadgroup=(256, 1, 1),
             output_shapes=[(8,), (8,), (D,)], output_dtypes=[mx.int32, mx.float32, mx.bfloat16])


# --------------------------------------------------------------------------------------
# Split-K (flash-decoding) attention for long contexts. Pass 1: each threadgroup handles
# one (head, split) chunk; each lane owns one key of a 32-key block. Pass 2 merges splits,
# the sink logit, normalises and applies the output gate.
ATTN_SPLIT_SRC = r"""
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    uint tid = thread_position_in_threadgroup.x;
    int s = threadgroup_position_in_grid.x, NS = threadgroups_per_grid.x;
    int h = threadgroup_position_in_grid.y;
    int kvh = h / 3;
    int pos = posv[0];
    int p0 = GLOBAL ? 0 : max(0, pos - (WIN - 1));
    int n = pos - p0 + 1;
    int ch = ((n + NS - 1) / NS + 31) & ~31;
    int a0 = p0 + s * ch, a1 = min(pos + 1, a0 + ch);
    threadgroup float qs[128];
    threadgroup float sm[NSG], sl[NSG];
    threadgroup float sacc[NSG * 128];
    if (tid < 128) qs[tid] = 0.08838834764831845f * q[h * 128 + tid];
    float rr[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) rr[i] = r[h * 16 + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = -1e30f, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    const device bfloat16_t* kb = kc + (size_t)kvh * CAP * 128;
    const device bfloat16_t* vb = vc + (size_t)kvh * CAP * 128 + lane * 4;
    for (int b = a0 + sg * 32; b < a1; b += NSG * 32) {
        int p = b + lane;
        bool ok = p < a1;
        int slot = GLOBAL ? p : (p % CAP);
        float sc = -1e30f;
        if (ok) {
            const device uint4* kp = (const device uint4*)(kb + (size_t)slot * 128);
            float d0 = 0.f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint4 v = kp[j];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    d0 += qs[8 * j + 2 * i] * as_type<float>(v[i] << 16);
                    d0 += qs[8 * j + 2 * i + 1] * as_type<float>(v[i] & 0xffff0000u);
                }
            }
            int d = pos - p;
            if (d < 1024) {
                float a = 0.f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) a += rr[i] * float(rel_proj[i * 1024 + d]);
                d0 += bf16r(a);
            }
            sc = d0;
        }
        float mn = max(m, simd_max(sc));
        float f = metal::fast::exp(m - mn);
        float e = ok ? metal::fast::exp(sc - mn) : 0.f;
        l = l * f + simd_sum(e);
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] *= f;
        int nk = min(32, a1 - b);
        for (int j = 0; j < nk; ++j) {
            float ej = simd_shuffle(e, (ushort)j);
            int sj = GLOBAL ? (b + j) : ((b + j) % CAP);
            const device bfloat16_t* vp = vb + (size_t)sj * 128;
            uint2 vv = *(const device uint2*)vp;
            acc[0] += ej * as_type<float>(vv.x << 16);
            acc[1] += ej * as_type<float>(vv.x & 0xffff0000u);
            acc[2] += ej * as_type<float>(vv.y << 16);
            acc[3] += ej * as_type<float>(vv.y & 0xffff0000u);
        }
        m = mn;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sacc[sg * 128 + lane * 4 + i] = acc[i];
    if (lane == 0) { sm[sg] = m; sl[sg] = l; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* po = part + (size_t)(h * NS + s) * 132;
    if (tid < 128) {
        float M = -1e30f;
        for (int g = 0; g < NSG; ++g) M = max(M, sm[g]);
        float O = 0.f, L = 0.f;
        for (int g = 0; g < NSG; ++g) {
            float f = metal::fast::exp(sm[g] - M);
            L += sl[g] * f;
            O += sacc[g * 128 + tid] * f;
        }
        po[4 + tid] = O;
        if (tid == 0) { po[0] = M; po[1] = L; }
    }
"""

ATTN_COMBINE_SRC = r"""
    uint tid = thread_position_in_threadgroup.x;
    int h = threadgroup_position_in_grid.x;
    const device float* pp = part + (size_t)h * NS * 132;
    float sink = proj[SINK_OFF + h];
    float M = sink;
    for (int s = 0; s < NS; ++s) M = max(M, pp[s * 132]);
    float L = metal::fast::exp(sink - M), O = 0.f;
    for (int s = 0; s < NS; ++s) {
        float f = metal::fast::exp(pp[s * 132] - M);
        L += pp[s * 132 + 1] * f;
        O += pp[s * 132 + 4 + tid] * f;
    }
    float o = bf16r(O / L);
    float gt = proj[GATE_OFF + h * 128 + tid];
    out[h * 128 + tid] = bfloat16_t(o * (1.f / (1.f + metal::precise::exp(-gt))));
"""


def attention_split(q, r, proj, rel_proj, kc, vc, pos, glob, cap, n, nsg=4, keys_per_split=256):
    ns = max(1, min(64, -(-n // keys_per_split)))
    k1 = kernel("ink_attn_split", ["q", "r", "rel_proj", "kc", "vc", "posv"], ["part"], ATTN_SPLIT_SRC)
    part = k1(inputs=[q, r, rel_proj, kc, vc, pos],
              template=[("GLOBAL", glob), ("CAP", cap), ("WIN", 1024), ("NSG", nsg)],
              grid=(ns * nsg * 32, 24, 1), threadgroup=(nsg * 32, 1, 1),
              output_shapes=[(24 * ns * 132,)], output_dtypes=[mx.float32])[0]
    k2 = kernel("ink_attn_comb", ["part", "proj"], ["out"], ATTN_COMBINE_SRC)
    return k2(inputs=[part, proj], template=[("NS", ns), ("SINK_OFF", 6528), ("GATE_OFF", 3456)],
              grid=(24 * 128, 1, 1), threadgroup=(128, 1, 1),
              output_shapes=[(24 * 128,)], output_dtypes=[mx.bfloat16])[0]


# ======================================================================================
# Quantized global-layer KV cache.
#   keys:   int8, one fp32 scale per (kv head, token)               kq [8, CAP, 128] int8, ks [8, CAP]
#   values: VB=8 -> int8, VB=4 -> packed nibbles (q+8), one fp32 scale per 32 dims
#           vq [8, CAP, 128*VB/8] uint8, vs [8, CAP, 4]
# Values are first rounded to bf16 exactly as the bf16 cache would hold them.
_PREP_BF16_WRITE = r"""        int slot = GLOBAL ? pos : (pos % CAP);
        device bfloat16_t* cache = const_cast<device bfloat16_t*>(isv ? vc : kc);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            cache[((size_t)h * CAP + slot) * 128 + lane * 4 + i] = bfloat16_t(y[i] * f);
"""
_PREP_Q_WRITE = r"""        int slot = pos;
        size_t row = (size_t)h * CAP + slot;
        float yq[4], am = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) { yq[i] = bf16r(y[i] * f); am = max(am, fabs(yq[i])); }
        if (!isv) {
            am = simd_max(am);
            float sc = am / 127.f, inv = am > 0.f ? 127.f / am : 0.f;
            device char* kp = (device char*)kc + row * 128 + lane * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) kp[i] = char(clamp(rint(yq[i] * inv), -127.f, 127.f));
            if (lane == 0) const_cast<device float*>(ks)[row] = sc;
        } else {
            am = max(am, simd_shuffle_xor(am, (ushort)1));
            am = max(am, simd_shuffle_xor(am, (ushort)2));
            am = max(am, simd_shuffle_xor(am, (ushort)4));
            constexpr float QM = VB == 8 ? 127.f : 7.f;
            float sc = am / QM, inv = am > 0.f ? QM / am : 0.f;
            if (VB == 8) {
                device char* vp = (device char*)vc + row * 128 + lane * 4;
                #pragma unroll
                for (int i = 0; i < 4; ++i) vp[i] = char(clamp(rint(yq[i] * inv), -127.f, 127.f));
            } else {
                uint pk = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) pk |= uint(int(clamp(rint(yq[i] * inv), -7.f, 7.f)) + 8) << (4 * i);
                ((device ushort*)vc)[row * 32 + lane] = ushort(pk);
            }
            if ((lane & 7) == 0) const_cast<device float*>(vs)[row * 4 + lane / 8] = sc;
        }
"""
assert _PREP_BF16_WRITE in PREP_SRC
PREP_Q_SRC = PREP_SRC.replace(_PREP_BF16_WRITE, _PREP_Q_WRITE)


def prep_q(proj, pos, q_scale, rel_scale, kcw, vcw, kst, vst, kq, vq, ks, vs, cap, offs, vb):
    """prep for a global visit with a quantized KV cache (GLOBAL=1)."""
    k = kernel("ink_prep_q", ["proj", "posv", "q_scale", "rel_scale", "kcw", "vcw", "kst", "vst",
                              "kc", "vc", "ks", "vs"], ["qo", "ro"], PREP_Q_SRC)
    return k(inputs=[proj, pos, q_scale, rel_scale, kcw, vcw, kst, vst, kq, vq, ks, vs],
             template=[("GLOBAL", 1), ("CAP", cap), ("VB", vb), ("K_OFF", offs["k"]), ("V_OFF", offs["v"]),
                       ("KW_OFF", offs.get("kw", 0)), ("VW_OFF", offs.get("vw", 0))],
             grid=(64 * 32, 1, 1), threadgroup=(32, 1, 1),
             output_shapes=[(24 * 128,), (24 * 16,)], output_dtypes=[mx.float32] * 2)


ATTN_SPLIT_Q_SRC = r"""
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    uint tid = thread_position_in_threadgroup.x;
    int s = threadgroup_position_in_grid.x, NS = threadgroups_per_grid.x;
    int h = threadgroup_position_in_grid.y;
    int kvh = h / 3;
    int pos = posv[0];
    int n = pos + 1;
    int ch = ((n + NS - 1) / NS + 31) & ~31;
    int a0 = s * ch, a1 = min(pos + 1, a0 + ch);
    threadgroup float qs[128];
    threadgroup float sm[NSG], sl[NSG];
    threadgroup float sacc[NSG * 128];
    if (tid < 128) qs[tid] = 0.08838834764831845f * q[h * 128 + tid];
    float rr[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) rr[i] = r[h * 16 + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = -1e30f, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    const size_t base = (size_t)kvh * CAP;
    const device char* kb = (const device char*)kc + base * 128;
    const device float* ksb = ks + base;
    const device float* vsb = vs + base * 4 + lane / 8;
    for (int b = a0 + sg * 32; b < a1; b += NSG * 32) {
        int p = b + lane;
        bool ok = p < a1;
        float sc = -1e30f;
        if (ok) {
            const device uint4* kp = (const device uint4*)(kb + (size_t)p * 128);
            float d0 = 0.f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint4 v = kp[j];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    char4 c = as_type<char4>(v[i]);
                    int o = 16 * j + 4 * i;
                    d0 += qs[o] * float(c.x) + qs[o + 1] * float(c.y) + qs[o + 2] * float(c.z) + qs[o + 3] * float(c.w);
                }
            }
            d0 *= ksb[p];
            int d = pos - p;
            if (d < 1024) {
                float a = 0.f;
                #pragma unroll
                for (int i = 0; i < 16; ++i) a += rr[i] * float(rel_proj[i * 1024 + d]);
                d0 += bf16r(a);
            }
            sc = d0;
        }
        float mn = max(m, simd_max(sc));
        float f = metal::fast::exp(m - mn);
        float e = ok ? metal::fast::exp(sc - mn) : 0.f;
        l = l * f + simd_sum(e);
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] *= f;
        int nk = min(32, a1 - b);
        for (int j = 0; j < nk; ++j) {
            float ej = simd_shuffle(e, (ushort)j) * vsb[(size_t)(b + j) * 4];
            if (VB == 8) {
                char4 c = *((const device char4*)vc + (base + b + j) * 32 + lane);
                acc[0] += ej * float(c.x); acc[1] += ej * float(c.y);
                acc[2] += ej * float(c.z); acc[3] += ej * float(c.w);
            } else {
                uint t = *((const device ushort*)vc + (base + b + j) * 32 + lane);
                acc[0] += ej * float(int(t & 15u) - 8);
                acc[1] += ej * float(int((t >> 4) & 15u) - 8);
                acc[2] += ej * float(int((t >> 8) & 15u) - 8);
                acc[3] += ej * float(int((t >> 12) & 15u) - 8);
            }
        }
        m = mn;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) sacc[sg * 128 + lane * 4 + i] = acc[i];
    if (lane == 0) { sm[sg] = m; sl[sg] = l; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* po = part + (size_t)(h * NS + s) * 132;
    if (tid < 128) {
        float M = -1e30f;
        for (int g = 0; g < NSG; ++g) M = max(M, sm[g]);
        float O = 0.f, L = 0.f;
        for (int g = 0; g < NSG; ++g) {
            float f = metal::fast::exp(sm[g] - M);
            L += sl[g] * f;
            O += sacc[g * 128 + tid] * f;
        }
        po[4 + tid] = O;
        if (tid == 0) { po[0] = M; po[1] = L; }
    }
"""


def attention_split_q(q, r, proj, rel_proj, kq, vq, ks, vs, pos, cap, n, vb, nsg=4, keys_per_split=256):
    ns = max(1, min(64, -(-n // keys_per_split)))
    k1 = kernel("ink_attn_split_q", ["q", "r", "rel_proj", "kc", "vc", "ks", "vs", "posv"], ["part"],
                ATTN_SPLIT_Q_SRC)
    part = k1(inputs=[q, r, rel_proj, kq, vq, ks, vs, pos],
              template=[("CAP", cap), ("NSG", nsg), ("VB", vb)],
              grid=(ns * nsg * 32, 24, 1), threadgroup=(nsg * 32, 1, 1),
              output_shapes=[(24 * ns * 132,)], output_dtypes=[mx.float32])[0]
    k2 = kernel("ink_attn_comb", ["part", "proj"], ["out"], ATTN_COMBINE_SRC)
    return k2(inputs=[part, proj], template=[("NS", ns), ("SINK_OFF", 6528), ("GATE_OFF", 3456)],
              grid=(24 * 128, 1, 1), threadgroup=(128, 1, 1),
              output_shapes=[(24 * 128,)], output_dtypes=[mx.bfloat16])[0]


def quantize_kv(keys, vals, vb):
    """MLX reference/bulk quantizer matching ink_prep_q. keys/vals: [8, n, 128] bf16."""
    k = keys.astype(mx.float32)
    am = mx.abs(k).max(axis=-1, keepdims=True)
    kq = mx.clip(mx.round(k * mx.where(am > 0, 127.0 / am, 0.0)), -127, 127).astype(mx.int8)
    ks = (am / 127.0)[..., 0]
    v = vals.astype(mx.float32).reshape(*vals.shape[:-1], 4, 32)
    am = mx.abs(v).max(axis=-1, keepdims=True)
    qm = 127.0 if vb == 8 else 7.0
    qv = mx.clip(mx.round(v * mx.where(am > 0, qm / am, 0.0)), -qm, qm)
    vs = (am / qm)[..., 0]
    if vb == 8:
        vq = qv.astype(mx.int8).reshape(vals.shape).view(mx.uint8)
    else:
        u = (qv + 8).astype(mx.uint8).reshape(*vals.shape[:-1], 64, 2)
        vq = u[..., 0] | (u[..., 1] << 4)
    return kq.view(mx.uint8), ks, vq, vs


# GQA-fused variant: one threadgroup per (split, kv head) handles its 3 query heads, so each
# quantized K/V row is read from memory once instead of three times.
# Used for a k8v4 cache; k8v8 uses ink_attn_split_qg8 below.
ATTN_SPLIT_QG_SRC = r"""
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    uint tid = thread_position_in_threadgroup.x;
    int s = threadgroup_position_in_grid.x, NS = threadgroups_per_grid.x;
    int kvh = threadgroup_position_in_grid.y;
    int h0 = kvh * 3;
    int pos = posv[0];
    int n = pos + 1;
    int ch = ((n + NS - 1) / NS + 31) & ~31;
    int a0 = s * ch, a1 = min(pos + 1, a0 + ch);
    threadgroup float qs[3 * 128] __attribute__((aligned(16)));
    threadgroup float sm[NSG * 3], sl[NSG * 3];
    threadgroup float sacc[NSG * 3 * 128];
    for (uint i = tid; i < 384; i += NSG * 32) qs[i] = 0.08838834764831845f * q[h0 * 128 + i];
    // relative-position query projection: only the last 1024 keys use it, so it lives in
    // threadgroup memory rather than 48 registers per lane (occupancy: -5% at 32k, -20% at 4k)
    threadgroup float rr[3][16];
    for (uint i = tid; i < 48; i += NSG * 32) rr[i / 16][i % 16] = r[h0 * 16 + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup float4* q4 = (const threadgroup float4*)qs;
    float m[3] = {-1e30f, -1e30f, -1e30f}, l[3] = {0.f, 0.f, 0.f};
    float acc[3][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const size_t base = (size_t)kvh * CAP;
    const device char* kb = (const device char*)kc + base * 128;
    const device float* ksb = ks + base;
    const device float* vsb = vs + base * 4 + lane / 8;
    for (int b = a0 + sg * 32; b < a1; b += NSG * 32) {
        int p = b + lane;
        bool ok = p < a1;
        float sc[3] = {-1e30f, -1e30f, -1e30f};
        if (ok) {
            const device uint4* kp = (const device uint4*)(kb + (size_t)p * 128);
            float d0 = 0.f, d1 = 0.f, d2 = 0.f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint4 v = kp[j];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    char4 c = as_type<char4>(v[i]);
                    float4 cf = float4(c);
                    int o = 16 * j + 4 * i;
                    d0 += dot(cf, q4[o / 4]);
                    d1 += dot(cf, q4[32 + o / 4]);
                    d2 += dot(cf, q4[64 + o / 4]);
                }
            }
            float kscale = ksb[p];
            sc[0] = d0 * kscale; sc[1] = d1 * kscale; sc[2] = d2 * kscale;
            int d = pos - p;
            if (d < 1024) {
                float a[3] = {0.f, 0.f, 0.f};
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float rp = float(rel_proj[i * 1024 + d]);
                    a[0] += rr[0][i] * rp; a[1] += rr[1][i] * rp; a[2] += rr[2][i] * rp;
                }
                #pragma unroll
                for (int g = 0; g < 3; ++g) sc[g] += bf16r(a[g]);
            }
        }
        float e[3];
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float mn = max(m[g], simd_max(sc[g]));
            float f = metal::fast::exp(m[g] - mn);
            e[g] = ok ? metal::fast::exp(sc[g] - mn) : 0.f;
            l[g] = l[g] * f + simd_sum(e[g]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[g][i] *= f;
            m[g] = mn;
        }
        int nk = min(32, a1 - b);
        // V: batches of 8 keys with all loads issued before use (keys past nk have e == 0;
        // rows past the cache end are clamped to a valid row)
        for (int j0 = 0; j0 < nk; j0 += 8) {
            uint raw[8]; float vsc[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                size_t row = base + min(b + j0 + u, a1 - 1);
                vsc[u] = vs[row * 4 + lane / 8];
                if (VB == 8) raw[u] = *((const device uint*)vc + row * 32 + lane);
                else raw[u] = *((const device ushort*)vc + row * 32 + lane);
            }
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                float vv[4];
                if (VB == 8) {
                    char4 c = as_type<char4>(raw[u]);
                    vv[0] = float(c.x); vv[1] = float(c.y); vv[2] = float(c.z); vv[3] = float(c.w);
                } else {
                    uint t = raw[u];
                    vv[0] = float(int(t & 15u) - 8); vv[1] = float(int((t >> 4) & 15u) - 8);
                    vv[2] = float(int((t >> 8) & 15u) - 8); vv[3] = float(int((t >> 12) & 15u) - 8);
                }
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                    float ej = simd_shuffle(e[g], (ushort)(j0 + u)) * vsc[u];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) acc[g][i] += ej * vv[i];
                }
            }
        }
    }
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) sacc[(sg * 3 + g) * 128 + lane * 4 + i] = acc[g][i];
        if (lane == 0) { sm[sg * 3 + g] = m[g]; sl[sg * 3 + g] = l[g]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = tid; t < 384; t += NSG * 32) {
        int g = t / 128, c = t % 128;
        float M = -1e30f;
        for (int k = 0; k < NSG; ++k) M = max(M, sm[k * 3 + g]);
        float O = 0.f, L = 0.f;
        for (int k = 0; k < NSG; ++k) {
            float f = metal::fast::exp(sm[k * 3 + g] - M);
            L += sl[k * 3 + g] * f;
            O += sacc[(k * 3 + g) * 128 + c] * f;
        }
        device float* po = part + (size_t)((h0 + g) * NS + s) * 132;
        po[4 + c] = O;
        if (c == 0) { po[0] = M; po[1] = L; }
    }
"""


# k8v8 version, 1.4-1.5x the bandwidth of ink_attn_split_qg past ~16k keys (tools/decode_attn_bw.py;
# M1 Max: 277 vs 187 GB/s at 131k keys, against ~345 GB/s for a pure read of the same bytes).
#   * a simdgroup takes 64 keys per step, two per lane: each q value read from threadgroup memory
#     serves two keys, and the block's softmax rescale of acc happens half as often
#   * V rows are read 16 B per lane, a whole 128-B row by 8 lanes (ink_attn_split_qg: 4 B per
#     lane, a row by all 32), so each lane holds 16 of the 128 output dims of each head and the
#     4 lane groups' partial sums are added with two shuffles at the end
# Loading the whole K row (or the block's V rows) before computing was slower (register pressure:
# 212 and 156 GB/s at 131k), as were 3-4 keys per lane and 8 simdgroups per threadgroup.
ATTN_SPLIT_QG8_SRC = r"""
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    uint tid = thread_position_in_threadgroup.x;
    int s = threadgroup_position_in_grid.x, NS = threadgroups_per_grid.x;
    int kvh = threadgroup_position_in_grid.y;
    int h0 = kvh * 3;
    int pos = posv[0];
    int n = pos + 1;
    int ch = ((n + NS - 1) / NS + 31) & ~31;
    int a0 = s * ch, a1 = min(pos + 1, a0 + ch);
    threadgroup float qs[3 * 128] __attribute__((aligned(16)));
    threadgroup float sm[NSG * 3], sl[NSG * 3];
    threadgroup float sacc[NSG * 3 * 128] __attribute__((aligned(16)));
    for (uint i = tid; i < 384; i += NSG * 32) qs[i] = 0.08838834764831845f * q[h0 * 128 + i];
    threadgroup float rr[3][16];
    for (uint i = tid; i < 48; i += NSG * 32) rr[i / 16][i % 16] = r[h0 * 16 + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup float4* q4 = (const threadgroup float4*)qs;
    const int gr = lane / 8, cl = lane % 8;
    float m[3] = {-1e30f, -1e30f, -1e30f}, l[3] = {0.f, 0.f, 0.f};
    float4 acc[3][4];
    #pragma unroll
    for (int g = 0; g < 3; ++g)
        #pragma unroll
        for (int w = 0; w < 4; ++w) acc[g][w] = 0.f;
    const size_t base = (size_t)kvh * CAP;
    const device char* kb = (const device char*)kc + base * 128;
    const device float* ksb = ks + base;
    for (int b = a0 + sg * 64; b < a1; b += NSG * 64) {
        // ---- scores: the lane scores keys b + lane and b + 32 + lane, sharing each q load
        float d[2][3];
        #pragma unroll
        for (int k = 0; k < 2; ++k) d[k][0] = d[k][1] = d[k][2] = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint4 v[2];
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                int p = min(b + k * 32 + (int)lane, a1 - 1);
                v[k] = ((const device uint4*)(kb + (size_t)p * 128))[j];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 qa = q4[4 * j + i], qb = q4[32 + 4 * j + i], qc = q4[64 + 4 * j + i];
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    float4 cf = float4(c4h(v[k][i]));   // exact; V stays char4 (c4h was slower there)
                    d[k][0] += dot(cf, qa); d[k][1] += dot(cf, qb); d[k][2] += dot(cf, qc);
                }
            }
        }
        float sc[2][3];
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int p = b + k * 32 + (int)lane;
            if (p < a1) {
                float kscale = ksb[p];
                #pragma unroll
                for (int g = 0; g < 3; ++g) sc[k][g] = d[k][g] * kscale;
                int dd = pos - p;
                if (dd < 1024) {
                    float a[3] = {0.f, 0.f, 0.f};
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        float rp = float(rel_proj[i * 1024 + dd]);
                        a[0] += rr[0][i] * rp; a[1] += rr[1][i] * rp; a[2] += rr[2][i] * rp;
                    }
                    #pragma unroll
                    for (int g = 0; g < 3; ++g) sc[k][g] += bf16r(a[g]);
                }
            } else {
                sc[k][0] = sc[k][1] = sc[k][2] = -1e30f;
            }
        }
        // ---- online softmax over the block's 64 keys
        float e[2][3];
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float bm = sc[0][g];
            #pragma unroll
            for (int k = 1; k < 2; ++k) bm = max(bm, sc[k][g]);
            float mn = max(m[g], simd_max(bm));
            float f = metal::fast::exp(m[g] - mn);
            float es = 0.f;
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                e[k][g] = (b + k * 32 + (int)lane < a1) ? metal::fast::exp(sc[k][g] - mn) : 0.f;
                es += e[k][g];
            }
            l[g] = l[g] * f + simd_sum(es);
            #pragma unroll
            for (int w = 0; w < 4; ++w) acc[g][w] *= f;
            m[g] = mn;
        }
        // ---- V: row R of the block is read by the 8 lanes of group R % 4 (16 B each: one
        // coalesced 128-B row per group), 2 rows' loads issued before use; rows past a1
        // are clamped to a valid row and weighted by e == 0
        #pragma unroll
        for (int j0 = 0; j0 < 16; j0 += 2) {
            uint4 raw[2]; float vsc[2];
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                int R = (j0 + u) * 4 + gr;
                size_t row = base + min(b + R, a1 - 1);
                vsc[u] = vs[row * 4 + (cl * 16) / 32];
                raw[u] = *((const device uint4*)(vc + row * 128) + cl);
            }
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                int R = (j0 + u) * 4 + gr;
                const int kk = ((j0 + u) * 4) / 32;   // row R's score: key kk of lane R % 32
                float ej[3];
                #pragma unroll
                for (int g = 0; g < 3; ++g) ej[g] = simd_shuffle(e[kk][g], (ushort)(R % 32)) * vsc[u];
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    float4 cf = float4(as_type<char4>(((thread const uint*)&raw[u])[w]));
                    #pragma unroll
                    for (int g = 0; g < 3; ++g) acc[g][w] += ej[g] * cf;
                }
            }
        }
    }
    // lane groups saw disjoint rows: sum them; group 0 then holds the simdgroup's output
    #pragma unroll
    for (int g = 0; g < 3; ++g)
        #pragma unroll
        for (int w = 0; w < 4; ++w)
            for (ushort o = 8; o < 32; o <<= 1) acc[g][w] += simd_shuffle_xor(acc[g][w], o);
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        if (gr == 0) {
            #pragma unroll
            for (int w = 0; w < 4; ++w)
                *((threadgroup float4*)&sacc[(sg * 3 + g) * 128 + cl * 16 + 4 * w]) = acc[g][w];
        }
        if (lane == 0) { sm[sg * 3 + g] = m[g]; sl[sg * 3 + g] = l[g]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = tid; t < 384; t += NSG * 32) {
        int g = t / 128, c = t % 128;
        float M = -1e30f;
        for (int k = 0; k < NSG; ++k) M = max(M, sm[k * 3 + g]);
        float O = 0.f, L = 0.f;
        for (int k = 0; k < NSG; ++k) {
            float f = metal::fast::exp(sm[k * 3 + g] - M);
            L += sl[k * 3 + g] * f;
            O += sacc[(k * 3 + g) * 128 + c] * f;
        }
        device float* po = part + (size_t)((h0 + g) * NS + s) * 132;
        po[4 + c] = O;
        if (c == 0) { po[0] = M; po[1] = L; }
    }
"""

def attention_split_qg(q, r, proj, rel_proj, kq, vq, ks, vs, pos, cap, n, vb, nsg=4, keys_per_split=256,
                       max_splits=128):
    ns = max(1, min(max_splits, -(-n // keys_per_split)))
    if vb == 8:
        k1 = kernel("ink_attn_split_qg8", ["q", "r", "rel_proj", "kc", "vc", "ks", "vs", "posv"], ["part"],
                    ATTN_SPLIT_QG8_SRC)
    else:
        k1 = kernel("ink_attn_split_qg", ["q", "r", "rel_proj", "kc", "vc", "ks", "vs", "posv"], ["part"],
                    ATTN_SPLIT_QG_SRC)
    part = k1(inputs=[q, r, rel_proj, kq, vq, ks, vs, pos],
              template=[("CAP", cap), ("NSG", nsg), ("VB", vb)],
              grid=(ns * nsg * 32, 8, 1), threadgroup=(nsg * 32, 1, 1),
              output_shapes=[(24 * ns * 132,)], output_dtypes=[mx.float32])[0]
    k2 = kernel("ink_attn_comb", ["part", "proj"], ["out"], ATTN_COMBINE_SRC)
    return k2(inputs=[part, proj], template=[("NS", ns), ("SINK_OFF", 6528), ("GATE_OFF", 3456)],
              grid=(24 * 128, 1, 1), threadgroup=(128, 1, 1),
              output_shapes=[(24 * 128,)], output_dtypes=[mx.bfloat16])[0]


# GQA-fused split attention over the bf16 cache (sliding visits): one threadgroup per
# (split, kv head) serves its 3 query heads, so each K/V row is read once instead of three
# times. A simdgroup takes blocks of 32 / LPK keys, LPK lanes per key (each scores a 128 / LPK
# slice of the head dim), and issues the block's K, rel_proj and V loads together before using
# any of them. The previous version (a key per lane: 16 K loads per lane, then V rows in 4
# dependent batches) took 41 us per visit at 1k context, this one 27 (LPK 4; HARDWARE.md).
ATTN_SPLIT_G_SRC = r"""
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    uint tid = thread_position_in_threadgroup.x;
    int s = threadgroup_position_in_grid.x, NS = threadgroups_per_grid.x;
    int kvh = threadgroup_position_in_grid.y;
    int h0 = kvh * 3;
    int pos = posv[0];
    int p0 = GLOBAL ? 0 : max(0, pos - (WIN - 1));
    int n = pos - p0 + 1;
    constexpr int KB = 32 / LPK, KD = 16 / LPK, RD = 16 / LPK;
    int ch = ((n + NS - 1) / NS + KB - 1) / KB * KB;
    int a0 = p0 + s * ch, a1 = min(pos + 1, a0 + ch);
    threadgroup float qs[3 * 128] __attribute__((aligned(16)));
    threadgroup float rrs[48];
    threadgroup float sm[NSG * 3], sl[NSG * 3];
    threadgroup float sacc[NSG * 3 * 128];
    for (uint i = tid; i < 384; i += NSG * 32) qs[i] = 0.08838834764831845f * q[h0 * 128 + i];
    for (uint i = tid; i < 48; i += NSG * 32) rrs[i] = r[h0 * 16 + i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup float4* q4 = (const threadgroup float4*)qs;
    const int kl = lane / LPK, pt = lane % LPK;
    float m[3] = {-1e30f, -1e30f, -1e30f}, l[3] = {0.f, 0.f, 0.f};
    float acc[3][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    const device bfloat16_t* kb = kc + (size_t)kvh * CAP * 128;
    const device bfloat16_t* vb = vc + (size_t)kvh * CAP * 128 + lane * 4;
    for (int b = a0 + sg * KB; b < a1; b += NSG * KB) {
        int p = min(b + kl, a1 - 1);
        bool ok = b + kl < a1;
        int dd = pos - p;
        const device uint4* kp = (const device uint4*)(kb + (size_t)(GLOBAL ? p : (p % CAP)) * 128);
        uint4 kv[KD];
        #pragma unroll
        for (int u = 0; u < KD; ++u) kv[u] = kp[u * LPK + pt];
        float rp[RD];
        #pragma unroll
        for (int t = 0; t < RD; ++t) rp[t] = float(rel_proj[(t * LPK + pt) * 1024 + min(dd, 1023)]);
        uint2 vv[KB];
        #pragma unroll
        for (int j = 0; j < KB; ++j) {
            int pj = min(b + j, a1 - 1);
            vv[j] = *(const device uint2*)(vb + (size_t)(GLOBAL ? pj : (pj % CAP)) * 128);
        }
        float d[3] = {0.f, 0.f, 0.f}, a[3] = {0.f, 0.f, 0.f};
        #pragma unroll
        for (int u = 0; u < KD; ++u) {
            int c = u * LPK + pt;     // 16-byte chunk: dims 8c .. 8c+7
            float4 k0 = float4(as_type<float>(kv[u].x << 16), as_type<float>(kv[u].x & 0xffff0000u),
                               as_type<float>(kv[u].y << 16), as_type<float>(kv[u].y & 0xffff0000u));
            float4 k1 = float4(as_type<float>(kv[u].z << 16), as_type<float>(kv[u].z & 0xffff0000u),
                               as_type<float>(kv[u].w << 16), as_type<float>(kv[u].w & 0xffff0000u));
            #pragma unroll
            for (int g = 0; g < 3; ++g) d[g] += dot(k0, q4[32 * g + 2 * c]) + dot(k1, q4[32 * g + 2 * c + 1]);
        }
        #pragma unroll
        for (int t = 0; t < RD; ++t) {
            int i = t * LPK + pt;
            a[0] += rrs[i] * rp[t]; a[1] += rrs[16 + i] * rp[t]; a[2] += rrs[32 + i] * rp[t];
        }
        #pragma unroll
        for (ushort o = 1; o < LPK; o <<= 1)
            #pragma unroll
            for (int g = 0; g < 3; ++g) { d[g] += simd_shuffle_xor(d[g], o); a[g] += simd_shuffle_xor(a[g], o); }
        float sc[3];
        #pragma unroll
        for (int g = 0; g < 3; ++g) sc[g] = ok ? d[g] + (dd < 1024 ? bf16r(a[g]) : 0.f) : -1e30f;
        float e[3];
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float mn = max(m[g], simd_max(sc[g]));
            float f = metal::fast::exp(m[g] - mn);
            e[g] = ok ? metal::fast::exp(sc[g] - mn) : 0.f;
            l[g] = l[g] * f + simd_sum(pt == 0 ? e[g] : 0.f);
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[g][i] *= f;
            m[g] = mn;
        }
        #pragma unroll
        for (int j = 0; j < KB; ++j) {
            float vf[4] = {as_type<float>(vv[j].x << 16), as_type<float>(vv[j].x & 0xffff0000u),
                           as_type<float>(vv[j].y << 16), as_type<float>(vv[j].y & 0xffff0000u)};
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                float ej = simd_shuffle(e[g], (ushort)(j * LPK));
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[g][i] += ej * vf[i];
            }
        }
    }
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) sacc[(sg * 3 + g) * 128 + lane * 4 + i] = acc[g][i];
        if (lane == 0) { sm[sg * 3 + g] = m[g]; sl[sg * 3 + g] = l[g]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = tid; t < 384; t += NSG * 32) {
        int g = t / 128, c = t % 128;
        float M = -1e30f;
        for (int k = 0; k < NSG; ++k) M = max(M, sm[k * 3 + g]);
        float O = 0.f, L = 0.f;
        for (int k = 0; k < NSG; ++k) {
            float f = metal::fast::exp(sm[k * 3 + g] - M);
            L += sl[k * 3 + g] * f;
            O += sacc[(k * 3 + g) * 128 + c] * f;
        }
        device float* po = part + (size_t)((h0 + g) * NS + s) * 132;
        po[4 + c] = O;
        if (c == 0) { po[0] = M; po[1] = L; }
    }
"""


def attention_split_g(q, r, proj, rel_proj, kc, vc, pos, glob, cap, n, nsg=4, keys_per_split=256):
    ns = max(1, min(64, -(-n // keys_per_split)))
    k1 = kernel("ink_attn_split_g", ["q", "r", "rel_proj", "kc", "vc", "posv"], ["part"], ATTN_SPLIT_G_SRC)
    part = k1(inputs=[q, r, rel_proj, kc, vc, pos],
              template=[("GLOBAL", glob), ("CAP", cap), ("WIN", 1024), ("NSG", nsg), ("LPK", 4)],
              grid=(ns * nsg * 32, 8, 1), threadgroup=(nsg * 32, 1, 1),
              output_shapes=[(24 * ns * 132,)], output_dtypes=[mx.float32])[0]
    k2 = kernel("ink_attn_comb", ["part", "proj"], ["out"], ATTN_COMBINE_SRC)
    return k2(inputs=[part, proj], template=[("NS", ns), ("SINK_OFF", 6528), ("GATE_OFF", 3456)],
              grid=(24 * 128, 1, 1), threadgroup=(128, 1, 1),
              output_shapes=[(24 * 128,)], output_dtypes=[mx.bfloat16])[0]
