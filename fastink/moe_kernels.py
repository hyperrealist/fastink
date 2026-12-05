"""Fused MoE decode kernels for Inkling 2 (NVFP4 g16 and MXFP8 g32 experts)."""
import mlx.core as mx

HEADER = r"""
// e2m1 nibble pair (bits 0-3 and 16-19 of t) -> half2, value scaled by 2^-14
inline half2 fp4x2(uint t) {
    return as_type<half2>(((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12));
}
// e4m3 byte -> float, scaled by 2^-8
inline float e4m3s(uint b) {
    return float(as_type<half>(ushort(((b & 0x80u) << 8) | ((b & 0x7fu) << 7))));
}
// e4m3 byte pair (bits 0-7, 16-23) -> half2 scaled by 2^-8
inline half2 fp8x2(uint t) {
    return as_type<half2>(((t & 0x00800080u) << 8) | ((t & 0x007f007fu) << 7));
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
inline float dot16_fp4_h(uint2 w, threadgroup const half* x) {
    float a = 0.f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        half2 v0 = fp4x2(w.x >> (4 * s));
        half2 v1 = fp4x2(w.y >> (4 * s));
        a += float(v0.x) * float(x[s]) + float(v0.y) * float(x[s + 4])
           + float(v1.x) * float(x[8 + s]) + float(v1.y) * float(x[12 + s]);
    }
    return a;
}
// 4 bytes of e4m3 at x[0..3]; byte j at bits 8j
inline float dot4_fp8(uint w, thread const float* x) {
    half2 a = fp8x2(w), b = fp8x2(w >> 8);
    return float(a.x) * x[0] + float(b.x) * x[1] + float(a.y) * x[2] + float(b.y) * x[3];
}
inline float dot4_fp8_h(uint w, threadgroup const half* x) {
    half2 a = fp8x2(w), b = fp8x2(w >> 8);
    return float(a.x) * float(x[0]) + float(b.x) * float(x[1]) + float(a.y) * float(x[2]) + float(b.y) * float(x[3]);
}
inline void load16(const device float* x, thread float* xr) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) { float4 v = ((const device float4*)x)[j]; xr[4*j]=v.x; xr[4*j+1]=v.y; xr[4*j+2]=v.z; xr[4*j+3]=v.w; }
}
inline float bf16r(float v) { return float(bfloat16_t(v)); }
"""

# ---------------- NVFP4 gate+up+softcapped swiglu ----------------
# x: [D] f32; idx: [K] i32; gw/uw: [E, I, D/8] u32; gs/us: [E, I, D/16] u8; gg/ug: [E] f32
# out h: [K, I] f32 (bf16-rounded)
NVFP4_GU_SRC = r"""
    constexpr int NG = D / 16;           // groups per row
    constexpr int GPL = (NG + 31) / 32;  // groups per lane
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint k = threadgroup_position_in_grid.y;
    int e = idx[k];
    int row0 = (threadgroup_position_in_grid.x * NSG + sg) * RPS;
    float xr[GPL * 16];
    #pragma unroll
    for (int i = 0; i < GPL; ++i) {
        int g = lane + 32 * i;
        #pragma unroll
        for (int j = 0; j < 16; ++j) xr[i * 16 + j] = (g < NG) ? x[g * 16 + j] : 0.f;
    }
    const device uint2* Wg = (const device uint2*)gw + (size_t)e * I * NG;
    const device uint2* Wu = (const device uint2*)uw + (size_t)e * I * NG;
    const device uchar* Sg = gs + (size_t)e * I * NG;
    const device uchar* Su = us + (size_t)e * I * NG;
    const float K22 = 4194304.0f;
    float gsc = gg[e] * K22, usc = ug[e] * K22;
    for (int r = 0; r < RPS; ++r) {
        int row = row0 + r;
        float ag = 0.f, au = 0.f;
        #pragma unroll
        for (int i = 0; i < GPL; ++i) {
            int g = lane + 32 * i;
            if (g < NG) {
                size_t o = (size_t)row * NG + g;
                ag += e4m3s(Sg[o]) * dot16_fp4(Wg[o], xr + i * 16);
                au += e4m3s(Su[o]) * dot16_fp4(Wu[o], xr + i * 16);
            }
        }
        ag = simd_sum(ag); au = simd_sum(au);
        if (lane == 0) {
            float G = bf16r(ag * gsc), U = bf16r(au * usc);
            float v = precise::tanh(G / 4.f) * 4.f * (1.f / (1.f + precise::exp(-G))) * precise::tanh(U / 25.f) * 25.f;
            h[k * I + row] = bf16r(v);
        }
    }
"""

# ---------------- NVFP4 down + weighted combine ----------------
# h: [K, I] f32; idx [K]; rw [K] f32; dw [E, D, I/8] u32; ds [E, D, I/16] u8; dg [E] f32 -> out [D] f32
NVFP4_DOWN_SRC = r"""
    constexpr int NG = I / 16;
    constexpr int ITEMS = K * NG;
    constexpr int TPL = (ITEMS + 31) / 32;
    threadgroup half hs[K * I];
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint tid = sg * 32 + lane;
    for (uint t = tid; t < K * I; t += NSG * 32) hs[t] = half(h[t]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int row0 = (threadgroup_position_in_grid.x * NSG + sg) * RPS;
    const float K22 = 4194304.0f;
    for (int r = 0; r < RPS; ++r) {
        int row = row0 + r;
        float acc = 0.f;
        #pragma unroll
        for (int t = 0; t < TPL; ++t) {
            int it = lane + 32 * t;
            if (it < ITEMS) {
                int kk = it / NG, g = it % NG;
                int e = idx[kk];
                size_t o = ((size_t)e * D + row) * NG + g;
                float f = rw[kk] * dg[e] * K22 * e4m3s(ds[o]);
                acc += f * dot16_fp4_h(((const device uint2*)dw)[o], hs + kk * I + g * 16);
            }
        }
        acc = simd_sum(acc);
        if (lane == 0) out[row] = acc;
    }
"""

# ---------------- MXFP8 variants (g32; 8 u32 per group) ----------------
# per lane unit = one u32 (4 weights); scale index = u/8
MXFP8_GU_SRC = r"""
    constexpr int NU = D / 4;           // u32 per row
    constexpr int UPL = (NU + 31) / 32;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint k = threadgroup_position_in_grid.y;
    int e = idx[k];
    int row0 = (threadgroup_position_in_grid.x * NSG + sg) * RPS;
    float xr[UPL * 4];
    #pragma unroll
    for (int i = 0; i < UPL; ++i) {
        int u = lane + 32 * i;
        #pragma unroll
        for (int j = 0; j < 4; ++j) xr[i * 4 + j] = (u < NU) ? x[u * 4 + j] : 0.f;
    }
    const device uint* Wg = gw + (size_t)e * I * NU;
    const device uint* Wu = uw + (size_t)e * I * NU;
    const device uchar* Sg = gs + (size_t)e * I * (D / 32);
    const device uchar* Su = us + (size_t)e * I * (D / 32);
    for (int r = 0; r < RPS; ++r) {
        int row = row0 + r;
        float ag = 0.f, au = 0.f;
        #pragma unroll
        for (int i = 0; i < UPL; ++i) {
            int u = lane + 32 * i;
            if (u < NU) {
                size_t so = (size_t)row * (D / 32) + u / 8;
                ag += exp2(float(Sg[so]) - 127.f + 8.f) * dot4_fp8(Wg[(size_t)row * NU + u], xr + i * 4);
                au += exp2(float(Su[so]) - 127.f + 8.f) * dot4_fp8(Wu[(size_t)row * NU + u], xr + i * 4);
            }
        }
        ag = simd_sum(ag); au = simd_sum(au);
        if (lane == 0) {
            float G = bf16r(ag), U = bf16r(au);
            float v = precise::tanh(G / 4.f) * 4.f * (1.f / (1.f + precise::exp(-G))) * precise::tanh(U / 25.f) * 25.f;
            h[k * I + row] = bf16r(v);
        }
    }
"""

MXFP8_DOWN_SRC = r"""
    constexpr int NU = I / 4;
    constexpr int ITEMS = K * NU;
    constexpr int TPL = (ITEMS + 31) / 32;
    threadgroup half hs[K * I];
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint tid = sg * 32 + lane;
    for (uint t = tid; t < K * I; t += NSG * 32) hs[t] = half(h[t]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int row0 = (threadgroup_position_in_grid.x * NSG + sg) * RPS;
    for (int r = 0; r < RPS; ++r) {
        int row = row0 + r;
        float acc = 0.f;
        for (int t = 0; t < TPL; ++t) {
            int it = lane + 32 * t;
            if (it < ITEMS) {
                int kk = it / NU, u = it % NU;
                int e = idx[kk];
                size_t ro = (size_t)e * D + row;
                float f = rw[kk] * exp2(float(ds[ro * (I / 32) + u / 8]) - 127.f + 8.f);
                acc += f * dot4_fp8_h(dw[ro * NU + u], hs + kk * I + u * 4);
            }
        }
        acc = simd_sum(acc);
        if (lane == 0) out[row] = acc;
    }
"""

_k = {}
def _kern(name, src, inputs):
    if name not in _k:
        _k[name] = mx.fast.metal_kernel(name=name, input_names=inputs, output_names=["h" if "gu" in name else "out"],
                                        source=src, header=HEADER)
    return _k[name]

GU_NSG, GU_RPS = 4, 4
DN_NSG, DN_RPS = 8, 2

def gate_up(x, idx, gw, gs, gg, uw, us, ug, mode="nvfp4"):
    E, I, _ = gw.shape
    D = x.shape[-1]
    K = idx.shape[-1]
    if mode == "nvfp4":
        kern = _kern("ink_gu_nvfp4", NVFP4_GU_SRC, ["x", "idx", "gw", "gs", "gg", "uw", "us", "ug"])
        ins = [x, idx, gw, gs, gg, uw, us, ug]
    else:
        kern = _kern("ink_gu_mxfp8", MXFP8_GU_SRC, ["x", "idx", "gw", "gs", "uw", "us"])
        ins = [x, idx, gw, gs, uw, us]
    tg = I // (GU_NSG * GU_RPS)
    return kern(inputs=ins, template=[("D", D), ("I", I), ("NSG", GU_NSG), ("RPS", GU_RPS)],
                grid=(tg * GU_NSG * 32, K, 1), threadgroup=(GU_NSG * 32, 1, 1),
                output_shapes=[(K, I)], output_dtypes=[mx.float32])[0]

def down(h, idx, rw, dw, ds, dg, mode="nvfp4"):
    E, D, _ = dw.shape
    K, I = h.shape
    if mode == "nvfp4":
        kern = _kern("ink_dn_nvfp4", NVFP4_DOWN_SRC, ["h", "idx", "rw", "dw", "ds", "dg"])
        ins = [h, idx, rw, dw, ds, dg]
    else:
        kern = _kern("ink_dn_mxfp8", MXFP8_DOWN_SRC, ["h", "idx", "rw", "dw", "ds"])
        ins = [h, idx, rw, dw, ds]
    tg = D // (DN_NSG * DN_RPS)
    return kern(inputs=ins, template=[("D", D), ("I", I), ("K", K), ("NSG", DN_NSG), ("RPS", DN_RPS)],
                grid=(tg * DN_NSG * 32, 1, 1), threadgroup=(DN_NSG * 32, 1, 1),
                output_shapes=[(D,)], output_dtypes=[mx.float32])[0]

NVFP4_GU2_SRC = r"""
    constexpr int NG = D / 16;
    constexpr int NB = (NG + 31) / 32;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint k = threadgroup_position_in_grid.y;
    int e = idx[k];
    int row0 = (threadgroup_position_in_grid.x * NSG + sg) * R;
    const device uint2* Wg = (const device uint2*)gw + ((size_t)e * I + row0) * NG;
    const device uint2* Wu = (const device uint2*)uw + ((size_t)e * I + row0) * NG;
    const device uchar* Sg = gs + ((size_t)e * I + row0) * NG;
    const device uchar* Su = us + ((size_t)e * I + row0) * NG;
    float ag[R] = {0.f}, au[R] = {0.f};
    float xr[16];
    for (int b = 0; b < NB; ++b) {
        int g = b * 32 + lane;
        if (g < NG) {
            load16(x + g * 16, xr);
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
        if (lane == 0) {
            G = bf16r(G * gsc); U = bf16r(U * usc);
            float v = precise::tanh(G / 4.f) * 4.f * (1.f / (1.f + precise::exp(-G))) * precise::tanh(U / 25.f) * 25.f;
            h[k * I + row0 + r] = bf16r(v);
        }
    }
"""

NVFP4_DN2_SRC = r"""
    constexpr int NG = I / 16;
    constexpr int ITEMS = K * NG;
    constexpr int NB = (ITEMS + 31) / 32;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int row0 = (threadgroup_position_in_grid.x * NSG + sg) * R;
    float acc[R] = {0.f};
    float xr[16];
    const float K22 = 4194304.0f;
    for (int b = 0; b < NB; ++b) {
        int it = b * 32 + lane;
        if (it < ITEMS) {
            int kk = it / NG, g = it - kk * NG;
            int e = idx[kk];
            load16(h + kk * I + g * 16, xr);
            float f = rw[kk] * dg[e] * K22;
            size_t o = ((size_t)e * D + row0) * NG + g;
            #pragma unroll
            for (int r = 0; r < R; ++r)
                acc[r] += f * e4m3s(ds[o + r * NG]) * dot16_fp4(((const device uint2*)dw)[o + r * NG], xr);
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = simd_sum(acc[r]);
        if (lane == 0) out[row0 + r] = v;
    }
"""

def gate_up2(x, idx, gw, gs, gg, uw, us, ug, nsg=2, R=4):
    E, I, _ = gw.shape; D = x.shape[-1]; K = idx.shape[-1]
    kern = _kern("ink_gu2_nvfp4", NVFP4_GU2_SRC, ["x", "idx", "gw", "gs", "gg", "uw", "us", "ug"])
    return kern(inputs=[x, idx, gw, gs, gg, uw, us, ug], template=[("D", D), ("I", I), ("NSG", nsg), ("R", R)],
                grid=(I // (nsg * R) * nsg * 32, K, 1), threadgroup=(nsg * 32, 1, 1),
                output_shapes=[(K, I)], output_dtypes=[mx.float32])[0]

def down2(h, idx, rw, dw, ds, dg, nsg=2, R=4):
    E, D, _ = dw.shape; K, I = h.shape
    kern = _kern("ink_dn2_nvfp4", NVFP4_DN2_SRC, ["h", "idx", "rw", "dw", "ds", "dg"])
    return kern(inputs=[h, idx, rw, dw, ds, dg], template=[("D", D), ("I", I), ("K", K), ("NSG", nsg), ("R", R)],
                grid=(D // (nsg * R) * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
                output_shapes=[(D,)], output_dtypes=[mx.float32])[0]
