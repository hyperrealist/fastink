"""Candidate experts kernels (decode), benchmarked by tools/experts_bench.py."""
import mlx.core as mx
from fastink import kern as K
from fastink.kern import kernel, D, TOPK, DN_NVFP4_SRC, DN_MXFP8_SRC, DN_EPI

# gate/up nvfp4, half-simdgroup per row: 144 groups = 16 lanes x 9, no idle lanes.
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
    #pragma unroll(UNR)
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

# gate/up nvfp4, quarter-simdgroup per row: 8 lanes x 18 groups, 4 rows per simdgroup pass.
GU_NVFP4_Q8 = r"""
    constexpr int NG = D / 16, NI = NG / 8;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint k = threadgroup_position_in_grid.y;
    uint q = lane >> 3, j = lane & 7;
""" + TOPK + r"""
    int row0 = (threadgroup_position_in_grid.x * NSG + sg) * 4 * R;
    const device uint2* Wg = (const device uint2*)gw + ((size_t)e * I + row0 + q) * NG + j;
    const device uint2* Wu = (const device uint2*)uw + ((size_t)e * I + row0 + q) * NG + j;
    const device uchar* Sg = gs + ((size_t)e * I + row0 + q) * NG + j;
    const device uchar* Su = us + ((size_t)e * I + row0 + q) * NG + j;
    float ag[R], au[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) { ag[r] = 0.f; au[r] = 0.f; }
    float xr[16];
    #pragma unroll(UNR)
    for (int i = 0; i < NI; ++i) {
        int g = i * 8;
        load16b(x + (g + j) * 16, xr);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            ag[r] += e4m3s(Sg[4 * r * NG + g]) * dot16_fp4(Wg[4 * r * NG + g], xr);
            au[r] += e4m3s(Su[4 * r * NG + g]) * dot16_fp4(Wu[4 * r * NG + g], xr);
        }
    }
    const float K22 = 4194304.0f;
    float gsc = gg[e] * K22, usc = ug[e] * K22;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float G = ag[r], U = au[r];
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) { G += simd_shuffle_xor(G, o); U += simd_shuffle_xor(U, o); }
        if (j == 0) h[k * I + row0 + 4 * r + q] = bfloat16_t(softcap_swiglu(bf16r(G * gsc), bf16r(U * usc)));
    }
"""


# down nvfp4 with h staged in threadgroup memory (bf16, 18 KB)
DN_NVFP4_TG = r"""
    constexpr int NG = I / 16, ITEMS = K * NG, NB = (ITEMS + 31) / 32;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint tid = thread_position_in_threadgroup.x;
    threadgroup uint4 hs[K * I / 8];
    for (uint i = tid; i < K * I / 8; i += NSG * 32) hs[i] = ((const device uint4*)h)[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int row0 = (threadgroup_position_in_grid.x * NSG + sg) * R;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    float xr[16];
    const float K22 = 4194304.0f;
    for (int b = 0; b < NB; ++b) {
        int it = b * 32 + lane;
        if (it < ITEMS) {
            int kk = it / NG, g = it - kk * NG;
            int e = sel[kk];
            #pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                uint4 v = hs[(kk * I + g * 16) / 8 + jj];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    xr[8*jj + 2*i] = as_type<float>(v[i] << 16);
                    xr[8*jj + 2*i + 1] = as_type<float>(v[i] & 0xffff0000u);
                }
            }
            float f = rw[kk] * dg[e] * K22;
            size_t o = ((size_t)e * D + row0) * NG + g;
            #pragma unroll
            for (int r = 0; r < R; ++r)
                acc[r] += f * e4m3s(ds[o + r * NG]) * dot16_fp4(((const device uint2*)dw)[o + r * NG], xr);
        }
    }
    uint s = 0, rg = sg;  // DN_EPI expects the split layout; these variants use S = 1
""" + DN_EPI

# down nvfp4, 32 inputs per item (uint4 weight loads, 2 scales)
DN_NVFP4_W32 = r"""
    constexpr int NG = I / 16, NC = NG / 2, ITEMS = K * NC, NB = (ITEMS + 31) / 32;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int row0 = (threadgroup_position_in_grid.x * NSG + sg) * R;
    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    float xa[16], xb[16];
    const float K22 = 4194304.0f;
    for (int b = 0; b < NB; ++b) {
        int it = b * 32 + lane;
        if (it < ITEMS) {
            int kk = it / NC, c = it - kk * NC;
            int e = sel[kk];
            load16b(h + kk * I + c * 32, xa);
            load16b(h + kk * I + c * 32 + 16, xb);
            float f = rw[kk] * dg[e] * K22;
            size_t o = ((size_t)e * D + row0) * NG + 2 * c;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                uint4 w = ((const device uint4*)(((const device uint2*)dw) + o + r * NG))[0];
                ushort s2 = *((const device ushort*)(ds + o + r * NG));
                acc[r] += f * (e4m3s(s2 & 0xffu) * dot16_fp4(w.xy, xa) + e4m3s(s2 >> 8) * dot16_fp4(w.zw, xb));
            }
        }
    }
    uint s = 0, rg = sg;  // DN_EPI expects the split layout; these variants use S = 1
""" + DN_EPI


# gate/up mxfp8, half-simdgroup per row: 2304 B = 16 lanes x 16 B x 9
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


def experts_v(x, sel, rw, sw, cst, cw, resid, mode, gu="h16", nsg=4, R=2, unr=1, dn_cfg=(9, 4, 3), dn="base"):
    if mode != "nvfp4":
        if gu != "h16":
            return K.experts(x, sel, rw, sw, cst, cw, resid, mode)
        g, u = sw.gate_proj, sw.up_proj
        I = g.weight.shape[1]
        kg = kernel("ink_gu_mxfp8_h16", ["x", "sel", "gw", "gs", "uw", "us"], ["h"], GU_MXFP8_H16)
        h = kg(inputs=[x, sel, g.weight, g.scales, u.weight, u.scales],
               template=[("D", D), ("I", I), ("NSG", nsg), ("R", R)],
               grid=(I // (nsg * 2 * R) * nsg * 32, 8, 1), threadgroup=(nsg * 32, 1, 1),
               output_shapes=[(8, I)], output_dtypes=[mx.bfloat16])[0]
        return K.experts_down(h, sel, rw, sw, cst, cw, resid, mode) if hasattr(K, "experts_down") else _dn_mx(h, sel, rw, sw, cst, cw, resid)
    g, u, d = sw.gate_proj, sw.up_proj, sw.down_proj
    E, I, _ = g.weight.shape
    src, rows_per_sg = {"h16": (GU_NVFP4_H16, 2), "q8": (GU_NVFP4_Q8, 4)}[gu]
    kg = kernel(f"ink_gu_nvfp4_{gu}", ["x", "sel", "gw", "gs", "gg", "uw", "us", "ug"], ["h"], src)
    rows_tg = nsg * rows_per_sg * R
    h = kg(inputs=[x, sel, g.weight, g.scales, g.weight_scale_2, u.weight, u.scales, u.weight_scale_2],
           template=[("D", D), ("I", I), ("NSG", nsg), ("R", R), ("UNR", unr)],
           grid=(I // rows_tg * nsg * 32, 8, 1), threadgroup=(nsg * 32, 1, 1),
           output_shapes=[(8, I)], output_dtypes=[mx.bfloat16])[0]
    dsrc = {"base": DN_NVFP4_SRC, "tg": DN_NVFP4_TG, "w32": DN_NVFP4_W32}[dn]
    kd = kernel(f"ink_dn_nvfp4_{dn}", ["h", "sel", "rw", "dw", "ds", "dg", "cst", "cw", "resid"], ["out"], dsrc)
    n2, R2, S2 = (*dn_cfg, 1)[:3] if dn == "base" else (*dn_cfg[:2], 1)
    return kd(inputs=[h, sel, rw, d.weight, d.scales, d.weight_scale_2, cst, cw, resid],
              template=[("D", D), ("I", I), ("K", 8), ("NSG", n2), ("R", R2), ("S", S2)],
              grid=(D // (n2 // S2 * R2) * n2 * 32, 1, 1), threadgroup=(n2 * 32, 1, 1),
              output_shapes=[(D,)], output_dtypes=[mx.float32])[0]


def _dn_mx(h, sel, rw, sw, cst, cw, resid, dn_cfg=(2, 4)):
    d = sw.down_proj
    I = h.shape[1]
    kd = kernel("ink_dn_mxfp8", ["h", "sel", "rw", "dw", "ds", "cst", "cw", "resid"], ["out"], DN_MXFP8_SRC)
    n2, R2 = dn_cfg
    return kd(inputs=[h, sel, rw, d.weight, d.scales, cst, cw, resid],
              template=[("D", D), ("I", I), ("K", 8), ("NSG", n2), ("R", R2), ("S", 1)],
              grid=(D // (n2 * R2) * n2 * 32, 1, 1), threadgroup=(n2 * 32, 1, 1),
              output_shapes=[(D,)], output_dtypes=[mx.float32])[0]
