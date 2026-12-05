"""Fused prefill attention for Inkling 2 (both layer kinds), one Metal kernel.

Each query of a prefill chunk attends causally to keys [0, S) (the chunk is the last L),
optionally only to its last `sliding` keys (sliding layers: 1024), with an additive
relative-position bias for backward distances < rel_extent and a per-query sink logit
(an extra zero key/value with its own logit).

Stock mlx-vlm builds a [1, H, L, S] additive mask, concatenates the sink column and a
zero K/V row, then calls SDPA over every key. Here, nothing that size is materialised:
  * the bias comes from a [rows, rel_extent] table (one small matmul),
  * key tiles entirely beyond the band skip the per-element bias/mask work, so a global
    layer's far keys cost a plain flash-attention pass,
  * a sliding row block only visits its own window (~rel_extent + BQ/G keys),
  * global layers read the k8v8 QSinkCache directly (int8 -> half in threadgroup memory).

Layout: GQA query heads are flattened into rows in (position, head) order, row = i*G + g,
so one K/V tile load serves all G heads of a KV head. A threadgroup is WM simdgroups x 8
rows; QK^T and PV use 8x8 simdgroup matrices with fp32 accumulation and an online exp2
softmax. When a chunk has too few row blocks to fill the GPU, the key range is split
over `ns` threadgroups and the partial (max, sum, output) are merged in MLX.

Measured on M1 Max (see HARDWARE.md): 7.1 TFLOP/s on far tiles (MLX's own fused fp16
SDPA: 7.6, without lse output, GQA reuse or int8 input).
"""
import math

import mlx.core as mx

from fastink.kern import C4H

HEADER = r"""
#include <metal_simdgroup_matrix>
""" + C4H

NS_KEYS = 1024  # min keys per split when splitting the key range

SRC = r"""
    constexpr int D = 128, BQ = 8 * WM, NT = 32 * WM, LD = D + 8, NJ = BK / 8;
    threadgroup half Ks[BK * LD];
    threadgroup half Vs[BK * LD];
    threadgroup float ksh[BK];

    const int S = p[0], L = p[1], R = p[2], cap = p[3], per = p[4];
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const int qb = threadgroup_position_in_grid.x, kv = threadgroup_position_in_grid.y;
    const int sp = threadgroup_position_in_grid.z;
    const int r0 = qb * BQ, rl = min(R, r0 + BQ) - 1;
    const int qoff = S - L;                       // key index of query 0
    const int qmin = qoff + r0 / G, qmax = qoff + rl / G;
    const int klo = SL ? max(0, qmin - SL + 1) : 0;
    const int k0 = klo + sp * per, k1 = min(qmax + 1, k0 + per);
    const float scl = sc[0];

    const short qid = lane / 4;
    const short fm = (qid & 4) + ((lane / 2) % 4);
    const short fn = (qid & 2) * 2 + (lane % 2) * 2;
    const int row = r0 + sg * 8 + fm;
    const bool rv = row < R;
    const int rowc = rv ? row : R - 1;
    const int qpos = qoff + rowc / G;
    const device half* btr = bt + ((size_t)kv * R + rowc) * RE;

    simdgroup_matrix<half, 8, 8> Qm[16];
    simdgroup_matrix<float, 8, 8> Om[16];
    {
        const device half* qp = q + ((size_t)kv * R + rowc) * D + fn;
        _Pragma("clang loop unroll(full)")
        for (int d = 0; d < 16; ++d) {
            half2 v = rv ? *(const device half2*)(qp + d * 8) : half2(0.h);
            Qm[d].thread_elements()[0] = v.x;
            Qm[d].thread_elements()[1] = v.y;
            Om[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        }
    }
    float m = FIN ? float(sk[(size_t)kv * R + rowc]) * M_LOG2E_F : -1e30f;
    float l = (FIN && fn == 0) ? 1.f : 0.f;  // per-thread partial sums; the sink counted once per row

    for (int k = k0; k < k1; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = tid; e < BK * (D / 16); e += NT) {
            const int key = e / (D / 16), d16 = (e % (D / 16)) * 16, kk = k + key;
            const bool ok = kk < k1;
            threadgroup uint4* kd = (threadgroup uint4*)(Ks + key * LD + d16);
            threadgroup uint4* vd = (threadgroup uint4*)(Vs + key * LD + d16);
            if (KQ) {
                const device char* kb = (const device char*)kq + ((size_t)kv * cap + kk) * D + d16;
                const device char* vb = (const device char*)vq + ((size_t)kv * cap + kk) * D + d16;
                uint4 kc = ok ? *(const device uint4*)kb : uint4(0);
                uint4 vc = ok ? *(const device uint4*)vb : uint4(0);
                const float s = ok ? vs[((size_t)kv * cap + kk) * 4 + d16 / 32] : 0.f;
                // K: c4h is exact and cheaper (HARDWARE.md "Fused prefill attention kernel"); V's convert-and-scale stays
                kd[0] = uint4(as_type<uint2>(c4h(kc.x)), as_type<uint2>(c4h(kc.y)));
                kd[1] = uint4(as_type<uint2>(c4h(kc.z)), as_type<uint2>(c4h(kc.w)));
                vd[0] = uint4(as_type<uint2>(half4(float4(as_type<char4>(vc.x)) * s)), as_type<uint2>(half4(float4(as_type<char4>(vc.y)) * s)));
                vd[1] = uint4(as_type<uint2>(half4(float4(as_type<char4>(vc.z)) * s)), as_type<uint2>(half4(float4(as_type<char4>(vc.w)) * s)));
            } else {
                const device uint4* kb = (const device uint4*)((const device half*)kq + ((size_t)kv * cap + kk) * D + d16);
                const device uint4* vb = (const device uint4*)((const device half*)vq + ((size_t)kv * cap + kk) * D + d16);
                kd[0] = ok ? kb[0] : uint4(0);
                kd[1] = ok ? kb[1] : uint4(0);
                vd[0] = ok ? vb[0] : uint4(0);
                vd[1] = ok ? vb[1] : uint4(0);
            }
        }
        if (tid < BK) {
            const int kk = k + tid;
            ksh[tid] = KQ ? ((kk < k1) ? ks[(size_t)kv * cap + kk] * scl : 0.f) : scl;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> Sm[NJ];
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < NJ; ++j) {
            Sm[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
            _Pragma("clang loop unroll(full)")
            for (int d = 0; d < 16; ++d) {
                simdgroup_matrix<half, 8, 8> Kf;
                simdgroup_load(Kf, Ks + j * 8 * LD + d * 8, LD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(Sm[j], Qm[d], Kf, Sm[j]);
            }
        }
        // a tile needs per-element work if any key is within RE of the block's first query
        // (bias / causal / window) or past the slice end
        const bool band = (k + BK - 1 > qmin - RE) || (k + BK > k1);
        float mx_ = m;
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < NJ; ++j) {
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < 2; ++c) {
                const int col = j * 8 + fn + c;
                float s = Sm[j].thread_elements()[c] * ksh[col];
                if (band) {
                    const int kk = k + col, dist = qpos - kk;
                    const bool ok = kk < k1 && dist >= 0 && (SL == 0 || dist < SL);
                    s = ok ? s + (dist < RE ? float(btr[dist]) * M_LOG2E_F : 0.f) : -INFINITY;
                }
                Sm[j].thread_elements()[c] = s;
                mx_ = max(mx_, s);
            }
        }
        mx_ = max(mx_, simd_shuffle_xor(mx_, 1));
        mx_ = max(mx_, simd_shuffle_xor(mx_, 8));
        const float fac = fast::exp2(m - mx_);
        m = mx_;
        float ls = 0.f;
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < NJ; ++j) {
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < 2; ++c) {
                float pv = fast::exp2(Sm[j].thread_elements()[c] - m);
                Sm[j].thread_elements()[c] = pv;
                ls += pv;
            }
        }
        l = l * fac + ls;
        _Pragma("clang loop unroll(full)")
        for (int d = 0; d < 16; ++d) {
            Om[d].thread_elements()[0] *= fac;
            Om[d].thread_elements()[1] *= fac;
        }
        _Pragma("clang loop unroll(full)")
        for (int d = 0; d < 16; ++d) {
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < NJ; ++j) {
                simdgroup_matrix<half, 8, 8> Vf;
                simdgroup_load(Vf, Vs + j * 8 * LD + d * 8, LD);
                simdgroup_multiply_accumulate(Om[d], Sm[j], Vf, Om[d]);
            }
        }
    }
    l += simd_shuffle_xor(l, 1);
    l += simd_shuffle_xor(l, 8);
    if (rv) {
        if (FIN) {
            const int i = row / G, g = row % G;
            device half* op = (device half*)o + (((size_t)i * KVH + kv) * G + g) * D + fn;
            const float il = 1.f / l;
            _Pragma("clang loop unroll(full)")
            for (int d = 0; d < 16; ++d)
                *(device half2*)(op + d * 8) = half2(float2(Om[d].thread_elements()[0], Om[d].thread_elements()[1]) * il);
        } else {
            const size_t idx = ((size_t)sp * KVH + kv) * R + row;
            device float* op = (device float*)o + idx * D + fn;
            _Pragma("clang loop unroll(full)")
            for (int d = 0; d < 16; ++d)
                *(device float2*)(op + d * 8) = float2(Om[d].thread_elements()[0], Om[d].thread_elements()[1]);
            if (fn == 0) {
                mo[idx] = m * M_LN2_F;
                lo[idx] = l;
            }
        }
    }
"""

_kern = None


def _kernel():
    global _kern
    if _kern is None:
        _kern = mx.fast.metal_kernel(name="ink_band_attn",
                                     input_names=["q", "kq", "ks", "vq", "vs", "bt", "sk", "p", "sc"],
                                     output_names=["o", "mo", "lo"], source=SRC, header=HEADER)
    return _kern


def band_attention(q, r, rel_proj, sinks, k, v, S, scale, sliding=0, rel_extent=1024, ks=None, vs=None,
                   WM=8, BK=32, ns=None):
    """Causal attention of a prefill chunk against keys [0, S), the chunk being the last L.
    q: [1, H, L, 128]; r: [1, L, H, d_rel]; rel_proj: [d_rel, rel_extent]; sinks: [1, L, H].
    k, v: fp16 [KV, cap, 128], or (with ks, vs) the k8v8 QSinkCache buffers kq/vq/ks/vs.
    sliding > 0 limits each query to its last `sliding` keys. Returns [1, L, H*128] in q.dtype."""
    _, H, L, Dh = q.shape
    kvh, cap = k.shape[0], k.shape[1]
    G = H // kvh
    R = G * L
    BQ = 8 * WM
    nqb = -(-R // BQ)
    # row order (kv, i, g)
    qf = q.reshape(kvh, G, L, Dh).transpose(0, 2, 1, 3).reshape(kvh, R, Dh).astype(mx.float16)
    rel = r[0].reshape(L, kvh, G, -1).transpose(1, 0, 2, 3).reshape(kvh * R, -1)
    bt = (rel.astype(mx.float16) @ rel_proj.astype(mx.float16)).reshape(kvh, R, rel_extent)
    sk = sinks[0].reshape(L, kvh, G).transpose(1, 0, 2).reshape(kvh, R).astype(mx.float32)
    span = (sliding + -(-BQ // G)) if sliding else S  # keys one row block can see
    if ns is None:
        ns = max(1, min(-(-256 // (nqb * kvh)), span // NS_KEYS))
    per = -(-(-(-span // ns)) // BK) * BK
    ns = -(-span // per)
    quant = ks is not None
    if not quant:
        ks = vs = sk  # unused
    p = mx.array([S, L, R, cap, per], mx.int32)
    sc = mx.array([scale * math.log2(math.e)], mx.float32)
    fin = ns == 1
    outs = _kernel()(
        inputs=[qf, k, ks, v, vs, bt, sk, p, sc],
        template=[("WM", WM), ("BK", BK), ("G", G), ("KQ", int(quant)), ("SL", sliding),
                  ("RE", rel_extent), ("FIN", int(fin)), ("KVH", kvh)],
        grid=(nqb * 32 * WM, kvh, ns), threadgroup=(32 * WM, 1, 1),
        output_shapes=[(L, H * Dh), (1,), (1,)] if fin else [(ns, kvh, R, Dh), (ns, kvh, R), (ns, kvh, R)],
        output_dtypes=[mx.float16, mx.float32, mx.float32] if fin else [mx.float32] * 3)
    if fin:
        return outs[0][None].astype(q.dtype)
    o, mo, lo = outs
    m = mx.maximum(mo.max(axis=0), sk)
    w = mx.exp(mo - m)
    l = (lo * w).sum(axis=0) + mx.exp(sk - m)
    acc = (o * w[..., None]).sum(axis=0) / l[..., None]          # [KV, R, D], rows (i, g)
    out = acc.reshape(kvh, L, G, Dh).transpose(1, 0, 2, 3).reshape(1, L, H * Dh)
    return out.astype(q.dtype)
