"""qsa3: QSA prefill attention (chunks at past >= 2,048) as two kernels, a score kernel (S) and a softmax + PV kernel
(P), meant to be bit-exact against stock mlx-vlm 0.8.3 and fastq4/qsa.py. Kernel sources from
bench/2026-12-12-q4-qsa3/qsa3.py (Stage 1, exact 6/6; kernel alone 1.31x / 1.39x / 1.44x and whole-machine J per call
0.76 / 0.72 / 0.70 at past 2k / 30k / 120k, 9a0eccd), with two changes, both integer indexing only:
- the K and V base pointers come from the inputs' strides (as fastq4/kvprealloc.py's strided kernels), so the
  kernels read kvprealloc's preallocated cache views in place;
- run-time Q_LEN variants (as fastq4/qsalen.py): `const int Q_LEN = int(query_ends_shape[1]);` first, Q_LEN dropped
  from the template, used for chunk lengths outside qsalen.TPL_LENS when qsalen is installed.

S: one threadgroup per (query, KV head), NSG SIMD groups; each key row read once for the KV head's 8 query heads;
   scores by fp32 simdgroup MMA (8x8x8 = a sequential fma chain from C = 0, the stock per-lane partial over 8 dims),
   the 32 lane-chunk partials summed in simd_sum's xor-butterfly order. Output: f32 scratch
   [batch][query][kv head][slot 0..SELECTED_LENGTH+7][8 heads].
P: fastq4/qsa.py's partition and arithmetic (32 SIMD groups x 32 lanes, positions g, g + 32, ..., online softmax, PV as
   o * factor + e * v, the same combine), HPG query heads per threadgroup, scores read from S's scratch, V rows read as
   packed bf16 and converted at use.
Scratch per call: batch * Q_LEN * KV heads * (SELECTED_LENGTH + 8) * 8 * 4 bytes (269.5 MB at a 2,048 chunk), freed
after P (MLX's buffer cache keeps it for the next call).

install(): after fastq4/kvprealloc.py's install (stack.install(..., qsa3=True)). Calls that reach qsa.py's kernel
(qsaskip routes past >= topk * block_size there) come here; those with fewer than MIN_Q queries, another GQA factor,
head size or dtype go to the previous function unchanged. K and V: kvprealloc's views as they are, anything else
made contiguous (the strided formula then equals the contiguous one). Ordering: S takes the copied queries and P takes
S's scores, so both read after kvprealloc's in-place chunk write (the hazard rule: every reader takes an output of
the write).
"""
from functools import lru_cache

import mlx.core as mx
from mlx_vlm.models.qwen4_exp import qsa_kernel as QK

from fastq4 import kvprealloc, qsa

HDR = "#include <metal_simdgroup>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n"
RT_LINE = "    const int Q_LEN = int(query_ends_shape[1]);\n"
NSG, HPG, MIN_Q = 8, 2, 2
STATS = {"calls": 0, "view": 0, "contig": 0, "tpl": 0, "rt": 0, "fall": 0, "rows": 0}
_prev = {}

S_SRC = r"""
    uint row = threadgroup_position_in_grid.y;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    constexpr int GQA = NUM_Q_HEADS / NUM_KV_HEADS;   // 8
    constexpr int NT = SELECTED_LENGTH / 8;
    constexpr int SL2 = SELECTED_LENGTH + 8;
    threadgroup float qs[GQA * D_SIZE];
    int kvh = int(row % NUM_KV_HEADS);
    int t = int(row / NUM_KV_HEADS);
    int query_idx = t % Q_LEN;
    int batch_idx = t / Q_LEN;
    int key_length = int(k_size[0]);
    int query_end = int(query_ends[batch_idx * Q_LEN + query_idx]);
    float s = float(scale[0]);
    for (int i = int(sg) * 32 + int(lane); i < GQA * D_SIZE; i += NSG * 32) {
        int h = i / D_SIZE;
        int d = i - h * D_SIZE;
        qs[i] = s * static_cast<float>(
            queries[((batch_idx * NUM_Q_HEADS + kvh * GQA + h) * Q_LEN + query_idx) * D_SIZE + d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    short qid = short(lane) / 4;
    short fm = (qid & 4) + ((short(lane) / 2) % 4);
    short fn = (qid & 2) * 2 + (short(lane) % 2) * 2;
    const device T* kb = keys + ((int64_t)batch_idx * keys_strides[0] + (int64_t)kvh * keys_strides[1]);
    int boff = (batch_idx * Q_LEN + query_idx) * TOPK_BLOCKS;
    device float* sc = scores + ((batch_idx * Q_LEN + query_idx) * NUM_KV_HEADS + kvh) * SL2 * GQA;
    simdgroup_float8x8 Z = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    for (int tile = int(sg); tile <= NT; tile += NSG) {
        int slot = tile * 8 + fm;
        int key_pos;
        bool valid;
        if (tile < NT) {
            int bslot = slot / BLOCK_SIZE;
            int bi = int(block_indices[boff + bslot]);
            key_pos = bi * BLOCK_SIZE + (slot - bslot * BLOCK_SIZE);
            valid = bi >= 0 && key_pos < key_length && key_pos < query_end;
        } else {
            key_pos = (query_end / BLOCK_SIZE) * BLOCK_SIZE + fm;
            valid = key_pos < query_end && key_pos < key_length;
        }
        const device uint* kr = (const device uint*)(kb + (valid ? key_pos : 0) * D_SIZE + fn);
#define FQ4_P(l, out2) {                                                   \
            simdgroup_float8x8 A, B, C;                                    \
            uint w = kr[(l) * 4];                                          \
            A.thread_elements()[0] = as_type<float>(w << 16);              \
            A.thread_elements()[1] = as_type<float>(w & 0xffff0000u);      \
            simdgroup_load(B, qs + (l) * 8, D_SIZE, ulong2(0, 0), true);   \
            simdgroup_multiply_accumulate(C, A, B, Z);                     \
            out2 = float2(C.thread_elements()[0], C.thread_elements()[1]); }
        float2 s8[4];
        for (int a = 0; a < 4; ++a) {
            float2 p0, p1, p2, p3, p4, p5, p6, p7;
            FQ4_P(8 * a + 0, p0) FQ4_P(8 * a + 1, p1) FQ4_P(8 * a + 2, p2) FQ4_P(8 * a + 3, p3)
            FQ4_P(8 * a + 4, p4) FQ4_P(8 * a + 5, p5) FQ4_P(8 * a + 6, p6) FQ4_P(8 * a + 7, p7)
            s8[a] = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
        }
        float2 score = (s8[0] + s8[1]) + (s8[2] + s8[3]);
        device float* dst = sc + slot * GQA + fn;
        dst[0] = score.x;
        dst[1] = score.y;
    }
"""

P_SRC = r"""
    uint row_idx = threadgroup_position_in_grid.y;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int v_per_thread = D_SIZE / BD;
    constexpr int GROUPS = NUM_Q_HEADS / HPG;
    constexpr int GQA = NUM_Q_HEADS / NUM_KV_HEADS;
    constexpr int SL2 = SELECTED_LENGTH + 8;
    typedef float U;
#define FQ4_BF(w, j) as_type<float>(((j) & 1) ? ((w)[(j) / 2] & 0xffff0000u) : ((w)[(j) / 2] << 16))
    thread U o[HPG][v_per_thread];
    thread U max_score[HPG];
    thread U sum_exp_score[HPG];
    thread U fac[HPG];
    thread U ex[HPG];
    threadgroup U outputs[BN * BD];
    threadgroup U max_scores[HPG * BN];
    threadgroup U sum_exp_scores[HPG * BN];

    int key_length = int(k_size[0]);
    int grp = int(row_idx % GROUPS);
    int t = int(row_idx / GROUPS);
    int query_idx = t % Q_LEN;
    int batch_idx = t / Q_LEN;
    int q_head0 = grp * HPG;
    int kv_head_idx = q_head0 / GQA_FACTOR;
    int hh0 = q_head0 - kv_head_idx * GQA;
    int query_end = int(query_ends[batch_idx * Q_LEN + query_idx]);
    for (int h = 0; h < HPG; ++h) {
        for (int i = 0; i < v_per_thread; ++i) {
            o[h][i] = 0;
        }
        max_score[h] = -3.4028234663852886e38f;
        sum_exp_score[h] = 0;
    }
    const device float* sc =
        scores + ((batch_idx * Q_LEN + query_idx) * NUM_KV_HEADS + kv_head_idx) * SL2 * GQA + hh0;
    const device T* vbase =
        values + ((int64_t)batch_idx * values_strides[0] + (int64_t)kv_head_idx * values_strides[1]) + int(simd_lid) * v_per_thread;

    int blocks_offset = (batch_idx * Q_LEN + query_idx) * TOPK_BLOCKS;
    for (int selected_idx = int(simd_gid); selected_idx < SELECTED_LENGTH; selected_idx += BN) {
        int block_slot = selected_idx / BLOCK_SIZE;
        int block_offset = selected_idx - block_slot * BLOCK_SIZE;
        int block_idx = int(block_indices[blocks_offset + block_slot]);
        int key_pos = block_idx * BLOCK_SIZE + block_offset;
        bool valid = block_idx >= 0 && key_pos < key_length && key_pos < query_end;
        uint4 vw;
        if (valid) {
            vw = *(const device uint4*)(vbase + key_pos * D_SIZE);
        }
        for (int h = 0; h < HPG; ++h) {
            U score = valid ? sc[selected_idx * GQA + h] : -3.4028234663852886e38f;
            U new_max = max(max_score[h], score);
            U factor = fast::exp(max_score[h] - new_max);
            U exp_score = valid ? fast::exp(score - new_max) : U(0);
            max_score[h] = new_max;
            sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
            fac[h] = factor;
            ex[h] = exp_score;
        }
        if (valid) {
            for (int h = 0; h < HPG; ++h) {
                for (int j = 0; j < v_per_thread; ++j) {
                    o[h][j] = o[h][j] * fac[h] + ex[h] * FQ4_BF(vw, j);
                }
            }
        } else {
            for (int h = 0; h < HPG; ++h) {
                for (int j = 0; j < v_per_thread; ++j) {
                    o[h][j] *= fac[h];
                }
            }
        }
    }

    int tail_start = (query_end / BLOCK_SIZE) * BLOCK_SIZE;
    int tail_pos = tail_start + int(simd_gid);
    bool valid_tail = tail_pos < query_end && tail_pos < key_length;
    if (valid_tail) {
        uint4 vw = *(const device uint4*)(vbase + tail_pos * D_SIZE);
        for (int h = 0; h < HPG; ++h) {
            U score = sc[(SELECTED_LENGTH + int(simd_gid)) * GQA + h];
            U new_max = max(max_score[h], score);
            U factor = fast::exp(max_score[h] - new_max);
            U exp_score = fast::exp(score - new_max);
            max_score[h] = new_max;
            sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
            fac[h] = factor;
            ex[h] = exp_score;
        }
        for (int h = 0; h < HPG; ++h) {
            for (int j = 0; j < v_per_thread; ++j) {
                o[h][j] = o[h][j] * fac[h] + ex[h] * FQ4_BF(vw, j);
            }
        }
    }

    if (simd_lid == 0) {
        for (int h = 0; h < HPG; ++h) {
            max_scores[h * BN + simd_gid] = max_score[h];
            sum_exp_scores[h * BN + simd_gid] = sum_exp_score[h];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int h = 0; h < HPG; ++h) {
        U ms = max_scores[h * BN + simd_lid];
        U nm = simd_max(ms);
        U factor = fast::exp(ms - nm);
        U total_sum = simd_sum(sum_exp_scores[h * BN + simd_lid] * factor);
        for (int i = 0; i < v_per_thread; ++i) {
            outputs[simd_lid * BD + simd_gid] = o[h][i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            U r = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
            o[h][i] = total_sum == 0 ? U(0) : (r / total_sum);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (simd_lid == 0) {
            device T* optr =
                out + (((batch_idx * NUM_Q_HEADS + q_head0 + h) * Q_LEN + query_idx) * D_SIZE) +
                int(simd_gid) * v_per_thread;
            for (int i = 0; i < v_per_thread; ++i) {
                optr[i] = static_cast<T>(o[h][i]);
            }
        }
    }
"""


def _rt(src):
    assert "Q_LEN" in src and "query_ends_shape" not in src
    return RT_LINE + src


@lru_cache(maxsize=None)
def k_scores(nsg, rt):
    return mx.fast.metal_kernel(name=f"fq4_qsa3e_scores_n{nsg}{'_rq' if rt else ''}",
                                input_names=["queries", "keys", "block_indices", "query_ends", "scale", "k_size"],
                                output_names=["scores"], header=HDR, source=_rt(S_SRC) if rt else S_SRC,
                                ensure_row_contiguous=False)


@lru_cache(maxsize=None)
def k_pv(hpg, rt):
    return mx.fast.metal_kernel(name=f"fq4_qsa3e_pv_g{hpg}{'_rq' if rt else ''}",
                                input_names=["scores", "values", "block_indices", "query_ends", "k_size"],
                                output_names=["out"], header=HDR, source=_rt(P_SRC) if rt else P_SRC,
                                ensure_row_contiguous=False)


def _use_rt(n):
    from fastq4 import qsalen
    return bool(qsalen._orig) and n not in qsalen.TPL_LENS


def split_attention(queries, keys, values, block_indices, query_ends, *, scale, block_size, nsg=None, hpg=None,
                    rt=None):
    """The two kernels on prepared inputs: queries, block_indices (sorted int32), query_ends (int32) contiguous; keys
    and values either contiguous or kvprealloc views (last two dims contiguous)."""
    nsg, hpg = nsg or NSG, hpg or HPG
    batch, q_heads, query_length, d_size = queries.shape
    kv_heads, key_length = keys.shape[1], keys.shape[2]
    topk_blocks = block_indices.shape[-1]
    selected_length = topk_blocks * block_size
    gqa = q_heads // kv_heads
    rt = _use_rt(int(query_length)) if rt is None else bool(rt)
    scale_array, key_length_array = QK._qsa_sparse_attention_scalars(float(scale), int(key_length))
    tpl = [("T", queries.dtype), ("D_SIZE", int(d_size))] + ([] if rt else [("Q_LEN", int(query_length))]) + [
        ("NUM_Q_HEADS", int(q_heads)), ("NUM_KV_HEADS", int(kv_heads)), ("BLOCK_SIZE", int(block_size)),
        ("TOPK_BLOCKS", int(topk_blocks)), ("SELECTED_LENGTH", int(selected_length))]
    STATS["rt" if rt else "tpl"] += 1
    sc = k_scores(nsg, rt)(inputs=[queries, keys, block_indices, query_ends, scale_array, key_length_array],
                           template=tpl + [("NSG", nsg)], grid=(32 * nsg, batch * query_length * kv_heads, 1),
                           threadgroup=(32 * nsg, 1, 1),
                           output_shapes=[(batch * query_length * kv_heads * (selected_length + 8) * gqa,)],
                           output_dtypes=[mx.float32])[0]
    return k_pv(hpg, rt)(inputs=[sc, values, block_indices, query_ends, key_length_array],
                         template=tpl + [("HPG", hpg), ("GQA_FACTOR", gqa)],
                         grid=(1024, batch * (q_heads // hpg) * query_length, 1), threadgroup=(1024, 1, 1),
                         output_shapes=[queries.shape], output_dtypes=[queries.dtype])[0]


def attention(queries, keys, values, block_indices, query_ends, *, scale, block_size, allow_sparse_decode=False,
              _plan=None, hpg=None, heads_inner=None, qtg=None):
    """qsa.sparse_attention's signature; hpg / heads_inner / qtg (qsa.py's layout) apply only to the fall-through."""
    batch, q_heads, query_length, d_size = queries.shape
    kv_heads = keys.shape[1]
    if (query_length < MIN_Q or q_heads != 8 * kv_heads or d_size != 256 or queries.dtype != mx.bfloat16
            or keys.dtype != mx.bfloat16 or values.dtype != mx.bfloat16):
        STATS["fall"] += 1
        return _prev["qsa"](queries, keys, values, block_indices, query_ends, scale=scale, block_size=block_size,
                            allow_sparse_decode=allow_sparse_decode, _plan=_plan, hpg=hpg, heads_inner=heads_inner,
                            qtg=qtg)
    plan = _plan or QK.select_qsa_execution_plan(
        queries, keys, values, block_indices, query_ends, block_size=block_size, causal=True,
        allow_sparse_decode=allow_sparse_decode)
    if plan is not QK.QSAExecutionPlan.INDEXED_SPARSE_PREFILL:
        raise ValueError(f"The indexed QSA kernel was called for an incompatible execution plan: {plan.value}.")
    if kvprealloc._is_view(keys, values):
        STATS["view"] += 1
    else:
        keys, values = mx.contiguous(keys), mx.contiguous(values)
        STATS["contig"] += 1
    STATS["calls"] += 1
    STATS["rows"] += int(batch * query_length)
    return split_attention(mx.contiguous(queries), keys, values,
                           mx.contiguous(mx.sort(block_indices.astype(mx.int32), axis=-1)),
                           mx.contiguous(query_ends.astype(mx.int32)), scale=scale, block_size=block_size)


def install():
    """After kvprealloc.install(): wraps what qsa.sparse_attention is then (kvprealloc.qsa_attention)."""
    if _prev:
        return
    from fastq4 import qsaskip
    _prev["qsa"] = qsa.sparse_attention
    assert _prev["qsa"] is kvprealloc.qsa_attention, "install after fastq4.kvprealloc"
    assert qsaskip._prev is _prev["qsa"] or QK.qsa_sparse_attention is _prev["qsa"], "no QSA entry to repoint"
    qsa.sparse_attention = attention
    kvprealloc._repoint(_prev["qsa"], attention)


def uninstall():
    if not _prev:
        return
    qsa.sparse_attention = _prev["qsa"]
    kvprealloc._repoint(attention, _prev["qsa"])
    _prev.clear()


def stats():
    return dict(STATS, installed=bool(_prev), nsg=NSG, hpg=HPG, min_q=MIN_Q)
