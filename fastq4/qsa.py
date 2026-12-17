"""QSA indexed sparse prefill attention for Qwen4 (mlx-vlm 0.8.3 qwen4_exp/qsa_kernel.py), bit-exact against stock.

Stock's kernel runs one threadgroup (32 simdgroups x 32 lanes) per (batch, query head, query), with the queries of
one head adjacent in the grid. Simdgroup g takes the selected positions g, g + 32, ... in order, with an online
softmax per simdgroup, then the 32 partial results are combined through threadgroup memory. This file keeps that
partition and every arithmetic step in stock's order, so outputs are equal bit for bit (check_qsa.py tests it on
random prefill-shaped inputs: 0 differing elements), and changes how the work is laid out:

- HEADS_INNER=1 (default): a query's 16 heads are adjacent in the grid, so the 8 heads of a KV group, which read the
  same selected key and value rows (`block_indices` is per query, shared by all heads), run close together in time
  and share those rows through the cache. Stock orders the grid by head, then query.
- the loop body loads the lane's 8 key elements before the dot product and the 8 value elements before the update.
  This alone (HEADS_INNER=0) is 1.26-1.62x faster than stock on the check's inputs; why is not established
  (compiled code not inspected).
- HPG > 1 (several heads per threadgroup, each key and value row loaded once for all of them) and QTG=1 (the query
  vectors in threadgroup memory) are exact too, but on the M1 Max HPG >= 2 needs more registers than 1,024 threads
  per threadgroup allow (MLX refuses: 448-832 threads), and the 32 x 32 layout is what makes the result stock's.
  QTG=1 at HPG=1 is slower than registers. A two-positions-per-step loop (both scores in flight, updates in stock's
  order) did not fit either (832) and was removed.

check_qsa.py, Dec 6 (Qwen4 shapes, a 2,048-query chunk, random selections; median of 5): stock 65 / 109 / 116 ms at
past lengths 0 / 2,048 / 30,000, this kernel 51 / 66 / 70 ms (1.28 / 1.65 / 1.64x). The Dec 6 profile's
attention-kernel times per chunk (10 calls: 0.65 s at past 0, 1.1-1.2 s after) match stock's times here.

`install()` replaces `qsa_kernel.qsa_sparse_attention`, which `dispatch_qsa_attention` calls by its module name;
decode (one query) does not reach it. No library file is changed.
"""
from functools import lru_cache

import mlx.core as mx
from mlx_vlm.models.qwen4_exp import qsa_kernel as QK

_SOURCE = r"""
    uint row_idx = threadgroup_position_in_grid.y;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint simd_lid = thread_index_in_simdgroup;

    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int qk_per_thread = D_SIZE / BD;
    constexpr int v_per_thread = D_SIZE / BD;
    constexpr int GROUPS = NUM_Q_HEADS / HPG;

    typedef float U;
    thread U q[QTG ? 1 : HPG][qk_per_thread];
    threadgroup U qs[QTG ? HPG * D_SIZE : 1];
    thread U o[HPG][v_per_thread];
    thread U max_score[HPG];
    thread U sum_exp_score[HPG];
    thread U fac[HPG];
    thread U ex[HPG];
    threadgroup U outputs[BN * BD];
    threadgroup U max_scores[HPG * BN];
    threadgroup U sum_exp_scores[HPG * BN];

    int key_length = int(k_size[0]);
    int query_idx, batch_idx, grp;
    if (HEADS_INNER) {
        grp = int(row_idx % GROUPS);
        int t = int(row_idx / GROUPS);
        query_idx = t % Q_LEN;
        batch_idx = t / Q_LEN;
    } else {
        query_idx = int(row_idx % Q_LEN);
        int bg = int(row_idx / Q_LEN);
        batch_idx = bg / GROUPS;
        grp = bg - batch_idx * GROUPS;
    }
    int q_head0 = grp * HPG;
    int kv_head_idx = q_head0 / GQA_FACTOR;
    int query_end = int(query_ends[batch_idx * Q_LEN + query_idx]);

    U s = U(scale[0]);
    for (int h = 0; h < HPG; ++h) {
        const device T* qptr =
            queries + (((batch_idx * NUM_Q_HEADS + q_head0 + h) * Q_LEN + query_idx) * D_SIZE) +
            int(simd_lid) * qk_per_thread;
        if (!QTG) {
            for (int i = 0; i < qk_per_thread; ++i) {
                q[h][i] = s * static_cast<U>(qptr[i]);
            }
        }
        for (int i = 0; i < v_per_thread; ++i) {
            o[h][i] = 0;
        }
        max_score[h] = -3.4028234663852886e38f;
        sum_exp_score[h] = 0;
    }
    if (QTG) {
        // qs[(h * qk_per_thread + j) * BD + lane] = s * q[head h][lane * qk_per_thread + j]: lanes read consecutive words
        for (int i = int(simd_gid) * BD + int(simd_lid); i < HPG * D_SIZE; i += BN * BD) {
            int h = i / D_SIZE;
            int d = i - h * D_SIZE;
            int lane = d / qk_per_thread;
            int j = d - lane * qk_per_thread;
            qs[(h * qk_per_thread + j) * BD + lane] = s * static_cast<U>(
                queries[((batch_idx * NUM_Q_HEADS + q_head0 + h) * Q_LEN + query_idx) * D_SIZE + d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const device T* kbase =
        keys + ((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length) * D_SIZE + int(simd_lid) * qk_per_thread;
    const device T* vbase =
        values + ((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length) * D_SIZE + int(simd_lid) * v_per_thread;

    int blocks_offset = (batch_idx * Q_LEN + query_idx) * TOPK_BLOCKS;
    for (int selected_idx = int(simd_gid); selected_idx < SELECTED_LENGTH;
         selected_idx += BN) {
        int block_slot = selected_idx / BLOCK_SIZE;
        int block_offset = selected_idx - block_slot * BLOCK_SIZE;
        int block_idx = int(block_indices[blocks_offset + block_slot]);
        int key_pos = block_idx * BLOCK_SIZE + block_offset;
        bool valid = block_idx >= 0 && key_pos < key_length && key_pos < query_end;

        U kr[qk_per_thread];
        if (valid) {
            const device T* kptr = kbase + key_pos * D_SIZE;
            for (int j = 0; j < qk_per_thread; ++j) {
                kr[j] = static_cast<U>(kptr[j]);
            }
        }
        for (int h = 0; h < HPG; ++h) {
            U score = -3.4028234663852886e38f;
            if (valid) {
                score = 0;
                for (int j = 0; j < qk_per_thread; ++j) {
                    score += (QTG ? qs[(h * qk_per_thread + j) * BD + simd_lid] : q[h][j]) * kr[j];
                }
                score = simd_sum(score);
            }
            U new_max = max(max_score[h], score);
            U factor = fast::exp(max_score[h] - new_max);
            U exp_score = valid ? fast::exp(score - new_max) : U(0);
            max_score[h] = new_max;
            sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
            fac[h] = factor;
            ex[h] = exp_score;
        }
        if (valid) {
            const device T* vptr = vbase + key_pos * D_SIZE;
            U vr[v_per_thread];
            for (int j = 0; j < v_per_thread; ++j) {
                vr[j] = static_cast<U>(vptr[j]);
            }
            for (int h = 0; h < HPG; ++h) {
                for (int j = 0; j < v_per_thread; ++j) {
                    o[h][j] = o[h][j] * fac[h] + ex[h] * vr[j];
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
        const device T* kptr = kbase + tail_pos * D_SIZE;
        U kr[qk_per_thread];
        for (int j = 0; j < qk_per_thread; ++j) {
            kr[j] = static_cast<U>(kptr[j]);
        }
        for (int h = 0; h < HPG; ++h) {
            U score = 0;
            for (int j = 0; j < qk_per_thread; ++j) {
                score += (QTG ? qs[(h * qk_per_thread + j) * BD + simd_lid] : q[h][j]) * kr[j];
            }
            score = simd_sum(score);
            U new_max = max(max_score[h], score);
            U factor = fast::exp(max_score[h] - new_max);
            U exp_score = fast::exp(score - new_max);
            max_score[h] = new_max;
            sum_exp_score[h] = sum_exp_score[h] * factor + exp_score;
            fac[h] = factor;
            ex[h] = exp_score;
        }
        const device T* vptr = vbase + tail_pos * D_SIZE;
        U vr[v_per_thread];
        for (int j = 0; j < v_per_thread; ++j) {
            vr[j] = static_cast<U>(vptr[j]);
        }
        for (int h = 0; h < HPG; ++h) {
            for (int j = 0; j < v_per_thread; ++j) {
                o[h][j] = o[h][j] * fac[h] + ex[h] * vr[j];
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


HPG = 1
HEADS_INNER = 1
QTG = 0
# PK (packed bf16 rows, the value row read with the key row) was removed 2026-12-12: exact and faster in alternating
# micro rounds, but slower in the engine under the power cap (bench/2026-12-12-q4-qsapk Stages 1-2, HARDWARE.md)
STATS = {"calls": 0}


@lru_cache(maxsize=None)
def _kernel(dtype, d_size, selected_length, block_size, topk_blocks, q_heads, kv_heads, hpg, heads_inner, qtg):
    name = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
    return mx.fast.metal_kernel(
        name=f"fastq4_qsa_grouped_{name}_d{d_size}_s{selected_length}_b{block_size}_k{topk_blocks}"
             f"_qh{q_heads}_kh{kv_heads}_g{hpg}_hi{heads_inner}_qt{qtg}",
        input_names=["queries", "keys", "values", "block_indices", "query_ends", "scale", "k_size"],
        output_names=["out"],
        header="#include <metal_simdgroup>\nusing namespace metal;\n",
        source=_SOURCE,
    )


def sparse_attention(queries, keys, values, block_indices, query_ends, *, scale, block_size,
                     allow_sparse_decode=False, _plan=None, hpg=None, heads_inner=None, qtg=None):
    """Stock's `qsa_sparse_attention` (same checks and input preparation), with the grouped kernel."""
    hpg = hpg or HPG
    heads_inner = HEADS_INNER if heads_inner is None else int(heads_inner)
    qtg = QTG if qtg is None else int(qtg)
    plan = _plan or QK.select_qsa_execution_plan(
        queries, keys, values, block_indices, query_ends, block_size=block_size, causal=True,
        allow_sparse_decode=allow_sparse_decode)
    if plan is not QK.QSAExecutionPlan.INDEXED_SPARSE_PREFILL:
        raise ValueError(f"The indexed QSA kernel was called for an incompatible execution plan: {plan.value}.")
    batch, q_heads, query_length, d_size = queries.shape
    kv_heads = keys.shape[1]
    key_length = keys.shape[2]
    topk_blocks = block_indices.shape[-1]
    selected_length = topk_blocks * block_size
    gqa = q_heads // kv_heads
    if gqa % hpg:
        raise ValueError(f"heads per group {hpg} must divide the GQA factor {gqa}")

    queries = mx.contiguous(queries)
    keys = mx.contiguous(keys)
    values = mx.contiguous(values)
    block_indices = mx.contiguous(mx.sort(block_indices.astype(mx.int32), axis=-1))
    query_ends = mx.contiguous(query_ends.astype(mx.int32))
    scale_array, key_length_array = QK._qsa_sparse_attention_scalars(float(scale), int(key_length))
    kernel = _kernel(queries.dtype, int(d_size), int(selected_length), int(block_size), int(topk_blocks),
                     int(q_heads), int(kv_heads), int(hpg), heads_inner, qtg)
    STATS["calls"] += 1
    return kernel(
        inputs=[queries, keys, values, block_indices, query_ends, scale_array, key_length_array],
        template=[
            ("T", queries.dtype),
            ("D_SIZE", int(d_size)),
            ("Q_LEN", int(query_length)),
            ("NUM_Q_HEADS", int(q_heads)),
            ("NUM_KV_HEADS", int(kv_heads)),
            ("GQA_FACTOR", int(gqa)),
            ("BLOCK_SIZE", int(block_size)),
            ("TOPK_BLOCKS", int(topk_blocks)),
            ("SELECTED_LENGTH", int(selected_length)),
            ("HPG", int(hpg)),
            ("HEADS_INNER", heads_inner),
            ("QTG", qtg),
        ],
        grid=(1024, batch * (q_heads // hpg) * query_length, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )[0]


_stock = QK.qsa_sparse_attention


def install(hpg=None, heads_inner=None, qtg=None):
    global HPG, HEADS_INNER, QTG
    if hpg:
        HPG = int(hpg)
    if heads_inner is not None:
        HEADS_INNER = int(heads_inner)
    if qtg is not None:
        QTG = int(qtg)
    QK.qsa_sparse_attention = sparse_attention


def uninstall():
    QK.qsa_sparse_attention = _stock
