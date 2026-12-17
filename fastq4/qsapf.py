"""QSA indexed sparse prefill attention, fastq4/qsa.py's kernel (heads per threadgroup 1, query in registers) with
the next selected position's loads issued early. Meant to be bit-exact against stock mlx-vlm 0.8.3.

fastq4/qsa.py keeps stock's partition (one threadgroup of 32 SIMD groups x 32 lanes per query and head; SIMD group g
takes the selected positions g, g + 32, ... with its own online softmax; the 32 partial results combined through
threadgroup memory) and every arithmetic step in stock's order. This file keeps all of that and changes only when the
inputs of a position are read:

- PF = 0: as fastq4/qsa.py (the block index, then the key row before the dot product, the value row before the update);
- PF = 1: position i + 32's block index, key and value rows are read (into registers, in the input type) while
  position i is computed;
- PF = 2: position i + 32's block index and key row are read early; position i's value row is read at the top of its
  iteration, before the dot product.

SKIP = 1 also passes over a selected slot that is not a valid position (a -1 block from the indexer's padding, or a
position at or past the query's end) instead of running stock's update with a score of -FLT_MAX. That update leaves
every value as it was: the running maximum stays (max(m, -FLT_MAX) = m), the factor is exp(0) = 1, the added term is
0, and x * 1 = x, x * 1 + 0 = x. So skipping is exact if fast::exp(0) is exactly 1, which the check tests rather than
assumes.

check: bench/2026-12-07-q4-qsapf/qsapf_micro.py (bitwise against stock, random inputs at Qwen4's shapes).
`install()` replaces `qsa_kernel.qsa_sparse_attention` as fastq4/qsa.py's install does (call it after that one);
decode (one query) does not reach it. No library file is changed.
"""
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

    typedef float U;
    thread U q[qk_per_thread];
    thread U o[v_per_thread];
    threadgroup U outputs[BN * BD];
    threadgroup U max_scores[BN];
    threadgroup U sum_exp_scores[BN];

    int key_length = int(k_size[0]);
    int query_idx, batch_idx, q_head;
    if (HEADS_INNER) {
        q_head = int(row_idx % NUM_Q_HEADS);
        int t = int(row_idx / NUM_Q_HEADS);
        query_idx = t % Q_LEN;
        batch_idx = t / Q_LEN;
    } else {
        query_idx = int(row_idx % Q_LEN);
        int bg = int(row_idx / Q_LEN);
        batch_idx = bg / NUM_Q_HEADS;
        q_head = bg - batch_idx * NUM_Q_HEADS;
    }
    int kv_head_idx = q_head / GQA_FACTOR;
    int query_end = int(query_ends[batch_idx * Q_LEN + query_idx]);

    U s = U(scale[0]);
    {
        const device T* qptr =
            queries + (((batch_idx * NUM_Q_HEADS + q_head) * Q_LEN + query_idx) * D_SIZE) +
            int(simd_lid) * qk_per_thread;
        for (int i = 0; i < qk_per_thread; ++i) {
            q[i] = s * static_cast<U>(qptr[i]);
        }
        for (int i = 0; i < v_per_thread; ++i) {
            o[i] = 0;
        }
    }
    U max_score = -3.4028234663852886e38f;
    U sum_exp_score = 0;

    const device T* kbase =
        keys + ((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length) * D_SIZE + int(simd_lid) * qk_per_thread;
    const device T* vbase =
        values + ((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length) * D_SIZE + int(simd_lid) * v_per_thread;
    int blocks_offset = (batch_idx * Q_LEN + query_idx) * TOPK_BLOCKS;

    // the next position (PF > 0): its key position, validity and rows, read one iteration ahead
    int kp_n = 0;
    bool ok_n = false;
    T kn[qk_per_thread];
    T vn[v_per_thread];
    if (PF) {
        int sel = int(simd_gid);
        int slot = sel / BLOCK_SIZE;
        int boff = sel - slot * BLOCK_SIZE;
        int bidx = int(block_indices[blocks_offset + slot]);
        kp_n = bidx * BLOCK_SIZE + boff;
        ok_n = bidx >= 0 && kp_n < key_length && kp_n < query_end;
        if (ok_n) {
            const device T* kptr = kbase + kp_n * D_SIZE;
            for (int j = 0; j < qk_per_thread; ++j) { kn[j] = kptr[j]; }
            if (PF == 1) {
                const device T* vptr = vbase + kp_n * D_SIZE;
                for (int j = 0; j < v_per_thread; ++j) { vn[j] = vptr[j]; }
            }
        }
    }

    for (int selected_idx = int(simd_gid); selected_idx < SELECTED_LENGTH; selected_idx += BN) {
        int key_pos;
        bool valid;
        T kc[qk_per_thread];
        T vc[v_per_thread];
        if (PF) {
            key_pos = kp_n;
            valid = ok_n;
            for (int j = 0; j < qk_per_thread; ++j) { kc[j] = kn[j]; }
            if (PF == 1) {
                for (int j = 0; j < v_per_thread; ++j) { vc[j] = vn[j]; }
            }
            int ns = selected_idx + BN;
            ok_n = false;
            if (ns < SELECTED_LENGTH) {
                int slot = ns / BLOCK_SIZE;
                int boff = ns - slot * BLOCK_SIZE;
                int bidx = int(block_indices[blocks_offset + slot]);
                kp_n = bidx * BLOCK_SIZE + boff;
                ok_n = bidx >= 0 && kp_n < key_length && kp_n < query_end;
            }
            if (ok_n) {
                const device T* kptr = kbase + kp_n * D_SIZE;
                for (int j = 0; j < qk_per_thread; ++j) { kn[j] = kptr[j]; }
                if (PF == 1) {
                    const device T* vptr = vbase + kp_n * D_SIZE;
                    for (int j = 0; j < v_per_thread; ++j) { vn[j] = vptr[j]; }
                }
            }
        } else {
            int block_slot = selected_idx / BLOCK_SIZE;
            int block_offset = selected_idx - block_slot * BLOCK_SIZE;
            int block_idx = int(block_indices[blocks_offset + block_slot]);
            key_pos = block_idx * BLOCK_SIZE + block_offset;
            valid = block_idx >= 0 && key_pos < key_length && key_pos < query_end;
        }
        if (SKIP && !valid) {
            continue;
        }

        U kr[qk_per_thread];
        if (valid) {
            if (PF) {
                for (int j = 0; j < qk_per_thread; ++j) { kr[j] = static_cast<U>(kc[j]); }
            } else {
                const device T* kptr = kbase + key_pos * D_SIZE;
                for (int j = 0; j < qk_per_thread; ++j) { kr[j] = static_cast<U>(kptr[j]); }
            }
            if (PF == 2) {
                const device T* vptr = vbase + key_pos * D_SIZE;
                for (int j = 0; j < v_per_thread; ++j) { vc[j] = vptr[j]; }
            }
        }
        U score = -3.4028234663852886e38f;
        if (valid) {
            score = 0;
            for (int j = 0; j < qk_per_thread; ++j) {
                score += q[j] * kr[j];
            }
            score = simd_sum(score);
        }
        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = valid ? fast::exp(score - new_max) : U(0);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;
        if (valid) {
            U vr[v_per_thread];
            if (PF) {
                for (int j = 0; j < v_per_thread; ++j) { vr[j] = static_cast<U>(vc[j]); }
            } else {
                const device T* vptr = vbase + key_pos * D_SIZE;
                for (int j = 0; j < v_per_thread; ++j) { vr[j] = static_cast<U>(vptr[j]); }
            }
            for (int j = 0; j < v_per_thread; ++j) {
                o[j] = o[j] * factor + exp_score * vr[j];
            }
        } else {
            for (int j = 0; j < v_per_thread; ++j) {
                o[j] *= factor;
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
        U score = 0;
        for (int j = 0; j < qk_per_thread; ++j) {
            score += q[j] * kr[j];
        }
        score = simd_sum(score);
        U new_max = max(max_score, score);
        U factor = fast::exp(max_score - new_max);
        U exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;
        const device T* vptr = vbase + tail_pos * D_SIZE;
        U vr[v_per_thread];
        for (int j = 0; j < v_per_thread; ++j) {
            vr[j] = static_cast<U>(vptr[j]);
        }
        for (int j = 0; j < v_per_thread; ++j) {
            o[j] = o[j] * factor + exp_score * vr[j];
        }
    }

    if (simd_lid == 0) {
        max_scores[simd_gid] = max_score;
        sum_exp_scores[simd_gid] = sum_exp_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    U ms = max_scores[simd_lid];
    U nm = simd_max(ms);
    U factor = fast::exp(ms - nm);
    U total_sum = simd_sum(sum_exp_scores[simd_lid] * factor);
    for (int i = 0; i < v_per_thread; ++i) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        U r = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
        o[i] = total_sum == 0 ? U(0) : (r / total_sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (simd_lid == 0) {
        device T* optr =
            out + (((batch_idx * NUM_Q_HEADS + q_head) * Q_LEN + query_idx) * D_SIZE) +
            int(simd_gid) * v_per_thread;
        for (int i = 0; i < v_per_thread; ++i) {
            optr[i] = static_cast<T>(o[i]);
        }
    }
"""

_KERNEL = mx.fast.metal_kernel(
    name="fastq4_qsapf",
    input_names=["queries", "keys", "values", "block_indices", "query_ends", "scale", "k_size"],
    output_names=["out"],
    header="#include <metal_simdgroup>\nusing namespace metal;\n",
    source=_SOURCE,
)

PF, SKIP, HEADS_INNER = 1, 0, 1
STATS = {"calls": 0}
_prev = None


def sparse_attention(queries, keys, values, block_indices, query_ends, *, scale, block_size,
                     allow_sparse_decode=False, _plan=None, pf=None, skip=None, heads_inner=None):
    """Stock's `qsa_sparse_attention` (same checks and input preparation as fastq4/qsa.py), with this kernel."""
    pf = PF if pf is None else int(pf)
    skip = SKIP if skip is None else int(skip)
    heads_inner = HEADS_INNER if heads_inner is None else int(heads_inner)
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

    queries = mx.contiguous(queries)
    keys = mx.contiguous(keys)
    values = mx.contiguous(values)
    block_indices = mx.contiguous(mx.sort(block_indices.astype(mx.int32), axis=-1))
    query_ends = mx.contiguous(query_ends.astype(mx.int32))
    scale_array, key_length_array = QK._qsa_sparse_attention_scalars(float(scale), int(key_length))
    STATS["calls"] += 1
    return _KERNEL(
        inputs=[queries, keys, values, block_indices, query_ends, scale_array, key_length_array],
        template=[
            ("T", queries.dtype),
            ("D_SIZE", int(d_size)),
            ("Q_LEN", int(query_length)),
            ("NUM_Q_HEADS", int(q_heads)),
            ("NUM_KV_HEADS", int(kv_heads)),
            ("GQA_FACTOR", int(q_heads // kv_heads)),
            ("BLOCK_SIZE", int(block_size)),
            ("TOPK_BLOCKS", int(topk_blocks)),
            ("SELECTED_LENGTH", int(selected_length)),
            ("HEADS_INNER", heads_inner),
            ("PF", pf),
            ("SKIP", skip),
        ],
        grid=(1024, batch * q_heads * query_length, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )[0]


def install(pf=None, skip=None):
    """Use this kernel for QSA prefill attention (after fastq4/qsa.py's install, if that is used too)."""
    global PF, SKIP, _prev
    PF = PF if pf is None else int(pf)
    SKIP = SKIP if skip is None else int(skip)
    if _prev is None:
        _prev = QK.qsa_sparse_attention
    QK.qsa_sparse_attention = sparse_attention


def uninstall():
    global _prev
    if _prev is not None:
        QK.qsa_sparse_attention = _prev
        _prev = None
