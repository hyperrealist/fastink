"""QSA decode attention for Qwen4 that reads only the keys the indexer selected, bit-exact against stock.

Stock decode (mlx-vlm 0.8.3, one query, more than `indexer_budget` keys) builds a boolean mask over every key
(`Qwen4ExpQSAIndexer.build_mask`: the selected 4-token blocks plus the unfinished tail) and calls
`mx.fast.scaled_dot_product_attention` with it. MLX 0.32.5 runs that as `sdpa_vector_2pass_1` + `_2`
(mlx/backend/metal/kernels/sdpa_vector.h): threadgroup (kv head, block b) owns keys b, b + blocks, b + 2 blocks, ...
and loads every one of them; a masked key's update is skipped (`if (use_key)`), so the mask saves arithmetic but
not memory traffic. At 32k keys that is all 32k keys of K and V in each of the 10 attention layers, to use 2k.

Here pass 1 visits the same keys in the same order with the same arithmetic, and loads K and V only for the keys
the mask lets through; skipping a masked key leaves (max, sum, o) untouched in stock too, so the partial results,
and pass 2 (copied from stock), are the same bits. The mask itself is never built. A key is used if its 4-token
block is selected (i < 4 * complete blocks), if it is in the tail (complete blocks * 4 <= i < query end), or, when
there are no more complete blocks than top-k, if it is causal (i < query end) -- the cases of `build_mask` with no
left padding (stock takes the mask-free route only then: `sparse_candidate` needs `zero_padding`). Negative block ids
(stock's "none" when fewer blocks than top-k are complete) are skipped; build_mask then uses causality alone anyway.

Two pass-1 kernels, chosen by Q4_QSADEC_KERNEL (default "list"):
- "list" (2026-12-08): threadgroup b visits keys b + k * blocks, k = 0, 1, ...; blocks is a multiple of 4, so these
  keys all sit at offset b % 4 of their 4-token block, and block j holds one iff j = b // 4 + k * (blocks // 4).
  Each threadgroup sets bit k of a 32-word bitmap for each selected block that holds one of its keys (and for its tail
  keys), then walks the set bits in ascending order (count trailing zeros). Its work does not grow with the cache
  beyond the bitmap walk (one word per 32 steps).
- "scan" (the kernel before): a bitmap of every 4-token block of the cache (WORDS), and a loop over every key of
  the threadgroup's stride that tests its bit; time grows with the cache (fastq4/check_qsad.py timings).

Covered: one query, batch 1, bfloat16 or float16 K/V with head dim 256 (Qwen4: 16 query heads, 2 KV heads), the
2-pass route MLX takes (same `blocks` rule as MLX's C++ for this device), a cache of at most 32 x 32 x blocks keys
("list"; 1,048,576 at blocks 1,024) or 32 x 4 x MAX_WORDS keys ("scan"; 524,288). Anything else goes to stock.

The scan kernel's bitmap has the smallest size in WORDS that holds every 4-token block of the cache: 1,024 words (4 KB) up to
131,072 keys, the only size before 2026-12-08 (longer caches went to stock's masked dense route, which loads every
key: decode 44.9 tok/s at 128k, 32.8 at 160k in bench/2026-12-08-q4-ctxB). The size changes which threadgroup
memory holds the bits, not the arithmetic. Q4_QSADEC_WORDS=1024 in the environment restores the old limit. check_qsad.py compares against stock on random inputs.

`install()` replaces `dispatch_qsa_attention` in mlx-vlm's qwen4_exp language module (the name its attention
calls); no library file is changed.
"""
import os
import struct

import mlx.core as mx
from mlx_vlm.models.qwen4_exp import language as LANG
from mlx_vlm.models.qwen4_exp import qsa_kernel as QK

WORDS = (1024, 2048, 4096)  # bitmap sizes in 32-bit words (4, 8, 16 KB of threadgroup memory; the device allows
                            # 32 KB): 131,072, 262,144 and 524,288 keys; one kernel compile per size used
MAX_WORDS = min(int(os.environ.get("Q4_QSADEC_WORDS", "0") or 0) or WORDS[-1], WORDS[-1])
# pass 1: "list" visits only the keys the mask lets through (a bitmap with a bit per step of the threadgroup's own
# loop, KW words: 32 x 32 x blocks keys, 1,048,576 at blocks 1,024); "scan" steps through every key of the
# threadgroup's stride and tests its bit in a bitmap of every 4-token block (the kernel up to 2026-12-08). Same keys,
# same order, same arithmetic.
KERNEL = os.environ.get("Q4_QSADEC_KERNEL", "list")
KW = 32
# pass 2: S threadgroups per query head, each for D / S elements (1 = stock's one threadgroup per head; see _PASS2_SPLIT).
# Default f2x8 (split 2, fetch 8) since 2026-12-10 (p2fetch main1, p2gate exact1 24/24); Q4_QSADEC_P2S=1 and
# Q4_QSADEC_P2F=0 give stock's pass 2.
P2_SPLIT = int(os.environ.get("Q4_QSADEC_P2S", "2") or 2)
P2_SPLITS = (1, 2, 4, 8)
P2_ARMS = ((1, 4), (2, 8), (4, 16), (8, 16))   # (split, fetch) checked in check_qsad.py: F x D/S/32 = 32 loads (16 at S 8: 32 needs > 832 threads/tg)
P2_FETCH = int(os.environ.get("Q4_QSADEC_P2F", "8") or 8)   # pass 2 load depth (0: stock's loops; see _PASS2_FETCH)
# pass 1 "group": G partitions per threadgroup, one after another, K and V loaded F keys ahead (see _PASS1_GROUP);
# G 0 = the list kernel
P1_GROUP = int(os.environ.get("Q4_QSADEC_P1G", "0") or 0)
P1_FETCH = int(os.environ.get("Q4_QSADEC_P1F", "1") or 1)
P1_ARMS = ((1, 1), (1, 4), (1, 8), (2, 8), (4, 4), (4, 8))   # (group, fetch) checked in check_qsad.py
STATS = {"calls": 0, "stock": 0}

_PASS1 = r"""
    constexpr int BD = 32;
    constexpr int qk_per_thread = D / BD;
    constexpr int v_per_thread = D / BD;
    typedef float U;

    threadgroup atomic_uint bits[NWORDS];

    const uint3 tg = threadgroup_position_in_grid;     // (kv head, batch, block)
    const uint3 tt = thread_position_in_threadgroup;   // (lane, head in group, 0)
    const uint simd_lid = thread_index_in_simdgroup;
    const int kv_head_idx = int(tg.x);
    const int block_idx = int(tg.z);
    const int gqa_factor = int(threads_per_threadgroup.y);
    const int q_head_idx = gqa_factor * kv_head_idx + int(tt.y);
    const int N = int(k_shape[2]);
    const int qe = int(qe_in[0]);                       // query end: keys [0, qe) are causal
    const int cc = qe / CR;                             // complete blocks
    const bool use_sparse = cc > TOPK;

    // selected blocks -> bitmap
    const uint lin = tt.y * 32 + tt.x;
    const uint nthr = 32 * threads_per_threadgroup.y;
    for (uint w = lin; w < NWORDS; w += nthr) {
        atomic_store_explicit(&bits[w], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = lin; s < TOPK; s += nthr) {
        const int blk = sel[s];
        if (blk >= 0 && blk * CR < N && blk < NWORDS * 32) {     // build_mask keeps a token if it is < key_len
            atomic_fetch_or_explicit(&bits[blk >> 5], 1u << (blk & 31), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    thread U q[qk_per_thread];
    thread U o[v_per_thread] = {0};
    const device T* queries = q_in + q_head_idx * D + simd_lid * qk_per_thread;
    for (int i = 0; i < qk_per_thread; i++) {
        q[i] = static_cast<U>(SCALE) * queries[i];
    }
    const int64_t ks = k_strides[2], vs = v_strides[2];
    const int64_t kis = k_strides[3], vis = v_strides[3];     // 1 for cache views; any stride reads the same values
    const bool unit = kis == 1 && vis == 1;
    const device T* keys = k + kv_head_idx * k_strides[1] + simd_lid * qk_per_thread * kis;
    const device T* values = v + kv_head_idx * v_strides[1] + simd_lid * v_per_thread * vis;

    U max_score = -metal::numeric_limits<U>::max();     // Limits<U>::finite_min in MLX's utils.h
    U sum_exp_score = 0;

    for (int i = block_idx; i < N; i += BLOCKS) {
        // build_mask: use_sparse ? (selected token | tail) : causal, left padding 0
        bool use_key;
        if (!use_sparse) {
            use_key = i < qe;
        } else {
            const int blk = i / CR;
            use_key = ((atomic_load_explicit(&bits[blk >> 5], memory_order_relaxed) >> (blk & 31)) & 1u)
                      || (i >= cc * CR && i < qe);
        }
        if (use_key) {
            const device T* kp = keys + int64_t(i) * ks;
            const device T* vp = values + int64_t(i) * vs;
            T k_reg[qk_per_thread];
            T v_reg[v_per_thread];
            if (unit) {
                for (int j = 0; j < qk_per_thread; j++) {
                    k_reg[j] = kp[j];
                }
                for (int j = 0; j < v_per_thread; j++) {
                    v_reg[j] = vp[j];
                }
            } else {
                for (int j = 0; j < qk_per_thread; j++) {
                    k_reg[j] = kp[j * kis];
                }
                for (int j = 0; j < v_per_thread; j++) {
                    v_reg[j] = vp[j * vis];
                }
            }
            U score = 0;
            for (int j = 0; j < qk_per_thread; j++) {
                score += q[j] * static_cast<U>(k_reg[j]);
            }
            score = simd_sum(score);

            U new_max = max(max_score, score);
            U factor = fast::exp(max_score - new_max);
            U exp_score = fast::exp(score - new_max);
            max_score = new_max;
            sum_exp_score = sum_exp_score * factor + exp_score;
            for (int j = 0; j < v_per_thread; j++) {
                o[j] = o[j] * factor + exp_score * static_cast<U>(v_reg[j]);
            }
        }
    }

    const int o_offset = q_head_idx;
    if (simd_lid == 0) {
        sums[o_offset * BLOCKS + block_idx] = sum_exp_score;
        maxs[o_offset * BLOCKS + block_idx] = max_score;
    }
    device T* out = part + (o_offset * BLOCKS + block_idx) * D + simd_lid * v_per_thread;
    for (int i = 0; i < v_per_thread; i++) {
        out[i] = static_cast<T>(o[i]);
    }
"""

_PASS1_LIST = r"""
    constexpr int BD = 32;
    constexpr int qk_per_thread = D / BD;
    constexpr int v_per_thread = D / BD;
    typedef float U;

    threadgroup atomic_uint kbits[KW];                  // bit k: key block_idx + k * BLOCKS is used (sparse case)

    const uint3 tg = threadgroup_position_in_grid;     // (kv head, batch, block)
    const uint3 tt = thread_position_in_threadgroup;   // (lane, head in group, 0)
    const uint simd_lid = thread_index_in_simdgroup;
    const int kv_head_idx = int(tg.x);
    const int block_idx = int(tg.z);
    const int gqa_factor = int(threads_per_threadgroup.y);
    const int q_head_idx = gqa_factor * kv_head_idx + int(tt.y);
    const int N = int(k_shape[2]);
    const int qe = int(qe_in[0]);                       // query end: keys [0, qe) are causal
    const int cc = qe / CR;                             // complete blocks
    const bool use_sparse = cc > TOPK;

    // used keys -> bits over this threadgroup's loop steps. BLOCKS is a multiple of CR, so the keys this
    // threadgroup visits, i = block_idx + k * BLOCKS, all sit at offset block_idx % CR in their CR-token block, and
    // block blk holds one of them iff blk = block_idx / CR + k * (BLOCKS / CR).
    const uint lin = tt.y * 32 + tt.x;
    const uint nthr = 32 * threads_per_threadgroup.y;
    if (use_sparse) {
        for (uint w = lin; w < KW; w += nthr) {
            atomic_store_explicit(&kbits[w], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int c0 = block_idx / CR;
        constexpr int M = BLOCKS / CR;
        for (uint s = lin; s < TOPK; s += nthr) {
            const int blk = sel[s];
            // build_mask keeps a token if it is < key_len; the stock loop visits i < N
            if (blk >= c0 && blk * CR < N && (blk - c0) % M == 0) {
                const int k = (blk - c0) / M;
                if (block_idx + k * BLOCKS < N) {
                    atomic_fetch_or_explicit(&kbits[k >> 5], 1u << (k & 31), memory_order_relaxed);
                }
            }
        }
        if (lin == 0) {                                  // the unfinished tail: keys [cc * CR, qe), fewer than CR
            for (int i = cc * CR; i < qe && i < N; i++) {
                if (i >= block_idx && (i - block_idx) % BLOCKS == 0) {
                    const int k = (i - block_idx) / BLOCKS;
                    atomic_fetch_or_explicit(&kbits[k >> 5], 1u << (k & 31), memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    thread U q[qk_per_thread];
    thread U o[v_per_thread] = {0};
    const device T* queries = q_in + q_head_idx * D + simd_lid * qk_per_thread;
    for (int i = 0; i < qk_per_thread; i++) {
        q[i] = static_cast<U>(SCALE) * queries[i];
    }
    const int64_t ks = k_strides[2], vs = v_strides[2];
    const int64_t kis = k_strides[3], vis = v_strides[3];     // 1 for cache views; any stride reads the same values
    const bool unit = kis == 1 && vis == 1;
    const device T* keys = k + kv_head_idx * k_strides[1] + simd_lid * qk_per_thread * kis;
    const device T* values = v + kv_head_idx * v_strides[1] + simd_lid * v_per_thread * vis;

    U max_score = -metal::numeric_limits<U>::max();     // Limits<U>::finite_min in MLX's utils.h
    U sum_exp_score = 0;

    // the same keys in the same (ascending) order as stock's loop, and the same arithmetic for each
    const int nk = (N - block_idx + BLOCKS - 1) / BLOCKS;
    for (int w = 0; w < KW && w * 32 < nk; w++) {
        uint word = use_sparse ? atomic_load_explicit(&kbits[w], memory_order_relaxed)
                               : 0xffffffffu;
        while (word != 0u) {
            const int t = ctz(word);
            word &= word - 1u;
            const int i = block_idx + (w * 32 + t) * BLOCKS;
            if (i >= N || (!use_sparse && i >= qe)) {
                continue;
            }
            const device T* kp = keys + int64_t(i) * ks;
            const device T* vp = values + int64_t(i) * vs;
            T k_reg[qk_per_thread];
            T v_reg[v_per_thread];
            if (unit) {
                for (int j = 0; j < qk_per_thread; j++) {
                    k_reg[j] = kp[j];
                }
                for (int j = 0; j < v_per_thread; j++) {
                    v_reg[j] = vp[j];
                }
            } else {
                for (int j = 0; j < qk_per_thread; j++) {
                    k_reg[j] = kp[j * kis];
                }
                for (int j = 0; j < v_per_thread; j++) {
                    v_reg[j] = vp[j * vis];
                }
            }
            U score = 0;
            for (int j = 0; j < qk_per_thread; j++) {
                score += q[j] * static_cast<U>(k_reg[j]);
            }
            score = simd_sum(score);

            U new_max = max(max_score, score);
            U factor = fast::exp(max_score - new_max);
            U exp_score = fast::exp(score - new_max);
            max_score = new_max;
            sum_exp_score = sum_exp_score * factor + exp_score;
            for (int j = 0; j < v_per_thread; j++) {
                o[j] = o[j] * factor + exp_score * static_cast<U>(v_reg[j]);
            }
        }
    }

    const int o_offset = q_head_idx;
    if (simd_lid == 0) {
        sums[o_offset * BLOCKS + block_idx] = sum_exp_score;
        maxs[o_offset * BLOCKS + block_idx] = max_score;
    }
    device T* out = part + (o_offset * BLOCKS + block_idx) * D + simd_lid * v_per_thread;
    for (int i = 0; i < v_per_thread; i++) {
        out[i] = static_cast<T>(o[i]);
    }
"""

# pass 1 "group" (2026-12-10): threadgroup (kv head, group of G
# partitions) visits partitions b0 .. b0 + G - 1 one after another with the same threads, and loads K and V F keys
# ahead. Per partition: the same keys, in the same (ascending) order, with the same arithmetic as _PASS1_LIST, and the
# same outputs; partitions without used keys write stock's empty partial (sum 0, max -FLT_MAX, part 0) as before.
#
# Shared bitmap: G divides CR, so b0 .. b0 + G - 1 sit in one CR-token block group (c0 = b0 / CR) and, for every r,
# partition b0 + r's step-k key is CR * (c0 + k * BLOCKS / CR) + r: block c0 + k * M. So one bitmap from sel serves the
# group. The list kernel's per-partition test "block_idx + k * BLOCKS < N" moves to the walk, which already skips
# i >= N. The tail (keys [cc * CR, qe), fewer than CR) gives at most one key per partition: its bit is ORed in per
# partition while that partition's words are read.
_PASS1_GROUP = r"""
    constexpr int BD = 32;
    constexpr int qk_per_thread = D / BD;
    constexpr int v_per_thread = D / BD;
    typedef float U;

    threadgroup atomic_uint kbits[KW];                  // bit k: block c0 + k * (BLOCKS / CR) is selected

    const uint3 tg = threadgroup_position_in_grid;     // (kv head, batch, group)
    const uint3 tt = thread_position_in_threadgroup;   // (lane, head in group, 0)
    const uint simd_lid = thread_index_in_simdgroup;
    const int kv_head_idx = int(tg.x);
    const int b0 = int(tg.z) * G;
    const int gqa_factor = int(threads_per_threadgroup.y);
    const int q_head_idx = gqa_factor * kv_head_idx + int(tt.y);
    const int N = int(k_shape[2]);
    const int qe = int(qe_in[0]);
    const int cc = qe / CR;
    const bool use_sparse = cc > TOPK;

    // q does not depend on the bitmap: load it first (same expression as the list kernel)
    thread U q[qk_per_thread];
    const device T* queries = q_in + q_head_idx * D + simd_lid * qk_per_thread;
    for (int i = 0; i < qk_per_thread; i++) {
        q[i] = static_cast<U>(SCALE) * queries[i];
    }

    const uint lin = tt.y * 32 + tt.x;
    const uint nthr = 32 * threads_per_threadgroup.y;
    if (use_sparse) {
        for (uint w = lin; w < KW; w += nthr) {
            atomic_store_explicit(&kbits[w], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int c0 = b0 / CR;
        constexpr int M = BLOCKS / CR;
        for (uint s = lin; s < TOPK; s += nthr) {
            const int blk = sel[s];
            if (blk >= c0 && blk * CR < N && (blk - c0) % M == 0) {
                const int k = (blk - c0) / M;
                atomic_fetch_or_explicit(&kbits[k >> 5], 1u << (k & 31), memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int64_t ks = k_strides[2], vs = v_strides[2];
    const int64_t kis = k_strides[3], vis = v_strides[3];
    const bool unit = kis == 1 && vis == 1;
    const device T* keys = k + kv_head_idx * k_strides[1] + simd_lid * qk_per_thread * kis;
    const device T* values = v + kv_head_idx * v_strides[1] + simd_lid * v_per_thread * vis;

    // gather cursor over (partition, word, bits): partition gp's used keys in ascending order, then gp + 1's
    int gp = 0, gw = -1, gnk = 0;
    uint gword = 0u, gtw = 0xFFFFFFFFu, gtb = 0u;
#define Q4_START \
    { const int bi_ = b0 + gp; \
      gnk = (N - bi_ + BLOCKS - 1) / BLOCKS; \
      gtw = 0xFFFFFFFFu; gtb = 0u; \
      if (use_sparse) { \
          for (int i_ = cc * CR; i_ < qe && i_ < N; i_++) { \
              if (i_ >= bi_ && (i_ - bi_) % BLOCKS == 0) { \
                  const int k_ = (i_ - bi_) / BLOCKS; gtw = uint(k_ >> 5); gtb = 1u << (k_ & 31); \
              } \
          } \
      } }
#define Q4_NEXT(OUT_I, OUT_P) \
    OUT_I = -1; OUT_P = G; \
    while (gp < G) { \
        if (gword == 0u) { \
            gw++; \
            if (gw >= KW || gw * 32 >= gnk) { \
                gp++; gw = -1; \
                if (gp < G) { Q4_START } \
                continue; \
            } \
            gword = use_sparse ? (atomic_load_explicit(&kbits[gw], memory_order_relaxed) | (uint(gw) == gtw ? gtb : 0u)) \
                               : 0xffffffffu; \
            continue; \
        } \
        const int t_ = ctz(gword); \
        gword &= gword - 1u; \
        const int i_ = b0 + gp + (gw * 32 + t_) * BLOCKS; \
        if (i_ >= N || (!use_sparse && i_ >= qe)) { \
            continue; \
        } \
        OUT_I = i_; OUT_P = gp; \
        break; \
    }
    Q4_START

    U max_score = -metal::numeric_limits<U>::max();     // Limits<U>::finite_min in MLX's utils.h
    U sum_exp_score = 0;
    thread U o[v_per_thread] = {0};
    int cp = 0;                                         // the partition being accumulated
#define Q4_FLUSH \
    { const int ob_ = q_head_idx * BLOCKS + b0 + cp; \
      if (simd_lid == 0) { sums[ob_] = sum_exp_score; maxs[ob_] = max_score; } \
      device T* out_ = part + int64_t(ob_) * D + simd_lid * v_per_thread; \
      for (int i = 0; i < v_per_thread; i++) { out_[i] = static_cast<T>(o[i]); o[i] = 0; } \
      max_score = -metal::numeric_limits<U>::max(); sum_exp_score = 0; }

    while (true) {
        int ki[F];
        int kq[F];
        for (int j = 0; j < F; j++) {
            Q4_NEXT(ki[j], kq[j])
        }
        if (ki[0] < 0) {
            break;
        }
        T k_reg[F][qk_per_thread];
        T v_reg[F][v_per_thread];
        for (int j = 0; j < F; j++) {
            if (ki[j] >= 0) {
                const device T* kp = keys + int64_t(ki[j]) * ks;
                const device T* vp = values + int64_t(ki[j]) * vs;
                if (unit) {
                    for (int jj = 0; jj < qk_per_thread; jj++) {
                        k_reg[j][jj] = kp[jj];
                    }
                    for (int jj = 0; jj < v_per_thread; jj++) {
                        v_reg[j][jj] = vp[jj];
                    }
                } else {
                    for (int jj = 0; jj < qk_per_thread; jj++) {
                        k_reg[j][jj] = kp[jj * kis];
                    }
                    for (int jj = 0; jj < v_per_thread; jj++) {
                        v_reg[j][jj] = vp[jj * vis];
                    }
                }
            }
        }
        for (int j = 0; j < F; j++) {
            if (ki[j] < 0) {
                break;
            }
            while (cp < kq[j]) {
                Q4_FLUSH
                cp++;
            }
            U score = 0;
            for (int jj = 0; jj < qk_per_thread; jj++) {
                score += q[jj] * static_cast<U>(k_reg[j][jj]);
            }
            score = simd_sum(score);

            U new_max = max(max_score, score);
            U factor = fast::exp(max_score - new_max);
            U exp_score = fast::exp(score - new_max);
            max_score = new_max;
            sum_exp_score = sum_exp_score * factor + exp_score;
            for (int jj = 0; jj < v_per_thread; jj++) {
                o[jj] = o[jj] * factor + exp_score * static_cast<U>(v_reg[j][jj]);
            }
        }
        if (ki[F - 1] < 0) {
            break;
        }
    }
    while (cp < G) {
        Q4_FLUSH
        cp++;
    }
#undef Q4_START
#undef Q4_NEXT
#undef Q4_FLUSH
"""

# sdpa_vector_2pass_2 as in MLX 0.32.5, one query (q_seq_idx = 0)
_PASS2 = r"""
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int elem_per_thread = D / BD;
    typedef float U;

    thread U o[elem_per_thread] = {0};
    threadgroup U outputs[BN * BD];

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int head_idx = int(threadgroup_position_in_grid.x);
    const int q_offset = head_idx;
    const int blocks = int(sums_shape[1]);    // runtime, as stock (a template constant unrolls the loops: 896 threads max)
    const device T* partials = part + q_offset * blocks * D + simd_gid * D + simd_lid * elem_per_thread;
    const device float* sp = sums + q_offset * blocks;
    const device float* mp = maxs + q_offset * blocks;
    device T* outp = out + q_offset * D + simd_gid * elem_per_thread;

    U sum_exp_score = 0.0;
    U max_score = -metal::numeric_limits<U>::max();

    for (int b = 0; b < blocks / BN; ++b) {
        max_score = max(max_score, mp[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);

    for (int b = 0; b < blocks / BN; ++b) {
        U factor = fast::exp(mp[simd_lid + BN * b] - max_score);
        sum_exp_score += factor * sp[simd_lid + BN * b];
    }
    sum_exp_score = simd_sum(sum_exp_score);

    for (int b = 0; b < blocks / BN; ++b) {
        U factor = fast::exp(mp[simd_gid] - max_score);
        for (int i = 0; i < elem_per_thread; i++) {
            o[i] += factor * static_cast<U>(partials[i]);
        }
        mp += BN;
        sp += BN;
        partials += BN * D;
    }

    for (int i = 0; i < elem_per_thread; i++) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
        o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0) {
        for (int i = 0; i < elem_per_thread; i++) {
            outp[i] = static_cast<T>(o[i]);
        }
    }
"""

# pass 2 split over the head dimension (2026-12-10): threadgroup (head, slice) computes elements [slice * E, slice * E + E)
# of one head, E = D / S, with stock's arithmetic for each element unchanged: every threadgroup computes the head's
# max and sum with stock's code (all of stock's simdgroups already do, redundantly); simdgroup g accumulates
# partitions g, g + 32, ... in order, as in stock; lane l of the final simd_sum holds simdgroup l's accumulator, as in
# stock's transpose; then the same divide and cast. Only which thread holds which element changes (E / 32 per lane
# instead of 8). S = 1 is _PASS2 itself. Stock runs one threadgroup per head (16 for Qwen4) to read up to
# 16 x 1,024 x 256 partials; S threadgroups per head spread that read over more GPU cores.
_PASS2_SPLIT = r"""
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int E = D / S;
    constexpr int elem_per_thread = E / BD;
    typedef float U;

    thread U o[elem_per_thread] = {0};
    threadgroup U outputs[BN * BD];

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int head_idx = int(threadgroup_position_in_grid.x) / S;
    const int slice = int(threadgroup_position_in_grid.x) % S;
    const int q_offset = head_idx;
    const int blocks = int(sums_shape[1]);
    const device T* partials = part + q_offset * blocks * D + simd_gid * D + slice * E + simd_lid * elem_per_thread;
    const device float* sp = sums + q_offset * blocks;
    const device float* mp = maxs + q_offset * blocks;
    device T* outp = out + q_offset * D + slice * E + simd_gid * elem_per_thread;

    U sum_exp_score = 0.0;
    U max_score = -metal::numeric_limits<U>::max();

    for (int b = 0; b < blocks / BN; ++b) {
        max_score = max(max_score, mp[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);

    for (int b = 0; b < blocks / BN; ++b) {
        U factor = fast::exp(mp[simd_lid + BN * b] - max_score);
        sum_exp_score += factor * sp[simd_lid + BN * b];
    }
    sum_exp_score = simd_sum(sum_exp_score);

    for (int b = 0; b < blocks / BN; ++b) {
        U factor = fast::exp(mp[simd_gid] - max_score);
        for (int i = 0; i < elem_per_thread; i++) {
            o[i] += factor * static_cast<U>(partials[i]);
        }
        mp += BN;
        sp += BN;
        partials += BN * D;
    }

    for (int i = 0; i < elem_per_thread; i++) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
        o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0) {
        for (int i = 0; i < elem_per_thread; i++) {
            outp[i] = static_cast<T>(o[i]);
        }
    }
"""

# pass 2, prefetching (2026-12-10). attnlong's partition sweep: pass 2 grows ~0.6 us per 32 partitions per loop, as
# if each of stock's three loops (max, sum, partials) waited out one memory latency per step: the loop count is a
# runtime value, so nothing is unrolled and each step's load waits for the one before. Same arithmetic, same order,
# loads issued early:
# - sums and maxs go to threadgroup memory once (thread t loads partition t); the max loop and the sum loop read them
#   there in stock's order;
# - factor[b] = fast::exp(maxs[b] - max_score) is computed once per partition (by thread b) instead of by each
#   simdgroup that uses it -- the same expression on the same two floats;
# - the partials loop loads F steps ahead into registers, then accumulates them in stock's order (b ascending).
# With S > 1, threadgroup (head, slice) does D / S elements as in _PASS2_SPLIT. F steps x D/S/32 elements in registers.
_PASS2_FETCH = r"""
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int E = D / S;
    constexpr int elem_per_thread = E / BD;
    typedef float U;

    thread U o[elem_per_thread] = {0};
    threadgroup U outputs[BN * BD];
    threadgroup U tf[1024];          // maxs, then the factors (in place)
    threadgroup U ts[1024];          // sums

    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const uint tid = simd_gid * BN + simd_lid;
    const int head_idx = int(threadgroup_position_in_grid.x) / S;
    const int slice = int(threadgroup_position_in_grid.x) % S;
    const int q_offset = head_idx;
    const int blocks = int(sums_shape[1]);    // <= 1024 (one partition per thread)
    const int nb = blocks / BN;
    const device T* partials = part + q_offset * blocks * D + simd_gid * D + slice * E + simd_lid * elem_per_thread;
    device T* outp = out + q_offset * D + slice * E + simd_gid * elem_per_thread;

    if (int(tid) < blocks) {
        tf[tid] = maxs[q_offset * blocks + tid];
        ts[tid] = sums[q_offset * blocks + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    U sum_exp_score = 0.0;
    U max_score = -metal::numeric_limits<U>::max();
    for (int b = 0; b < nb; ++b) {
        max_score = max(max_score, tf[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < blocks) {
        tf[tid] = fast::exp(tf[tid] - max_score);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int b = 0; b < nb; ++b) {
        U factor = tf[simd_lid + BN * b];
        sum_exp_score += factor * ts[simd_lid + BN * b];
    }
    sum_exp_score = simd_sum(sum_exp_score);

    for (int b0 = 0; b0 < nb; b0 += F) {
        T pr[F][elem_per_thread];
        for (int j = 0; j < F; j++) {
            for (int i = 0; i < elem_per_thread; i++) {
                pr[j][i] = partials[(b0 + j) * BN * D + i];
            }
        }
        for (int j = 0; j < F; j++) {
            U factor = tf[simd_gid + BN * (b0 + j)];
            for (int i = 0; i < elem_per_thread; i++) {
                o[i] += factor * static_cast<U>(pr[j][i]);
            }
        }
    }

    for (int i = 0; i < elem_per_thread; i++) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
        o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0) {
        for (int i = 0; i < elem_per_thread; i++) {
            outp[i] = static_cast<T>(o[i]);
        }
    }
"""

_DEVC = None
_K = {}


def _devc():
    global _DEVC
    if _DEVC is None:
        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        _DEVC = str(info["architecture"])[-1]
    return _DEVC


def mlx_route(n_keys, q_heads, kv_heads, q_len=1):
    """(two_pass, blocks) as MLX 0.32.5 picks them for vector SDPA (scaled_dot_product_attention.cpp), with
    MLX_SDPA_BLOCKS honoured; two_pass False means MLX would use the single-pass kernel (not covered here)."""
    devc = _devc()
    if not (((devc in "ds") and n_keys >= 1024) or (kv_heads < q_heads and n_keys >= 4096)):
        return False, 0
    n_simds = (q_heads // kv_heads) * q_len
    if devc == "s":
        blocks = 64
        if n_keys > 1024 and n_simds > 4:
            blocks = 128 if n_keys <= 8192 else 256 if n_keys <= 32768 else 512 if n_keys <= 65536 else 1024
    elif devc == "d":
        blocks = 128
        if n_simds <= 2 and n_keys > 8192:
            blocks = 256
        elif n_simds >= 6:
            if 16384 <= n_keys < 65536:
                blocks = 512
            elif n_keys >= 65536:
                blocks = 1024
    else:
        blocks = 64 if n_simds >= 4 else 32
    env = int(os.environ.get("MLX_SDPA_BLOCKS", "0") or 0)
    if env > 0:
        blocks = ((env + 31) // 32) * 32
    return True, blocks


def _scale_literal(scale):
    bits = struct.unpack("<I", struct.pack("<f", float(scale)))[0]
    return f"as_type<float>(0x{bits:08x}u)"


def kwords(n_keys, blocks):
    """The list kernel's bitmap size (KW words, a bit per loop step: ceil(n_keys / blocks) steps), or 0 if too few."""
    return KW if (n_keys + blocks - 1) // blocks <= 32 * KW and blocks % 4 == 0 else 0


def _kernels(scale, kind="scan"):
    key = _scale_literal(scale)
    if (key, kind) not in _K:
        hdr = "#include <metal_simdgroup>\n#include <metal_atomic>\nusing namespace metal;\n"
        p1 = mx.fast.metal_kernel(
            name=f"fastq4_qsadec_p1{'l' if kind == 'list' else ''}_{key[17:25]}",
            input_names=["q_in", "k", "v", "sel", "qe_in"],
            output_names=["part", "sums", "maxs"],
            header=hdr,
            source=(_PASS1_LIST if kind == "list" else _PASS1).replace("SCALE", key),
            ensure_row_contiguous=False,
        )
        p2 = mx.fast.metal_kernel(
            name="fastq4_qsadec_p2",
            input_names=["part", "sums", "maxs"],
            output_names=["out"],
            header=hdr,
            source=_PASS2,
        )
        _K[key, kind] = (p1, p2)
    return _K[key, kind]


def _kernel_group(scale):
    key = _scale_literal(scale)
    if ("group", key) not in _K:
        _K["group", key] = mx.fast.metal_kernel(
            name=f"fastq4_qsadec_p1g_{key[17:25]}",
            input_names=["q_in", "k", "v", "sel", "qe_in"],
            output_names=["part", "sums", "maxs"],
            header="#include <metal_simdgroup>\n#include <metal_atomic>\nusing namespace metal;\n",
            source=_PASS1_GROUP.replace("SCALE", key),
            ensure_row_contiguous=False,
        )
    return _K["group", key]


def pass1(q, keys, values, sel, qe, *, scale, blocks, group=0, fetch=1):
    """Pass 1 alone: (part, sums, maxs). q (1, HQ, 1, D) contiguous; sel (TOPK,) int32; qe (1,) int32. group 0 = the
    list kernel; group G > 0 = _PASS1_GROUP with G partitions per threadgroup (G divides 4) and fetch depth F."""
    _, hq, _, d = q.shape
    hk, n = keys.shape[1], keys.shape[2]
    topk = sel.shape[-1]
    tpl = [("T", q.dtype), ("D", d), ("BLOCKS", blocks), ("KW", kwords(n, blocks)), ("TOPK", topk), ("CR", 4)]
    if group:
        if 4 % group or blocks % group or fetch < 1:
            raise ValueError(f"pass 1 group {group}, fetch {fetch}, blocks {blocks}")
        k, tpl, nz = _kernel_group(scale), tpl + [("G", group), ("F", fetch)], blocks // group
    else:
        k, nz = _kernels(scale, "list")[0], blocks
    return k(inputs=[q, keys, values, sel, qe], template=tpl, grid=(hk * 32, hq // hk, nz),
             threadgroup=(32, hq // hk, 1), output_shapes=[(hq, blocks, d), (hq, blocks), (hq, blocks)],
             output_dtypes=[q.dtype, mx.float32, mx.float32])


def _pass2_split():
    if "p2s" not in _K:
        _K["p2s"] = mx.fast.metal_kernel(
            name="fastq4_qsadec_p2s",
            input_names=["part", "sums", "maxs"],
            output_names=["out"],
            header="#include <metal_simdgroup>\nusing namespace metal;\n",
            source=_PASS2_SPLIT,
        )
    return _K["p2s"]


def _pass2_fetch():
    if "p2f" not in _K:
        _K["p2f"] = mx.fast.metal_kernel(
            name="fastq4_qsadec_p2f",
            input_names=["part", "sums", "maxs"],
            output_names=["out"],
            header="#include <metal_simdgroup>\nusing namespace metal;\n",
            source=_PASS2_FETCH,
        )
    return _K["p2f"]


def pass2(part, sums, maxs, split=1, fetch=0):
    """Pass 2 on pass 1's outputs: fetch 0 = stock's loops (_PASS2, or _PASS2_SPLIT if split > 1); fetch F > 0 =
    _PASS2_FETCH, loads F steps ahead (capped at the step count blocks / 32)."""
    hq, blocks, d = part.shape
    if split not in P2_SPLITS or blocks % 32 or blocks > 1024:
        raise ValueError(f"pass 2: split {split}, blocks {blocks}")
    if fetch:
        f = min(fetch, blocks // 32)
        k, tpl = _pass2_fetch(), [("T", part.dtype), ("D", d), ("S", split), ("F", f)]
    elif split > 1:
        k, tpl = _pass2_split(), [("T", part.dtype), ("D", d), ("S", split)]
    else:
        k, tpl = _K.get("p2") or _kernels_p2(), [("T", part.dtype), ("D", d)]
    return k(inputs=[part, sums, maxs], template=tpl, grid=(hq * split * 1024, 1, 1), threadgroup=(1024, 1, 1),
             output_shapes=[(hq, d)], output_dtypes=[part.dtype])[0]


def _kernels_p2():
    _K["p2"] = _kernels(1.0, "list")[1]
    return _K["p2"]


def words(n_keys):
    """The bitmap size for a cache of n_keys keys: the smallest of WORDS (up to MAX_WORDS) with a bit for every
    4-token block, or 0 (then stock runs)."""
    need = ((n_keys + 3) // 4 + 31) // 32
    for w in WORDS:
        if need <= w <= MAX_WORDS:
            return w
    return 0


def covered(queries, keys, values, selected_blocks, query_ends):
    """The route this module reproduces, or None (then stock runs). Shapes only; nothing is evaluated."""
    if not all(isinstance(a, mx.array) for a in (queries, keys, values, selected_blocks, query_ends)):
        return None
    if queries.ndim != 4 or keys.ndim != 4 or values.ndim != 4 or selected_blocks.ndim != 3:
        return None
    b, hq, lq, d = queries.shape
    if b != 1 or lq != 1 or d != 256 or keys.shape[0] != 1 or values.shape != keys.shape or keys.shape[-1] != d:
        return None
    if queries.dtype not in (mx.bfloat16, mx.float16) or keys.dtype != queries.dtype or values.dtype != queries.dtype:
        return None
    hk = keys.shape[1]
    if hk <= 0 or hq % hk or (hq // hk) * 32 > 1024:
        return None
    n = keys.shape[2]
    if selected_blocks.shape[:2] != (1, 1):
        return None
    if mx.default_device() != mx.gpu:
        return None
    two, blocks = mlx_route(n, hq, hk)
    if not two or blocks % 32 or (KERNEL == "list" and not kwords(n, blocks)) or (KERNEL != "list" and not words(n)):
        return None
    return blocks


def _p1_call(p1, kind, q, keys, values, sel, qe, d, blocks, n, topk, hk, hq):
    return p1(
        inputs=[q, keys, values, sel, qe],
        template=([("T", q.dtype), ("D", d), ("BLOCKS", blocks), ("KW", kwords(n, blocks)), ("TOPK", topk), ("CR", 4)]
                  if kind == "list" else
                  [("T", q.dtype), ("D", d), ("BLOCKS", blocks), ("NWORDS", words(n)), ("TOPK", topk), ("CR", 4)]),
        grid=(hk * 32, hq // hk, blocks),
        threadgroup=(32, hq // hk, 1),
        output_shapes=[(hq, blocks, d), (hq, blocks), (hq, blocks)],
        output_dtypes=[q.dtype, mx.float32, mx.float32],
    )


def sparse_decode(queries, keys, values, selected_blocks, query_ends, *, scale, block_size, blocks, kernel=None,
                  split=None, fetch=None, group=None, p1fetch=None):
    """Same output bits as stock's masked 2-pass vector SDPA for one decode query (see the module docstring).
    kernel: "list" or "scan" (default KERNEL). split: pass 2 threadgroups per head, one of P2_SPLITS (default
    P2_SPLIT); fetch: pass 2 load depth (default P2_FETCH; 0 = stock's loops). split 1, fetch 0 = stock's pass 2.
    group: with the list kernel, pass 1 partitions per threadgroup (default P1_GROUP; 0 = the list kernel itself);
    p1fetch: its K/V load depth (default P1_FETCH)."""
    if block_size != 4:
        raise ValueError("compress ratio 4 only")
    _, hq, _, d = queries.shape
    hk, n = keys.shape[1], keys.shape[2]
    topk = selected_blocks.shape[-1]
    kind = kernel or KERNEL
    p1, p2 = _kernels(scale, kind)
    q = mx.contiguous(queries)
    sel = mx.contiguous(selected_blocks.astype(mx.int32).reshape(-1))
    qe = mx.contiguous(query_ends.astype(mx.int32).reshape(-1))
    g = P1_GROUP if group is None else group
    if kind == "list" and g:
        part, sums, maxs = pass1(q, keys, values, sel, qe, scale=scale, blocks=blocks, group=g,
                                 fetch=P1_FETCH if p1fetch is None else p1fetch)
    else:
        part, sums, maxs = _p1_call(p1, kind, q, keys, values, sel, qe, d, blocks, n, topk, hk, hq)
    sp = split or P2_SPLIT
    fe = P2_FETCH if fetch is None else fetch
    if sp == 1 and not fe:
        out = p2(
            inputs=[part, sums, maxs],
            template=[("T", q.dtype), ("D", d)],
            grid=(hq * 1024, 1, 1),
            threadgroup=(1024, 1, 1),
            output_shapes=[(hq, d)],
            output_dtypes=[q.dtype],
        )[0]
    else:
        out = pass2(part, sums, maxs, sp, fe)
    STATS["calls"] += 1
    return out.reshape(queries.shape)


_stock_dispatch = LANG.dispatch_qsa_attention


def dispatch(queries, keys, values, block_indices, query_ends, *, cache, scale, block_size, causal, mask,
             mask_factory, allow_sparse_decode=False):
    """`dispatch_qsa_attention` with the sparse decode route for the case stock sends to masked dense decode."""
    if causal and mask is None and not allow_sparse_decode and not hasattr(cache, "bits"):
        plan = QK.select_qsa_execution_plan(queries, keys, values, block_indices, query_ends,
                                            block_size=block_size, causal=causal)
        if plan is QK.QSAExecutionPlan.DENSE_DECODE:
            blocks = covered(queries, keys, values, block_indices, query_ends)
            if blocks:
                return sparse_decode(queries, keys, values, block_indices, query_ends, scale=scale,
                                     block_size=block_size, blocks=blocks)
    STATS["stock"] += 1
    return _stock_dispatch(queries, keys, values, block_indices, query_ends, cache=cache, scale=scale,
                           block_size=block_size, causal=causal, mask=mask, mask_factory=mask_factory,
                           allow_sparse_decode=allow_sparse_decode)


def install():
    LANG.dispatch_qsa_attention = dispatch


def uninstall():
    LANG.dispatch_qsa_attention = _stock_dispatch
