"""The QSA indexer's block selection after the scores matmul, in one Metal kernel, bit-exact with stock (mlx-vlm 0.8.3).

Stock, per attention layer and decode step, after `scores = q32 @ block_keys32^T` (shape (1, NH, 1, N), float32):

    scores = mx.sum(mx.maximum(scores, 0), axis=1) / math.sqrt(head_dim)
    scores = mx.where(block_ids < complete_counts, scores, -inf)
    selected = mx.argpartition(scores, kth=-K, axis=-1)[..., -K:].astype(mx.int32)
    selected = mx.where(selected < complete_counts, selected, -1)

plus the small int arrays query_ends, visible_counts, complete_counts: about 15 small dependent kernels (the merge
sort alone is 1 kernel up to its block size and 3 more per merge pass above it).

Here (one threadgroup of TG threads, `select`); thread t holds the keys of blocks [t * C, t * C + C) in registers:
  1. per block i: s = sum over heads of relu (MLX's Maximum: NaN stays, else x > 0 ? x : +0), accumulated as
     MLX's reduction does (init 0, total = x + total, heads in order; checked bit for bit against stock's scores in
     check_qsasel.py), then s / scale (MLX's Divide), -inf past complete_counts;
  2. a 32-bit key that orders like MLX's sort comparator: NaN above everything and all NaNs equal, -0 equal to +0;
     past N the key is 0, below every real key (the smallest, -inf's, is 0x007FFFFF), so it is never selected;
  3. radix select of the K-th largest key T, 4-bit digits from the top: each thread counts its keys per digit in
     four words of 8-bit fields, the 16 counts are summed per simdgroup (16-bit fields) and then across
     simdgroups by every simdgroup itself (one barrier per pass, counts double-buffered); it stops early once the
     keys under the current prefix are exactly the ones still needed (then all of them are taken);
  4. the K winners in index order into threadgroup memory: every key above T, and of the keys equal to T the ones
     with the largest indices (what the last K of a stable ascending sort keeps);
  5. the winners sorted by (key, index): a bitonic sort inside each simdgroup (32 winners), then each winner's
     rank by binary search in the other simdgroups' sorted runs, and out[rank] = index < complete_counts ? index
     : -1 (K a multiple of 32, K <= TG).

This is what argpartition returns only because MLX 0.32.5's Metal ArgPartition runs the full stable merge argsort
(checked in check_qsasel.py: argpartition's last K equal argsort's last K, ties included). The output order is
ascending (score, index), as stock's.

One row only (decode: batch 1, one query), N >= K. Up to MAX_N blocks the kernel runs (the keys must fit in
registers); above it `select` runs stock's code (same result, stock's cost).
"""
import math
import struct

import mlx.core as mx

TG = 1024      # threads in the one threadgroup (512 up to SMALL_N blocks: faster there, measured)
SMALL_N = 4096
MAX_C = 8      # keys per thread (registers); MAX_N = TG * MAX_C
MAX_N = TG * MAX_C
_K = {}
_CC = {}       # complete_count -> its int32 array (shared by the layers of a step)

_SRC = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint tpg = threads_per_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint nsg = (tpg + 31u) / 32u;
    const int N = scores_shape[3];
    const int cc = prm[0];
    const float sc = as_type<float>(uint(SCB));
    threadgroup uint cnt[2 * 32 * 8];     // per pass (double-buffered): per simdgroup, 8 words of 2 16-bit counts
    threadgroup uint scn[2 * 32 + 1];     // the winners' scan
    threadgroup uint sk[K];
    threadgroup uint si[K];

    const uint lo = tid * uint(C);
    uint kr[C];

    // 1-2: scores -> sortable keys
    for (uint c = 0; c < uint(C); ++c) {
        const uint i = lo + c;
        uint k = 0u;
        if (int(i) < N) {
            float s = 0.0f;
            for (int h = 0; h < NH; ++h) {
                float x = scores[uint(h) * uint(N) + i];
                float r = metal::isnan(x) ? x : (x > 0.0f ? x : 0.0f);
                s = r + s;
            }
            s = s / sc;
            if (!(int(i) < cc)) {
                s = -INFINITY;
            }
            DBG_WRITE
            if (metal::isnan(s)) {
                k = 0xFFFFFFFFu;
            } else {
                uint b = as_type<uint>(s == 0.0f ? 0.0f : s);
                k = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
            }
        }
        kr[c] = k;
    }

    // 3: radix select of the K-th largest key
    uint prefix = 0u, pmask = 0u, need = uint(K);
    uint T = 0u;
    bool done = false;
    for (int pass = 0; pass < 8; ++pass) {
        const uint shift = uint(28 - 4 * pass);
        // per-thread counts of digit d under the prefix: word d >> 2, 8-bit field d & 3 (C <= 255)
        uint a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        for (uint c = 0; c < uint(C); ++c) {
            const uint k = kr[c];
            const uint d = (k >> shift) & 15u;
            const uint inc = ((k & pmask) == prefix) ? (1u << ((d & 3u) << 3)) : 0u;
            const uint q = d >> 2;
            a0 += (q == 0u) ? inc : 0u;
            a1 += (q == 1u) ? inc : 0u;
            a2 += (q == 2u) ? inc : 0u;
            a3 += (q == 3u) ? inc : 0u;
        }
        // 16-bit fields (a simdgroup holds at most 32 * C keys): word 2q has digits 4q (low), 4q + 2 (high);
        // word 2q + 1 has digits 4q + 1, 4q + 3
        const uint w0 = simd_sum(a0 & 0x00FF00FFu), w1 = simd_sum((a0 >> 8) & 0x00FF00FFu);
        const uint w2 = simd_sum(a1 & 0x00FF00FFu), w3 = simd_sum((a1 >> 8) & 0x00FF00FFu);
        const uint w4 = simd_sum(a2 & 0x00FF00FFu), w5 = simd_sum((a2 >> 8) & 0x00FF00FFu);
        const uint w6 = simd_sum(a3 & 0x00FF00FFu), w7 = simd_sum((a3 >> 8) & 0x00FF00FFu);
        threadgroup uint* cb = cnt + uint(pass & 1) * 256u;
        if (lane == 0) {
            cb[sg * 8u + 0u] = w0; cb[sg * 8u + 1u] = w1; cb[sg * 8u + 2u] = w2; cb[sg * 8u + 3u] = w3;
            cb[sg * 8u + 4u] = w4; cb[sg * 8u + 5u] = w5; cb[sg * 8u + 6u] = w6; cb[sg * 8u + 7u] = w7;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // every simdgroup sums over the simdgroups (TG * C < 65536, so 16-bit fields hold the totals)
        uint t[8];
        for (int z = 0; z < 8; ++z) {
            t[z] = simd_sum(lane < nsg ? cb[lane * 8u + uint(z)] : 0u);
        }
        // lane l < 16 takes digit 15 - l; inclusive prefix sum = count(digit >= 15 - l)
        const uint dg = 15u - (lane & 15u);
        const uint wi = 2u * (dg >> 2) + (dg & 1u);
        uint wv = 0u;
        for (int z = 0; z < 8; ++z) {
            wv = (uint(z) == wi) ? t[z] : wv;
        }
        const uint cd = lane < 16u ? (((dg & 3u) >> 1) ? (wv >> 16) : (wv & 0xFFFFu)) : 0u;
        const uint ge = simd_prefix_inclusive_sum(cd);
        // count(digit >= d) is non-increasing in d and count(digit >= 0) >= need: the K-th largest has the largest
        // d with count(digit >= d) >= need, at lane l0 = 15 - d, the first lane where it holds
        const uint l0 = 16u - simd_sum((lane < 16u && ge >= need) ? 1u : 0u);
        const uint gab = simd_shuffle(ge, ushort(l0 == 0u ? 0u : l0 - 1u));
        const uint above = l0 == 0u ? 0u : gab;            // count(digit > d)
        const uint eqd = simd_shuffle(ge, ushort(l0)) - above;
        const uint d = 15u - l0;
        prefix |= d << shift;
        pmask |= 15u << shift;
        need -= above;
        if (eqd == need && prefix != 0u) {
            // the keys under the prefix are exactly the ones still needed: take every key >= prefix
            T = prefix - 1u;
            need = 0u;
            done = true;
            break;
        }
    }
    if (!done) {
        T = prefix;
    }

    // 4: winners in index order. One packed scan: (keys above T) << 16 | (keys equal to T)
    uint cgt = 0u, ceq = 0u;
    for (uint c = 0; c < uint(C); ++c) {
        const uint k = kr[c];
        cgt += (k > T) ? 1u : 0u;
        ceq += (k == T) ? 1u : 0u;
    }
    const uint v = (cgt << 16) | ceq;
    const uint ex = simd_prefix_exclusive_sum(v);
    const uint st = simd_sum(v);
    if (lane == 0) {
        scn[sg] = st;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const uint w = lane < nsg ? scn[lane] : 0u;
        const uint we = simd_prefix_exclusive_sum(w);
        const uint wt = simd_sum(w);
        if (lane < nsg) {
            scn[32u + lane] = we;
        }
        if (lane == 0) {
            scn[64] = wt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint before = scn[32u + sg] + ex;
    const uint gb = before >> 16, eb = before & 0xFFFFu, et = scn[64] & 0xFFFFu;
    const uint cut = et - need;              // keys equal to T with tie rank >= cut are taken
    uint p = gb + (eb > cut ? eb - cut : 0u);
    uint m = eb;
    for (uint c = 0; c < uint(C); ++c) {
        const uint k = kr[c];
        if (k > T) {
            sk[p] = k;
            si[p] = lo + c;
            ++p;
        } else if (k == T) {
            if (m >= cut) {
                sk[p] = k;
                si[p] = lo + c;
                ++p;
            }
            ++m;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5: sort the winners by (key, index). Winner w (index order) sits in simdgroup w / 32: a bitonic sort by
    // (key, w) inside each simdgroup gives K / 32 sorted runs; a winner's rank is its place in its own run plus,
    // for each other run, the number of its keys below: <= for earlier runs (smaller indices), < for later ones
    uint k5 = 0u, i5 = 0u;
    if (tid < uint(K)) {
        k5 = sk[tid];
        i5 = si[tid];
        uint w5 = tid;
        for (uint size = 2u; size <= 32u; size <<= 1) {
            for (uint stride = size >> 1; stride > 0u; stride >>= 1) {
                const uint ko = simd_shuffle_xor(k5, ushort(stride));
                const uint wo = simd_shuffle_xor(w5, ushort(stride));
                const uint io = simd_shuffle_xor(i5, ushort(stride));
                const bool other_less = ko < k5 || (ko == k5 && wo < w5);
                const bool low = (lane & stride) == 0u, up = (lane & size) == 0u;
                if ((low == up) ? other_less : !other_less) {
                    k5 = ko;
                    w5 = wo;
                    i5 = io;
                }
            }
        }
        sk[tid] = k5;          // only this thread read sk[tid]
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(K)) {
        uint rank = lane;
        for (uint g = 0u; g < uint(K / 32); ++g) {
            if (g == sg) {
                continue;
            }
            const threadgroup uint* a = sk + g * 32u;
            uint ix = 0u;
            if (g < sg) {
                for (uint st = 16u; st > 0u; st >>= 1) {
                    ix += (a[ix + st - 1u] <= k5) ? st : 0u;
                }
                ix += (a[ix] <= k5) ? 1u : 0u;
            } else {
                for (uint st = 16u; st > 0u; st >>= 1) {
                    ix += (a[ix + st - 1u] < k5) ? st : 0u;
                }
                ix += (a[ix] < k5) ? 1u : 0u;
            }
            rank += ix;
        }
        const int idx = int(i5);
        sel[rank] = idx < cc ? idx : -1;
    }
"""


def _kernel(debug):
    if debug not in _K:
        outs = ["sel"] + (["dbg"] if debug else [])
        _K[debug] = mx.fast.metal_kernel(name=f"fastq4_qsasel{'_dbg' if debug else ''}",
                                         input_names=["scores", "prm"], output_names=outs,
                                         source=_SRC.replace("DBG_WRITE", "dbg[i] = s;" if debug else ""),
                                         ensure_row_contiguous=True)
    return _K[debug]


def _stock(scores, complete_count, topk, head_dim, debug):
    """mlx-vlm 0.8.3's code (one decode row), for N above MAX_N."""
    n = scores.shape[-1]
    cc = mx.array([[complete_count]], dtype=mx.int32)
    s = mx.sum(mx.maximum(scores, 0), axis=1) / math.sqrt(head_dim)
    s = mx.where(mx.arange(n, dtype=mx.int32)[None, None] < cc[..., None], s, -mx.inf)
    sel = mx.argpartition(s, kth=-topk, axis=-1)[..., -topk:].astype(mx.int32)
    sel = mx.where(sel < cc[..., None], sel, -1)
    return (sel, s) if debug else sel


def select(scores, complete_count, topk, head_dim, debug=False, tg=None):
    """scores (1, NH, 1, N) float32, the indexer's q @ k^T; complete_count, topk, head_dim Python ints.
    Returns stock's selected_blocks, (1, 1, topk) int32 (and, if debug, the masked scores (1, 1, N) float32)."""
    _, nh, one, n = scores.shape
    assert scores.dtype == mx.float32 and one == 1 and topk <= n and topk % 32 == 0
    tg = tg or (TG // 2 if n <= SMALL_N else TG)
    assert topk <= tg
    if n > tg * MAX_C:
        return _stock(scores, complete_count, topk, head_dim, debug)
    c = 1
    while c * tg < n:
        c *= 2
    prm = _CC.get(complete_count)
    if prm is None:
        if len(_CC) > 64:
            _CC.clear()
        prm = _CC[complete_count] = mx.array([complete_count], dtype=mx.int32)
    # the divisor as MLX makes it: the Python float sqrt(head_dim) rounded to float32, passed as its bits
    scb = struct.unpack("<i", struct.pack("<f", math.sqrt(head_dim)))[0]
    outs = _kernel(debug)(
        inputs=[scores, prm],
        template=[("NH", nh), ("K", topk), ("C", c), ("SCB", scb)],
        grid=(tg, 1, 1), threadgroup=(tg, 1, 1),
        output_shapes=[(1, 1, topk)] + ([(1, 1, n)] if debug else []),
        output_dtypes=[mx.int32] + ([mx.float32] if debug else []))
    return (outs[0], outs[1]) if debug else outs[0]
