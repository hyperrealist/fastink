"""The QSA indexer's block selection, bit-exact with stock (mlx-vlm 0.8.3): qsasel's algorithm with cheaper steps.

Same contract and same result as qsasel.select (one kernel up to MAX_N blocks) and qsaselx.select (two kernels above:
per-chunk top-K, then a merge). What changes, per step of qsasel's kernel (exploratory profile 2026-12-10, model-free:
at 514 / 8,192 blocks the kernel spent about 3 / 23 µs loading, 19 / 22 µs in the radix select at about 2 µs per
pass, and 11 / 10 µs sorting the winners):

  ownership  simdgroup s holds the keys [s * 32 * C, (s + 1) * 32 * C) as before, but lane l holds keys
             s * 32 * C + c * 32 + l (c < C) instead of l * C + c: the score loads coalesce. Index order is (s, c, l).
  3          per pass, the 16 digit counts (8 words of two 16-bit fields) are reduce-scattered over the simdgroup with
             9 shuffles (lane l ends with word (l >> 2) & 7) instead of 8 full simd_sums; across simdgroups each lane
             sums one word over a quarter of the simdgroups (threadgroup loads) and 2 shuffles finish it, instead of 8
             more simd_sums. The digit search after it is qsasel's.
  4          the winners' places come from ballots per c (popcounts of the lanes below), in the new index order.
  5          the binary searches into the other simdgroups' sorted runs run interleaved (one step of all runs at a
             time) instead of one run after another.

Integer counts are exact in any order; the keys, the threshold, the tie rule and the (key, index) order are qsasel's,
so the output is the same bit for bit (checked in check_qsasel2.py against stock and against qsasel / qsaselx).
"""
import math
import struct

import mlx.core as mx

from fastq4 import qsasel

TG = 1024
SMALL_N = 4096        # 512 threads up to here (as qsasel)
MAX_C = 8
MAX_N = TG * MAX_C
MAXB_CAND = 8192      # the merge kernel holds TGB * 8 candidates
TGB = 1024
_K = {}
_CC = qsasel._CC

_HEAD = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint tpg = threads_per_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint nsg = (tpg + 31u) / 32u;
    const int cc = prm[0];
    threadgroup uint cnt[2 * 32 * 8];
    threadgroup uint scn[2 * 32 + 1];
    threadgroup uint sk[K];
    threadgroup uint si[K];
    uint kr[C];
"""

# steps 1-2 for the score kernels (ONE: base 0, A: the chunk's first block); `gi` is the block index
_KEYS_SCORES = """
    const int N = scores_shape[3];
    const float sc = as_type<float>(uint(SCB));
    for (uint c = 0; c < uint(C); ++c) {
        const uint i = GBASE + (sg * uint(C) + c) * 32u + lane;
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
"""

# the merge kernel's keys: candidates (chunk after chunk, each in index order), 0 past the end
_KEYS_CAND = """
    const int M = ck_shape[0];
    for (uint c = 0; c < uint(C); ++c) {
        const uint i = (sg * uint(C) + c) * 32u + lane;
        kr[c] = int(i) < M ? ck[i] : 0u;
    }
"""

_STEPS_345 = """
    // 3: radix select of the K-th largest key (qsasel's digit search; cheaper counting)
    uint prefix = 0u, pmask = 0u, need = uint(K);
    uint T = 0u;
    bool done = false;
    const bool b4 = (lane & 16u) != 0u, b3 = (lane & 8u) != 0u, b2 = (lane & 4u) != 0u;
    for (int pass = 0; pass < 8; ++pass) {
        const uint shift = uint(28 - 4 * pass);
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
        // words of 16-bit fields: word 2q has digits 4q (low), 4q + 2 (high); word 2q + 1 has 4q + 1, 4q + 3
        const uint w0 = a0 & 0x00FF00FFu, w1 = (a0 >> 8) & 0x00FF00FFu;
        const uint w2 = a1 & 0x00FF00FFu, w3 = (a1 >> 8) & 0x00FF00FFu;
        const uint w4 = a2 & 0x00FF00FFu, w5 = (a2 >> 8) & 0x00FF00FFu;
        const uint w6 = a3 & 0x00FF00FFu, w7 = (a3 >> 8) & 0x00FF00FFu;
        // reduce-scatter over the simdgroup: lane l ends with the simdgroup's total of word (l >> 2) & 7
        const uint r0 = (b4 ? w4 : w0) + simd_shuffle_xor(b4 ? w0 : w4, ushort(16));
        const uint r1 = (b4 ? w5 : w1) + simd_shuffle_xor(b4 ? w1 : w5, ushort(16));
        const uint r2 = (b4 ? w6 : w2) + simd_shuffle_xor(b4 ? w2 : w6, ushort(16));
        const uint r3 = (b4 ? w7 : w3) + simd_shuffle_xor(b4 ? w3 : w7, ushort(16));
        const uint u0 = (b3 ? r2 : r0) + simd_shuffle_xor(b3 ? r0 : r2, ushort(8));
        const uint u1 = (b3 ? r3 : r1) + simd_shuffle_xor(b3 ? r1 : r3, ushort(8));
        uint v = (b2 ? u1 : u0) + simd_shuffle_xor(b2 ? u0 : u1, ushort(4));
        v += simd_shuffle_xor(v, ushort(2));
        v += simd_shuffle_xor(v, ushort(1));
        threadgroup uint* cb = cnt + uint(pass & 1) * 256u;
        if ((lane & 3u) == 0u) {
            cb[sg * 8u + (lane >> 2)] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // totals over the simdgroups (TG * C < 65536, so 16-bit fields hold them): lane l sums word l & 7 over the
        // simdgroups l >> 3, (l >> 3) + 4, ...; then lanes l, l ^ 8, l ^ 16, l ^ 24 combine
        uint tt = 0u;
        for (uint s = lane >> 3; s < nsg; s += 4u) {
            tt += cb[s * 8u + (lane & 7u)];
        }
        tt += simd_shuffle_xor(tt, ushort(8));
        tt += simd_shuffle_xor(tt, ushort(16));
        // lane l < 16 takes digit 15 - l; inclusive prefix sum = count(digit >= 15 - l)
        const uint dg = 15u - (lane & 15u);
        const uint wi = 2u * (dg >> 2) + (dg & 1u);
        const uint wv = simd_shuffle(tt, ushort(wi));
        const uint cd = lane < 16u ? (((dg & 3u) >> 1) ? (wv >> 16) : (wv & 0xFFFFu)) : 0u;
        const uint ge = simd_prefix_inclusive_sum(cd);
        const uint l0 = 16u - simd_sum((lane < 16u && ge >= need) ? 1u : 0u);
        const uint gab = simd_shuffle(ge, ushort(l0 == 0u ? 0u : l0 - 1u));
        const uint above = l0 == 0u ? 0u : gab;            // count(digit > d)
        const uint eqd = simd_shuffle(ge, ushort(l0)) - above;
        const uint d = 15u - l0;
        prefix |= d << shift;
        pmask |= 15u << shift;
        need -= above;
        if (eqd == need && prefix != 0u) {
            T = prefix - 1u;
            need = 0u;
            done = true;
            break;
        }
    }
    if (!done) {
        T = prefix;
    }

    // 4: winners in index order (s, c, l): every key above T, and of the keys equal to T the ones with the largest
    // indices. Per c, ballots give the keys above / equal in the lanes below (recomputed in the second loop rather
    // than kept). The second loop stays rolled and reads kr through a select chain with static indices: unrolled,
    // the compiler held every c's ballots at once and C 8 kernels could not launch 1,024 threads (limit 832,
    // 2026-12-10); a rolled loop with kr[c] would make kr an indexed array.
    const uint lt = (1u << lane) - 1u;      // made here, not in the head: held through step 3 it kept kernel A
                                            // (C 8) below 1,024 threads (limit 896, 2026-12-10)
    uint cgt = 0u, ceq = 0u;
    for (uint c = 0; c < uint(C); ++c) {
        const uint k = kr[c];
        cgt += popcount(uint(static_cast<simd_vote::vote_t>(simd_ballot(k > T))));
        ceq += popcount(uint(static_cast<simd_vote::vote_t>(simd_ballot(k == T))));
    }
    if (lane == 0) {
        scn[sg] = (cgt << 16) | ceq;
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
    const uint before = scn[32u + sg];
    uint gb = before >> 16, eb = before & 0xFFFFu;
    const uint et = scn[64] & 0xFFFFu;
    const uint cut = et - need;              // keys equal to T with tie rank >= cut are taken
    _Pragma("clang loop unroll(disable)")
    for (uint c = 0; c < uint(C); ++c) {
        uint k = kr[0];
        for (uint j = 1u; j < uint(C); ++j) {
            k = (c == j) ? kr[j] : k;
        }
        const uint mg = uint(static_cast<simd_vote::vote_t>(simd_ballot(k > T)));
        const uint me = uint(static_cast<simd_vote::vote_t>(simd_ballot(k == T)));
        const uint gk = gb + popcount(mg & lt), ek = eb + popcount(me & lt);
        if (k > T || (k == T && ek >= cut)) {
            const uint p = gk + (ek > cut ? ek - cut : 0u);
            sk[p] = k;
            si[p] = IDX0 + (sg * uint(C) + c) * 32u + lane;
        }
        gb += popcount(mg);
        eb += popcount(me);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""

_STEP5 = """
    // 5: sort the winners by (key, index): a bitonic sort by (key, w) inside each simdgroup (K / 32 sorted runs),
    // then each winner's rank = its place in its run + per other run the keys below (<= for earlier runs, < for
    // later): all runs' binary searches advance together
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
        uint ix[K / 32];
        #pragma unroll
        for (uint g = 0u; g < uint(K / 32); ++g) {
            ix[g] = 0u;
        }
        #pragma unroll
        for (uint st = 16u; st > 0u; st >>= 1) {
            #pragma unroll
            for (uint g = 0u; g < uint(K / 32); ++g) {
                const uint a = sk[g * 32u + ix[g] + st - 1u];
                ix[g] += ((g < sg) ? (a <= k5) : (a < k5)) ? st : 0u;
            }
        }
        uint rank = lane;
        #pragma unroll
        for (uint g = 0u; g < uint(K / 32); ++g) {
            const uint a = sk[g * 32u + ix[g]];
            const uint n = ix[g] + (((g < sg) ? (a <= k5) : (a < k5)) ? 1u : 0u);
            rank += (g == sg) ? 0u : n;
        }
        OUT5
    }
"""

_OUT_ONE = """const int idx = int(i5);
        sel[rank] = idx < cc ? idx : -1;"""
_OUT_B = """const int idx = ci[i5];
        sel[rank] = idx < cc ? idx : -1;"""

_COPY_A = """
    // copy-out: the chunk's K winners, in index order
    if (tid < uint(K)) {
        ck[g * uint(K) + tid] = sk[tid];
        ci[g * uint(K) + tid] = int(si[tid]);
    }
"""


def _src(kind, debug):
    if kind == "one":
        keys = _KEYS_SCORES.replace("GBASE", "0u")
        return (_HEAD + keys + _STEPS_345.replace("IDX0", "0u") + _STEP5.replace("OUT5", _OUT_ONE)).replace(
            "DBG_WRITE", "dbg[i] = s;" if debug else "")
    if kind == "a":
        keys = ("\n    const uint g = threadgroup_position_in_grid.x;\n"
                + _KEYS_SCORES.replace("GBASE", "g * tpg * uint(C)"))
        return (_HEAD + keys + _STEPS_345.replace("IDX0", "g * tpg * uint(C)") + _COPY_A).replace(
            "DBG_WRITE", "dbg[i] = s;" if debug else "")
    assert kind == "b"
    return _HEAD + _KEYS_CAND + _STEPS_345.replace("IDX0", "0u") + _STEP5.replace("OUT5", _OUT_B)


def _kernel(kind, debug=False):
    key = (kind, debug)
    if key not in _K:
        ins = {"one": ["scores", "prm"], "a": ["scores", "prm"], "b": ["ck", "ci", "prm"]}[kind]
        outs = {"one": ["sel"], "a": ["ck", "ci"], "b": ["sel"]}[kind] + (["dbg"] if debug else [])
        _K[key] = mx.fast.metal_kernel(name=f"fastq4_qsasel2_{kind}{'_dbg' if debug else ''}", input_names=ins,
                                       output_names=outs, source=_src(kind, debug), ensure_row_contiguous=True)
    return _K[key]


def _prm(complete_count):
    prm = _CC.get(complete_count)
    if prm is None:
        if len(_CC) > 64:
            _CC.clear()
        prm = _CC[complete_count] = mx.array([complete_count], dtype=mx.int32)
    return prm


def _scb(head_dim):
    # the divisor as MLX makes it: the Python float sqrt(head_dim) rounded to float32, passed as its bits
    return struct.unpack("<i", struct.pack("<f", math.sqrt(head_dim)))[0]


def plan(n, topk, ch=None, tga=None):
    """Two-kernel plan (as qsaselx.plan): (chunk blocks, threads of A, chunks, keys per thread of A, of B)."""
    if ch is None:
        ch = 2048
        while -(-n // ch) * topk > MAXB_CAND:
            ch *= 2
    tga = tga or min(1024, ch)
    assert ch % tga == 0 and ch // tga <= MAX_C and topk <= tga and tga % 32 == 0
    g = -(-n // ch)
    m = g * topk
    assert m <= MAXB_CAND, (n, ch, m)
    cb = 1
    while cb * TGB < m:
        cb *= 2
    return ch, tga, g, ch // tga, cb


def select(scores, complete_count, topk, head_dim, debug=False, tg=None, ch=None, tga=None):
    """Same contract as qsasel.select: scores (1, NH, 1, N) float32, the indexer's q @ k^T; returns stock's
    selected_blocks (1, 1, topk) int32 (and, if debug, the masked scores (1, 1, N) float32). One kernel up to MAX_N
    blocks (unless ch is given), two above."""
    _, nh, one, n = scores.shape
    assert scores.dtype == mx.float32 and one == 1 and topk <= n and topk % 32 == 0
    prm = _prm(complete_count)
    scb = _scb(head_dim)
    if ch is None and n <= MAX_N:
        tg = tg or (TG // 2 if n <= SMALL_N else TG)
        assert topk <= tg and tg % 32 == 0
        c = 1
        while c * tg < n:
            c *= 2
        outs = _kernel("one", debug)(
            inputs=[scores, prm], template=[("NH", nh), ("K", topk), ("C", c), ("SCB", scb)],
            grid=(tg, 1, 1), threadgroup=(tg, 1, 1),
            output_shapes=[(1, 1, topk)] + ([(1, 1, n)] if debug else []),
            output_dtypes=[mx.int32] + ([mx.float32] if debug else []))
        return (outs[0], outs[1]) if debug else outs[0]
    ch, tga, g, ca, cb = plan(n, topk, ch, tga)
    outs = _kernel("a", debug)(
        inputs=[scores, prm], template=[("NH", nh), ("K", topk), ("C", ca), ("SCB", scb)],
        grid=(g * tga, 1, 1), threadgroup=(tga, 1, 1),
        output_shapes=[(g * topk,), (g * topk,)] + ([(1, 1, n)] if debug else []),
        output_dtypes=[mx.uint32, mx.int32] + ([mx.float32] if debug else []))
    sel = _kernel("b")(inputs=[outs[0], outs[1], prm], template=[("K", topk), ("C", cb)],
                       grid=(TGB, 1, 1), threadgroup=(TGB, 1, 1),
                       output_shapes=[(1, 1, topk)], output_dtypes=[mx.int32])[0]
    return (sel, outs[2]) if debug else sel
