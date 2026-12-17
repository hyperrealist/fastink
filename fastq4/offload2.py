"""E0 expert-offload device for Qwen4 (2026-12-14; bench/2026-12-14-q4-f16eng README Amendment 3).

One global pool of C slots holds records (layer, expert) of all 40 layers; it replaces every layer's SwitchGLU
weight/scales/biases (the same 9 arrays in every layer, indexed by slot). The rest is read from experts.bin (one
1,769,472 B record per (layer, expert), fastq4/offload_repack.py). Values are the stock ones byte for byte, so the
output must equal the engine's without offload. fastq4/offload.py (v1.2, per-layer pools) stays unchanged.

Decode (one-token passes through fastq4/moe.py's fused kernels): a gate kernel per layer maps the 8 routed ids to
slots through the global table tab[layer * 256 + expert]. With a non-resident id its thread 0 rings the doorbell and
spins until the coordinator (offload2_io.c) publishes a plan: pairs (staging slot, pool slot) that the gate copies,
then the gate outputs the slots. The coordinator owns tab during a run, a FIFO prefetch stage of B records, and 4
read workers (demand first, at most DPF prefetch reads in flight, promotion of queued prefetches the gate needs).
Oracle mode: a one-thread post kernel at each layer m's start writes the next layer's true routed ids (from the dev
trace: m + 1 of step t, or layer 0 of step t + 1 at m = 39) to a ring the coordinator drains before any doorbell.
lens8 mode (E1, FREEZE_F16 section 3): at each layer m < 39's start, the lens for target m + 1 (layer m + 1's
mlp_hyper_connection mixer and router on the streams entering layer m, a precise softmax, a stable argsort, as
ctltrace/widetrace's lens d1) gives the first 8 ids in descending probability order; a one-thread post kernel whose
input is those ids writes them to the ring as the oracle post does. Layer 0 has no prediction (nothing posted at m =
39). lens8s (shadow): the same lens and post kernel with n = 0, so the predictor runs and nothing is issued.

The semantics are the frozen sim's (bench/2026-12-12-q4-fpred/review/gsim.py gexport with B = 128 and LRU, and
bench/2026-12-12-q4-ssdcal/m3.py sim_sched with D 4, DPF 2, prio):
  - LRU clocks: last[slot] (GPU for hits: 64k + 32 + rank among hits; coordinator for non-hits: 64k + 40 + rank among
    non-hits, in s order) and pref[slot] (coordinator: 64k + c for a resident candidate c of the list posted at the
    start of the layer whose gate clock is k). Recency = max. So list j comes before access j, hits in s order, then
    non-hits in s order, as gexport touches them.
  - Victims: the least recent slots the call does not use (empty slots first), one per non-hit.
  - Decode start (the first one-token pass): the pool is set to exactly gexport's WARM state, an LRU of capacity C
    run from empty over the last 2,048 prompt positions (position-major, then layer); the ranks become last = 1..C and
    the first gate clock is K0 = C // 64 + 2, so every decode touch is more recent than every warm one.
Prefill (SwitchGLU calls of more than one token): as v1.2 (routed ids evaluated, missing records read into a full-layer
buffer F, residents copied there from the pool, the stock path run on F, next-layer prefetch into F), with a global
keep: after each layer call the pool holds the top C records by last use (key position * 320 + layer * 8 + s). A
record in the final top C was in the top C from its last use on (later keys only grow), so it was copied from F then
and is resident at decode start; the decode-start hook reads only the few records where the LRU's within-row order
(hits before non-hits) puts a different record at the boundary, and reports how many.

usage (stack.install(..., off2=dict(...)) does the install; plain gated decode, no MTP):
    o = offload2.install(model, expert_dir, C)       # after moe (max_t 1), before verify/mtp
    o.set_mode("none") or o.set_mode("oracle", trace)   # trace (ntok, 40, 8) routed ids of the item's decode
    ... stream_generate(...) ...                     # decode start is detected at the first one-token pass
    st = o.end_run()                                 # after the generation: counters, logs, warm-up record
"""
import atexit
import ctypes
import fcntl
import gc
import json
import os
import subprocess
import time

import mlx.core as mx
import numpy as np

from . import moe
from .offload import (HEADER, K8, NE, NL, NP, PART_BYTES, PART_OFF, PARTS, REC, F_NOCACHE, _PNAMES, _fcopy_src,
                      shared_view)

FB_WORDS = 1024
MAXIT = 4_000_000
WARM = 2048
NSTAGE = K8
PRW = 16
HERE = os.path.dirname(os.path.abspath(__file__))
SRC, LIB = os.path.join(HERE, "offload2_io.c"), os.path.join(HERE, "_offload2_io.dylib")
COUNTERS = ["pf", "issued_pf", "an_pf_busy", "issued_miss", "an_miss_qpf", "an_miss_busy", "promoted", "stage_hits",
            "requests", "nonhits", "used_pf", "wasted_drop", "wasted_zombie", "deferred", "posts", "reads", "read_ns",
            "read_max_ns", "stall_ns", "stall_max_ns", "dropped_end", "wasted_end", "hits", "evict", "empty_fill",
            "refresh", "waits", "qwait_ns", "zombies", "misses", "dem_blocked", "fly_max", "nfree_min", "scount_max",
            "late_posts", "undrained_end", "f16_ood"]
TAIL = ["nio", "nrq", "err", "alive", "nfree", "scount", "fly", "running"]


def _lib():
    if not os.path.exists(LIB) or os.path.getmtime(LIB) < os.path.getmtime(SRC):
        tmp = LIB + f".{os.getpid()}.tmp"
        subprocess.run(["clang", "-O2", "-Wall", "-Werror", "-shared", "-fPIC", "-o", tmp, SRC], check=True)
        os.replace(tmp, LIB)
    h = ctypes.CDLL(LIB)
    P, I, L = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    h.oio2_now.restype = ctypes.c_uint64
    h.oio2_now.argtypes = []
    h.oio2_start.restype = P
    h.oio2_start.argtypes = [P, P, P, P, I, I, I, I, P, I, L, I, I, I, I, I, I, I, P, L, P, L]
    h.oio2_begin_run.restype = I
    h.oio2_begin_run.argtypes = [P]
    h.oio2_end_run.restype = I
    h.oio2_end_run.argtypes = [P]
    h.oio2_stats.restype = None
    h.oio2_stats.argtypes = [P, P]
    h.oio2_ncounters.restype = I
    h.oio2_ncounters.argtypes = []
    h.oio2_stop.restype = L
    h.oio2_stop.argtypes = [P, ctypes.POINTER(ctypes.c_double)]
    h.oio2_lru_warm.restype = I
    h.oio2_lru_warm.argtypes = [P, L, I, I, P]
    h.oio2_read_start.restype = P
    h.oio2_read_start.argtypes = [I, L, I, I, P, I, P, P, I]
    h.oio2_read_wait.restype = I
    h.oio2_read_wait.argtypes = [P]
    h.oio2_read_slots.restype = I
    h.oio2_read_slots.argtypes = [I, L, P, P, I, P, P, I]
    h.oio2_read_batch.restype = I
    h.oio2_read_batch.argtypes = [I, L, I, I, P, I, P, P, I]
    h.oio2_test_post.restype = I
    h.oio2_test_post.argtypes = [P, I, I, I, I, P, P, I, P, P, I, P, P, P, P, P, P, P]
    if h.oio2_ncounters() != len(COUNTERS):
        raise RuntimeError(f"offload2_io.c has {h.oio2_ncounters()} counters, offload2.py names {len(COUNTERS)}")
    return h


def lru_warm(rows, C, lib=None):
    """gexport's warm pass: rows (n, 8) records in access order through an LRU of capacity C from empty. Returns the
    pool's records, least recent first (int32)."""
    lib = lib or _lib()
    rows = np.ascontiguousarray(rows, np.int32).reshape(-1, K8)
    out = np.empty(max(int(C), 1), np.int32)
    n = lib.oio2_lru_warm(rows.ctypes.data, len(rows), int(C), NL * NE, out.ctypes.data)
    if n < 0:
        raise RuntimeError("oio2_lru_warm failed")
    return out[:n].copy()


def warm_rows(ids, d0):
    """ids (npos, 40, 8) routed ids by position; the rows of positions max(0, d0 - WARM) .. d0 - 1 as records."""
    w0 = max(0, int(d0) - WARM)
    r = (np.arange(NL, dtype=np.int64)[None, :, None] * NE + np.asarray(ids[w0:d0], np.int64))
    return r.reshape(-1, K8).astype(np.int32)


def _gate_src():
    cp = []
    for name, off, nb in zip(_PNAMES, PART_OFF, PART_BYTES):
        n4 = nb // 16
        cp.append(f"                {{ device uint4* d = (device uint4*)({name}) + s * {n4}ul; ulong o = so + {off // 16}ul;\n"
                  f"                  for (uint j = tid; j < {n4}u; j += nt) d[j] = src[o + j]; }}")
    copy = "\n".join(cp)
    return r"""
    uint tid = thread_position_in_threadgroup.x;
    uint nt = threads_per_threadgroup.x;
    threadgroup uint miss_tg, ok_tg, k_tg, bad_tg;
    threadgroup uint hit_tg[NIDS];
    volatile coherent(system) device uint* fb = (volatile coherent(system) device uint*)(fbuf);
    volatile coherent(system) device int* tb = (volatile coherent(system) device int*)(tab) + LAYER * 256;
    volatile coherent(system) device uint* lu = (volatile coherent(system) device uint*)(last);
    volatile coherent(system) device uint* rl = (volatile coherent(system) device uint*)(rlog);
    if (tid == 0) { miss_tg = 0u; ok_tg = 1u; bad_tg = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    SYSFENCE;
    if (tid == 0) k_tg = fb[2] + 1u;
    if (tid < NIDS) {
        uint h = (tb[inds[tid] & 255u] >= 0) ? 1u : 0u;
        hit_tg[tid] = h;
        if (h == 0u) miss_tg = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint k = k_tg;
    if (miss_tg != 0u) {
        if (tid == 0) {
            uint w = fb[1] + 1u;
            fb[1] = w;
            fb[513] = LAYER;
            fb[514] = NIDS;
            fb[515] = k;
            for (uint i = 0; i < NIDS; i++) fb[516 + i] = inds[i] & 255u;
            SYSFENCE;
            fb[512] = w;
            SYSFENCE;
            uint it = 0u; uint got = 0u;
            while (it < MAXIT) {
                SYSFENCE;
                got = fb[0];
                if (got == w) break;
                it++;
            }
            ok_tg = (got == w) ? 1u : 0u;
            fb[3] = fb[3] + 1u;
            if (it > fb[5]) fb[5] = it;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        SYSFENCE;
        if (ok_tg != 0u) {
            uint n = fb[64];
            n = n > NSTAGE ? 0u : n;
            coherent(system) device uint4* src = (coherent(system) device uint4*)(staging);
            for (uint q = 0; q < n; q++) {
                ulong so = (ulong)fb[65 + 2 * q] * """ + str(REC // 16) + r"""ul;
                ulong s = (ulong)fb[66 + 2 * q];
""" + copy + r"""
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        SYSFENCE;
    }
    if (tid == 0) fb[2] = k;          // after the copy: the coordinator frees this plan's staging slots at fb[2] >= k
    threadgroup_barrier(mem_flags::mem_threadgroup);
    SYSFENCE;
    if (tid < NIDS) {
        int s = tb[inds[tid] & 255u];
        if (s < 0 || s >= CAP || ok_tg == 0u) { slots[tid] = 0u; bad_tg = 1u; }
        else {
            slots[tid] = (uint)s;
            if (hit_tg[tid] != 0u) {
                uint r = 0u;
                for (uint j = 0; j < tid; j++) r += hit_tg[j];
                lu[s] = 64u * k + 32u + r;
            }
            uint g = k - fb[6];
            if (g < fb[7]) rl[g * NIDS + tid] = inds[tid] & 255u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0 && bad_tg != 0u) fb[4] = fb[4] + 1u;
"""


_POST_SRC = r"""
    volatile coherent(system) device uint* fb = (volatile coherent(system) device uint*)(fbuf);
    volatile coherent(system) device uint* pr = (volatile coherent(system) device uint*)(pring);
    SYSFENCE;
    uint k = fb[2] + 1u;
    uint t = fb[9];
    uint ntok = fb[10];
    uint tl = 0u;
    uint n = 0u;
    ulong base = 0ul;
    if (M + 1 < NLY) {
        tl = M + 1;
        if (t < ntok) { n = 8u; base = ((ulong)t * (ulong)NLY + (ulong)(M + 1)) * 8ul; }
    } else {
        if (t + 1u < ntok) { n = 8u; base = (ulong)(t + 1u) * (ulong)NLY * 8ul; }
    }
    uint seq = fb[8];
    volatile coherent(system) device uint* e = pr + (ulong)(seq % NRING) * 16ul;
    e[1] = k;
    e[2] = tl;
    e[3] = n;
    for (uint c = 0; c < n; c++) e[4 + c] = trace[base + c];
    SYSFENCE;
    e[0] = seq + 1u;
    SYSFENCE;
    fb[8] = seq + 1u;
    if (M + 1 == NLY) fb[9] = t + 1u;
    SYSFENCE;
    done[0] = seq;
"""

# lens8 / lens8s (E1): the ids come from the GPU lens (an input, uint32 x 8, descending probability); NPOST = 8 or 0
_LPOST_SRC = r"""
    volatile coherent(system) device uint* fb = (volatile coherent(system) device uint*)(fbuf);
    volatile coherent(system) device uint* pr = (volatile coherent(system) device uint*)(pring);
    SYSFENCE;
    uint k = fb[2] + 1u;
    uint seq = fb[8];
    volatile coherent(system) device uint* e = pr + (ulong)(seq % NRING) * 16ul;
    e[1] = k;
    e[2] = M + 1;
    e[3] = NPOST;
    for (uint c = 0; c < NPOST; c++) e[4 + c] = ids[c];
    SYSFENCE;
    e[0] = seq + 1u;
    SYSFENCE;
    fb[8] = seq + 1u;
    SYSFENCE;
    done[0] = seq;
"""

# Fused lens finish (E1 decision, bench/2026-12-14-q4-f16eng/e1/FUSE.md): one simdgroup takes the lens gate's bf16 logits
# (fastq4/router.py's exact gemv), computes the precise softmax exactly as fastq4.moe's route kernel (stock's
# arithmetic: lane l holds 4l.. and 128 + 4l..), and picks the first 8 of argsort(-g) stable: descending bf16
# probability, ties to the lower index (key = bf16 bits << 16 | 256 - index, never 0, eight simd_max rounds). Lane 0 posts
# them as _LPOST_SRC does. lid returns the 8 ids (parity checks).
_LENSF_SRC = r"""
    uint lane = thread_index_in_simdgroup;
    float a[4], b[4];
    for (int i = 0; i < 4; i++) { a[i] = float(logits[lane * 4 + i]); b[i] = float(logits[128 + lane * 4 + i]); }
    float maxval = -FLT_MAX;
    for (int i = 0; i < 4; i++) { maxval = (maxval < a[i]) ? a[i] : maxval; }
    for (int i = 0; i < 4; i++) { maxval = (maxval < b[i]) ? b[i] : maxval; }
    maxval = simd_max(maxval);
    float na = 0, nb = 0;
    for (int i = 0; i < 4; i++) { float ex = metal::fast::exp(a[i] - maxval); a[i] = ex; na += ex; }
    for (int i = 0; i < 4; i++) { float ex = metal::fast::exp(b[i] - maxval); b[i] = ex; nb += ex; }
    na = simd_sum(na);
    nb = simd_sum(nb);
    float normalizer = simd_sum(lane == 0 ? na : (lane == 1 ? nb : 0.0f));
    normalizer = 1 / normalizer;
    uint key[8];
    for (int i = 0; i < 4; i++) {
        bfloat16_t ga = static_cast<bfloat16_t>(a[i] * normalizer);
        bfloat16_t gb = static_cast<bfloat16_t>(b[i] * normalizer);
        key[i] = (uint(as_type<ushort>(ga)) << 16) | (256u - (lane * 4u + uint(i)));
        key[4 + i] = (uint(as_type<ushort>(gb)) << 16) | (256u - (128u + lane * 4u + uint(i)));
    }
    uint top[8];
    for (int r = 0; r < 8; r++) {
        uint mk = 0;
        for (int i = 0; i < 8; i++) { mk = max(mk, key[i]); }
        mk = simd_max(mk);
        top[r] = 256u - (mk & 0xffffu);
        for (int i = 0; i < 8; i++) { key[i] = (key[i] == mk) ? 0u : key[i]; }
    }
    if (lane < 8) {
        uint tj = top[0];
        for (int j = 1; j < 8; j++) { if ((int)lane == j) { tj = top[j]; } }
        lid[lane] = tj;
    }
    if (lane == 0) {
        volatile coherent(system) device uint* fb = (volatile coherent(system) device uint*)(fbuf);
        volatile coherent(system) device uint* pr = (volatile coherent(system) device uint*)(pring);
        SYSFENCE;
        uint k = fb[2] + 1u;
        uint seq = fb[8];
        volatile coherent(system) device uint* e = pr + (ulong)(seq % NRING) * 16ul;
        e[1] = k;
        e[2] = M + 1;
        e[3] = NPOST;
        for (uint c = 0; c < NPOST; c++) e[4 + c] = top[c];
        SYSFENCE;
        e[0] = seq + 1u;
        SYSFENCE;
        fb[8] = seq + 1u;
        SYSFENCE;
        done[0] = seq;
    }
"""

# rt8_lmap / rt8_lmaps (E2): ridge_tab's token-table row for one decode pass (layers 1-8), from the previous and the
# current token. Every thread searches the sorted keys (so kind needs no barrier): the bigram prev << 32 | cur, then
# the unigram cur. Kind 2 = bigram found, 1 = else unigram found, 0 = neither (the stored zero row f0). Thread e fills
# entry e of each layer: the key's default, or its stored value when e is among that (key, layer)'s nonzero experts
# (ascending, found by binary search). Stored form and checks: bench/2026-12-14-q4-f16eng/e2/build_inputs.py.
_TAB_SRC = r"""
    uint e = thread_position_in_grid.x;
    long pv = (long)prev[0];
    long cv = (long)cur[0];
    long key = (pv << 32) + cv;
    int jb = -1;
    {
        int lo = 0, hi = NB;
        while (lo < hi) { int mid = (lo + hi) >> 1; if (kb[mid] < key) lo = mid + 1; else hi = mid; }
        if (lo < NB && kb[lo] == key) jb = lo;
    }
    int ju = -1;
    {
        int lo = 0, hi = NU;
        while (lo < hi) { int mid = (lo + hi) >> 1; if (ku[mid] < cv) lo = mid + 1; else hi = mid; }
        if (lo < NU && ku[lo] == cv) ju = lo;
    }
    int kind = jb >= 0 ? 2 : (ju >= 0 ? 1 : 0);
    if (e == 0) kd[0] = kind;
    for (uint li = 0; li < NLT; li++) {
        half v = f0[li * 256u + e];
        if (kind == 2) {
            uint k = (uint)jb * NLT + li;
            int o0 = boffs[k], o1 = boffs[k + 1];
            v = bdflt[k];
            int lo = o0, hi = o1;
            while (lo < hi) { int mid = (lo + hi) >> 1; if ((uint)bex[mid] < e) lo = mid + 1; else hi = mid; }
            if (lo < o1 && (uint)bex[lo] == e) v = bval[lo];
        } else if (kind == 1) {
            uint k = (uint)ju * NLT + li;
            int o0 = uoffs[k], o1 = uoffs[k + 1];
            v = udflt[k];
            int lo = o0, hi = o1;
            while (lo < hi) { int mid = (lo + hi) >> 1; if ((uint)uex[mid] < e) lo = mid + 1; else hi = mid; }
            if (lo < o1 && (uint)uex[lo] == e) v = uval[lo];
        }
        tf[li * 256u + e] = v;
    }
"""
RT_MODES = ("rt8_lmap", "rt8_lmaps")
RT_GS = 64          # ctltrace's GS (the 8-bit symmetric group)
RT_NT = 8           # ridge_tab targets 1-8; lmap 9-39
RT_D = 2 * 1024 + NE + 2        # ridge_tab's inputs: LI 2048, TF 256, kind == 2, kind == 1
RT_NBR = (RT_D + 63) // 64      # ridge partial blocks of 64 rows: 32 LI groups, 4 TF, 1 kind
RT_LB = 32                      # lmap partial rows per block
RT_NBL = NE // RT_LB

# Fused rt8_lmap (E2, bench/2026-12-14-q4-f16eng/e2/README.md section 2). Per target: a partial kernel over row blocks
# (one threadgroup of 256 per block: it builds its rows of the input vector, minus mx, and multiplies them by its rows of
# W or M; thread j sums column j over the block in row order), then one finish kernel (sums the partials in block order,
# adds my (and q for lmap), picks the first 8 of a stable argsort(-S), posts them as _LPOST_SRC does).
# The quantizers are ctltrace's ops, step for step, so their bytes are the capture's: q8sym's scale is
# max(max|g| / 127, f32(6.2e-5)) cast to fp16, q = clip(rint(g / scale), -127, 127); q8aff's min is cast to fp16,
# step = max((max - min16) / 255, f32(1e-4)) cast to fp16, q = clip(rint((x - min16) / step), 0, 255). Constants by bits.
# The floors are selected as fp16 bits (round-to-nearest of the f32 constant: 0x0410, 0x068e), not as half(max(s0, s1)):
# inside _RTL_SRC the compiler gave half(1e-4f) = 0x068d there (E2 R0 run 1, 2026-12-14), one ulp off stock's 0x068e.
_RTR_SRC = r"""
    uint j = thread_position_in_threadgroup.x;
    uint b = threadgroup_position_in_grid.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint ln = thread_index_in_simdgroup;
    threadgroup float xs[64];
    threadgroup float red[2];
    uint r0 = b * 64u;
    const device float* mxr = rmx + (ulong)TI * (ulong)RD;
    if (b < 32u) {
        float v = 0.0f;
        if (j < 64u) { v = float(m[r0 + j]); }
        float a = simd_max(metal::fabs(v));
        if (sg < 2u && ln == 0u) { red[sg] = a; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float am = (red[0] < red[1]) ? red[1] : red[0];
        float s0 = am / 127.0f;
        float s1 = as_type<float>(0x388205ffu);
        half sh = (s0 > s1) ? half(s0) : as_type<half>((ushort)0x0410u);
        float sf = float(sh);
        if (j < 64u) {
            float qv = v / sf;
            qv = metal::rint(qv);
            qv = metal::clamp(qv, -127.0f, 127.0f);
            liq[r0 + j] = (int8_t)(int)qv;
            float dq = qv * sf;
            xs[j] = dq - mxr[r0 + j];
        }
        if (j == 0u) { lis[b] = sh; }
    } else if (b < 36u) {
        if (j < 64u) { xs[j] = float(tf[TI * 256u + (r0 - 2048u) + j]) - mxr[r0 + j]; }
    } else {
        int k0 = kd[0];
        if (j < 2u) { xs[j] = ((k0 == ((j == 0u) ? 2 : 1)) ? 1.0f : 0.0f) - mxr[r0 + j]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nr = (RD - r0 < 64u) ? (RD - r0) : 64u;
    const device float* w = rW + ((ulong)TI * (ulong)RD + (ulong)r0) * 256ul + j;
    float acc = 0.0f;
    for (uint i = 0; i < nr; i++) { acc += xs[i] * w[(ulong)i * 256ul]; }
    part[b * 256u + j] = acc;
"""

_RTL_SRC = r"""
    uint j = thread_position_in_threadgroup.x;
    uint b = threadgroup_position_in_grid.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint ln = thread_index_in_simdgroup;
    threadgroup float rlo[8];
    threadgroup float rhi[8];
    threadgroup float rsm[8];
    threadgroup float ds[256];
    float x = float(lg[j]);
    float a = simd_min(x);
    float c = simd_max(x);
    if (ln == 0u) { rlo[sg] = a; rhi[sg] = c; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mn = rlo[0];
    float mxv = rhi[0];
    for (uint i = 1; i < 8u; i++) { mn = (rlo[i] < mn) ? rlo[i] : mn; mxv = (rhi[i] > mxv) ? rhi[i] : mxv; }
    half mnh = half(mn);
    float mnf = float(mnh);
    float s0 = mxv - mnf;
    s0 = s0 / 255.0f;
    float s1 = as_type<float>(0x38d1b717u);
    half sth = (s0 > s1) ? half(s0) : as_type<half>((ushort)0x068eu);
    float stf = float(sth);
    float qv = x - mnf;
    qv = qv / stf;
    qv = metal::rint(qv);
    qv = metal::clamp(qv, 0.0f, 255.0f);
    float dq = qv * stf;
    dq = dq + mnf;
    float sm = simd_sum(dq);
    if (ln == 0u) { rsm[sg] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = rsm[0];
    for (uint i = 1; i < 8u; i++) { tot += rsm[i]; }
    float cj = dq - tot / 256.0f;
    ds[j] = cj - lmx[j];
    if (b == 0u) {
        cv[j] = cj;
        lq[j] = (uint8_t)(uint)qv;
        if (j == 0u) { lp[0] = mnh; lp[1] = sth; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r0 = b * RB;
    const device float* w = Mt + (ulong)r0 * 256ul + j;
    float acc = 0.0f;
    for (uint i = 0; i < RB; i++) { acc += ds[r0 + i] * w[(ulong)i * 256ul]; }
    part[b * 256u + j] = acc;
"""

# Finish: S = sum of the partials in block order + my (ridge: (X - mx) @ W + my), and for lmap q + (that). The first 8 of
# the stable argsort(-S): key = order-preserving bits of S (-0 taken as +0, never 0 for a real value), descending, ties
# to the lower index (each lane holds 8 consecutive entries; the lane's best is its lowest index among its maxima).
_RTF_SRC = r"""
    uint j = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    threadgroup uint kk[256];
    float acc = part[j];
    for (uint b = 1; b < NB; b++) { acc += part[b * 256u + j]; }
    float s = acc + my[(ulong)TI * 256ul + j];
    if (RES) { s = cv[j] + s; }
    S[j] = s;
    float v = (s == 0.0f) ? 0.0f : s;
    uint u = as_type<uint>(v);
    kk[j] = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) { return; }
    uint key[8];
    for (uint i = 0; i < 8u; i++) { key[i] = kk[lane * 8u + i]; }
    uint top[8];
    for (int r = 0; r < 8; r++) {
        uint bk = 0u;
        uint bi = 0xffffffffu;
        for (uint i = 0; i < 8u; i++) { if (key[i] > bk) { bk = key[i]; bi = lane * 8u + i; } }
        uint mk = simd_max(bk);
        uint mi = simd_min((bk == mk) ? bi : 0xffffffffu);
        top[r] = mi;
        for (uint i = 0; i < 8u; i++) { if (lane * 8u + i == mi) { key[i] = 0u; } }
    }
    if (lane < 8u) {
        uint tj = top[0];
        for (int q = 1; q < 8; q++) { if ((int)lane == q) { tj = top[q]; } }
        lid[lane] = tj;
    }
    if (lane == 0u) {
        volatile coherent(system) device uint* fb = (volatile coherent(system) device uint*)(fbuf);
        volatile coherent(system) device uint* pr = (volatile coherent(system) device uint*)(pring);
        SYSFENCE;
        uint k = fb[2] + 1u;
        uint seq = fb[8];
        volatile coherent(system) device uint* e = pr + (ulong)(seq % NRING) * 16ul;
        e[1] = k;
        e[2] = M + 1;
        e[3] = NPOST;
        for (uint c = 0; c < NPOST; c++) e[4 + c] = top[c];
        SYSFENCE;
        e[0] = seq + 1u;
        SYSFENCE;
        fb[8] = seq + 1u;
        SYSFENCE;
        done[0] = seq;
    }
"""


def rt_kernels():
    """The fused rt8_lmap kernels (ridge partial, lmap partial, finish); shared by Offload2 and fastq4/check_rtf.py."""
    rk = mx.fast.metal_kernel(name="fq4_offload2_rtr", input_names=["m", "tf", "kd", "rmx", "rW"],
                              output_names=["part", "liq", "lis"], source=_RTR_SRC, atomic_outputs=False)
    lk = mx.fast.metal_kernel(name="fq4_offload2_rtl", input_names=["lg", "lmx", "Mt"],
                              output_names=["part", "cv", "lq", "lp"], source=_RTL_SRC, atomic_outputs=False)
    fk = mx.fast.metal_kernel(name="fq4_offload2_rtf", input_names=["part", "my", "cv", "fbuf", "pring"],
                              output_names=["done", "S", "lid"], source=_RTF_SRC, header=HEADER,
                              atomic_outputs=False)
    return rk, lk, fk


def rt_kw(t, l, n, nring):
    """Launch arguments of target t's partial and finish kernels (layer l = t - 1, n ids posted)."""
    if t <= RT_NT:
        p = dict(template=[("TI", t - 1), ("RD", RT_D)], grid=(RT_NBR * NE, 1, 1), threadgroup=(NE, 1, 1),
                 output_shapes=[(RT_NBR * NE,), (2 * 1024,), (2 * 1024 // RT_GS,)],
                 output_dtypes=[mx.float32, mx.int8, mx.float16])
        nb, ti, res = RT_NBR, t - 1, 0
    else:
        p = dict(template=[("RB", RT_LB)], grid=(RT_NBL * NE, 1, 1), threadgroup=(NE, 1, 1),
                 output_shapes=[(RT_NBL * NE,), (NE,), (NE,), (2,)],
                 output_dtypes=[mx.float32, mx.float32, mx.uint8, mx.float16])
        nb, ti, res = RT_NBL, 0, 1
    f = dict(template=[("NB", nb), ("TI", ti), ("RES", res), ("M", l), ("NRING", nring), ("NPOST", n)],
             grid=(NE, 1, 1), threadgroup=(NE, 1, 1), output_shapes=[(1,), (NE,), (K8,)],
             output_dtypes=[mx.uint32, mx.float32, mx.uint32])
    return p, f


# ---------------------------------------------------------------------------------------------------- f16 (E3)
# bench/2026-12-14-q4-f16eng/e3/README.md sections 1-2 (with Amendment 1). Targets 9-39: one finish kernel per target
# (one threadgroup of 256): the history update, lmap's S (as rtf) and its stable top-16, pr = softmax(S) at those ids
# (float32), the three lens rows' top-16 (E1's _LENSF_SRC arithmetic, 16 rounds), the 18 features, the frozen MLP, the
# pass test against thr32, the issue order, and the post (e[3] = 0x10000 | SH << 17 | np << 8 | 8; e[4..7] the 16 ids
# as bytes in rank order; e[8..11] the passing ids as bytes in issue order; e[12] the mask of candidates with any
# |Z| > 1000). History buffer per target (HW words at HB): [0] p, [1] fresh, [2..257] last (position + 1, 0 = never),
# [258..769] ring 64 x 8, [770..1025] c16, [1026..1281] c64.
F16_MODES = ("f16", "f16s")
F16_NT = NL - 1 - RT_NT         # 31 targets, 9-39
F16_HW = 1282
F16_NX = 18
F16_SHARES = {0.2: 0.16, 0.3: 0.13, 0.4: 0.10}           # share -> tau (FREEZE_F16 section 3)
F16_SHA = {0.2: "98c0369caee3fdba4cf072d2255814debffa8b0cba4f44a30070d27ab76627d4",
           0.3: "03de610371d843b6858b7125774953ccd421a827425ccfb0a10b4f0f2a225041",
           0.4: "45e01576cb2dd890b854d96b61d707e1299e14101eb64da4c4649895beec3fcb"}
F16_PRIOR_SHA = "227016df07d9862db3f42fae197cacb31c63ff36ddc5a1973384f8685ffe7c8b"   # the float32 array's bytes
F16_LOGEPS = int(np.array([np.log(1e-6)], np.float32).view(np.uint32)[0])

_F16_SRC = r"""
    uint j = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    threadgroup uint kk[256];
    threadgroup float Ss[256];
    threadgroup float redm[8];
    threadgroup float reds[8];
    threadgroup uint cid[16];
    threadgroup float cpr[16];
    threadgroup uint lid3[48];
    threadgroup float lp3[48];
    threadgroup float Zt[16 * 19];
    threadgroup float At[16 * 32];
    threadgroup float zt[16];
    threadgroup uint oodt[16];
    threadgroup uint pst[16];
    threadgroup uint iss[16];
    const float THR = as_type<float>((uint)THRB);
    // ---- history: from pass 1 on, add layer T's routed row of the previous pass (position P0)
    device uint* hs = (device uint*)(hist) + HB;
    uint P0 = hs[0];
    uint fr = hs[1];
    uint p = (fr != 0u) ? P0 : P0 + 1u;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (fr == 0u) {
        if (j < 8u) {
            if (P0 >= 16u) { uint o = hs[258u + ((P0 - 16u) & 63u) * 8u + j]; hs[770u + o] = hs[770u + o] - 1u; }
            if (P0 >= 64u) { uint o = hs[258u + (P0 & 63u) * 8u + j]; hs[1026u + o] = hs[1026u + o] - 1u; }
        }
        threadgroup_barrier(mem_flags::mem_device);
        if (j < 8u) {
            uint e = uint(prev[j]) & 255u;
            hs[258u + (P0 & 63u) * 8u + j] = e;
            hs[770u + e] = hs[770u + e] + 1u;
            hs[1026u + e] = hs[1026u + e] + 1u;
            hs[2u + e] = P0 + 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (j == 0u) { hs[0] = p; hs[1] = 0u; }
    // ---- lmap S (as rtf: partials in block order, + my, then cv + that), order keys, softmax pieces
    float acc = part[j];
    for (uint b = 1; b < NB; b++) { acc += part[b * 256u + j]; }
    float s = acc + lmy[j];
    s = cv[j] + s;
    Ss[j] = s;
    TAP_S
    float v0 = (s == 0.0f) ? 0.0f : s;
    uint u0 = as_type<uint>(v0);
    kk[j] = (u0 & 0x80000000u) ? ~u0 : (u0 | 0x80000000u);
    float sm = simd_max(s);
    if (lane == 0u) { redm[sg] = sm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm = redm[0];
    for (uint i = 1; i < 8u; i++) { gm = (redm[i] > gm) ? redm[i] : gm; }
    float dd = s - gm;                     // TwoSum: rr = the exact rounding error of s - gm (R0 (c) run 1)
    float bv = dd - s;
    float rr = (s - (dd - bv)) + ((-gm) - bv);
    float ex = metal::precise::exp(dd);
    ex = fma(ex, rr, ex);
    float se = simd_sum(ex);
    if (lane == 0u) { reds[sg] = se; }
    // ---- simdgroup 0: lmap's first 16 of the stable argsort(-S); simdgroups 1-3: lens d = 1-3 top-16
    if (sg == 0u) {
        uint key[8];
        for (uint i = 0; i < 8u; i++) { key[i] = kk[lane * 8u + i]; }
        for (int r = 0; r < 16; r++) {
            uint bk = 0u;
            uint bi = 0xffffffffu;
            for (uint i = 0; i < 8u; i++) { if (key[i] > bk) { bk = key[i]; bi = lane * 8u + i; } }
            uint mk = simd_max(bk);
            uint mi = simd_min((bk == mk) ? bi : 0xffffffffu);
            if (lane == 0u) { cid[r] = mi; }
            for (uint i = 0; i < 8u; i++) { if (lane * 8u + i == mi) { key[i] = 0u; } }
        }
    } else if (sg <= 3u) {
        uint d = sg - 1u;
        uint lo = d * 256u;
        float a[4], b[4];
        for (int i = 0; i < 4; i++) { a[i] = float(lg3[lo + lane * 4 + i]); b[i] = float(lg3[lo + 128 + lane * 4 + i]); }
        float maxval = -FLT_MAX;
        for (int i = 0; i < 4; i++) { maxval = (maxval < a[i]) ? a[i] : maxval; }
        for (int i = 0; i < 4; i++) { maxval = (maxval < b[i]) ? b[i] : maxval; }
        maxval = simd_max(maxval);
        float na = 0, nb = 0;
        for (int i = 0; i < 4; i++) { float e2 = metal::fast::exp(a[i] - maxval); a[i] = e2; na += e2; }
        for (int i = 0; i < 4; i++) { float e2 = metal::fast::exp(b[i] - maxval); b[i] = e2; nb += e2; }
        na = simd_sum(na);
        nb = simd_sum(nb);
        float normalizer = simd_sum(lane == 0 ? na : (lane == 1 ? nb : 0.0f));
        normalizer = 1 / normalizer;
        uint key[8];
        for (int i = 0; i < 4; i++) {
            bfloat16_t ga = static_cast<bfloat16_t>(a[i] * normalizer);
            bfloat16_t gb = static_cast<bfloat16_t>(b[i] * normalizer);
            key[i] = (uint(as_type<ushort>(ga)) << 16) | (256u - (lane * 4u + uint(i)));
            key[4 + i] = (uint(as_type<ushort>(gb)) << 16) | (256u - (128u + lane * 4u + uint(i)));
        }
        for (int r = 0; r < 16; r++) {
            uint mk = 0;
            for (int i = 0; i < 8; i++) { mk = max(mk, key[i]); }
            mk = simd_max(mk);
            if (lane == 0u) {
                lid3[d * 16u + r] = 256u - (mk & 0xffffu);
                bfloat16_t pb = as_type<bfloat16_t>((ushort)(mk >> 16));
                lp3[d * 16u + r] = float(half(float(pb)));
            }
            for (int i = 0; i < 8; i++) { key[i] = (key[i] == mk) ? 0u : key[i]; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = reds[0];
    for (uint i = 1; i < 8u; i++) { tot += reds[i]; }
    if (j < 16u) {
        float sa = Ss[cid[j]];
        float da = sa - gm;
        float ba = da - sa;
        float ra = (sa - (da - ba)) + ((-gm) - ba);
        float ea = metal::precise::exp(da);
        cpr[j] = fma(ea, ra, ea) / tot;
    }
    TAP_LENS
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // ---- features of candidate c = j (j < 16), standardized into Zt
    if (j < 16u) {
        uint c = j;
        uint e = cid[c];
        float X[19];
        float pc = cpr[c];
        X[0] = metal::precise::log(pc + 1e-6f);
        X[1] = float(c) / 16.0f;
        for (uint d = 0; d < 3u; d++) {
            int r = -1;
            for (int q = 15; q >= 0; q--) { if (lid3[d * 16u + q] == e) { r = q; } }
            if (r >= 0) {
                X[2 + 3 * d] = metal::precise::log(lp3[d * 16u + r] + 1e-6f);
                X[3 + 3 * d] = 1.0f;
                X[4 + 3 * d] = float(r) / 16.0f;
            } else {
                X[2 + 3 * d] = as_type<float>(LOGEPS);
                X[3 + 3 * d] = 0.0f;
                X[4 + 3 * d] = 1.0f;
            }
        }
        X[11] = pc - cpr[7];
        float sp = 0.0f;
        for (uint i = 0; i < 16u; i++) { sp += cpr[i]; }
        sp = (sp > 1e-12f) ? sp : 1e-12f;
        float ent = 0.0f;
        for (uint i = 0; i < 16u; i++) {
            float q = cpr[i] / sp;
            ent -= q * metal::precise::log((q > 1e-12f) ? q : 1e-12f);
        }
        X[12] = ent;
        uint lst = hs[2u + e];
        uint n16 = hs[770u + e];
        uint n64 = hs[1026u + e];
        X[13] = (lst == p) ? 1.0f : 0.0f;
        X[14] = float(n16) / 16.0f;
        X[15] = float(n64) / 64.0f;
        uint g = 4096u;
        if (lst != 0u) { uint gg = p - (lst - 1u); g = (gg < 4096u) ? gg : 4096u; }
        X[16] = lgap[g];
        X[17] = prior[T * 256u + e];
        X[18] = 0.0f;
        uint ood = 0u;
        for (uint i = 0; i < 19u; i++) {
            float zi = X[i] - mu[i];
            zi = zi / sd[i];
            Zt[c * 19u + i] = zi;
            if (metal::fabs(zi) > 1000.0f) { ood = 1u; }
        }
        oodt[c] = ood;
        TAP_X
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // ---- MLP: thread j -> candidate j >> 4, hidden units (j & 15) and (j & 15) + 16
    {
        uint c = j >> 4u;
        for (uint kh = 0; kh < 2u; kh++) {
            uint k = (j & 15u) + 16u * kh;
            float h = 0.0f;
            for (uint i = 0; i < 19u; i++) { h += Zt[c * 19u + i] * W1[i * 32u + k]; }
            h = h + E1[(uint)(T - 1) * 32u + k];
            h = h + b1[k];
            At[c * 32u + k] = (h > 0.0f) ? h : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j < 16u) {
        float z = 0.0f;
        for (uint k = 0; k < 32u; k++) { z += At[j * 32u + k] * w2[k]; }
        z = z + b2[0];
        z = metal::clamp(z, -29.0f, 29.0f);
        zt[j] = z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // ---- pass and issue order (stable descending z among the passing, ties to the lower rank)
    if (j < 16u) {
        float z = zt[j];
        uint ps = (z >= THR) ? 1u : 0u;
        pst[j] = ps;
        if (ps != 0u) {
            uint rk = 0u;
            for (uint c2 = 0; c2 < 16u; c2++) {
                float z2 = zt[c2];
                if (z2 >= THR && (z2 > z || (z2 == z && c2 < j))) { rk++; }
            }
            iss[rk] = cid[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TAP_Z
    if (j == 0u) {
        uint np = 0u;
        uint om = 0u;
        for (uint c = 0; c < 16u; c++) { np += pst[c]; om |= oodt[c] << c; }
        uint w[8];
        for (uint i = 0; i < 4u; i++) {
            w[i] = cid[4u * i] | (cid[4u * i + 1u] << 8) | (cid[4u * i + 2u] << 16) | (cid[4u * i + 3u] << 24);
            uint v = 0u;
            for (uint q = 0; q < 4u; q++) { uint c = 4u * i + q; if (c < np) { v |= iss[c] << (8u * q); } }
            w[4 + i] = v;
        }
        TAP_INFO
        volatile coherent(system) device uint* fb = (volatile coherent(system) device uint*)(fbuf);
        volatile coherent(system) device uint* pr = (volatile coherent(system) device uint*)(pring);
        SYSFENCE;
        uint k = fb[2] + 1u;
        uint seq = fb[8];
        volatile coherent(system) device uint* e = pr + (ulong)(seq % NRING) * 16ul;
        e[1] = k;
        e[2] = M + 1;
        e[3] = 0x10000u | ((uint)SH << 17) | (np << 8) | 8u;
        for (uint i = 0; i < 8u; i++) e[4 + i] = w[i];
        e[12] = om;
        SYSFENCE;
        e[0] = seq + 1u;
        SYSFENCE;
        fb[8] = seq + 1u;
        SYSFENCE;
        done[0] = seq;
    }
"""
_F16_TAP = dict(
    TAP_S="tS[j] = s;",
    TAP_LENS="if (j < 48u) { tlid[j] = lid3[j]; tlp[j] = lp3[j]; } if (j < 16u) { tcid[j] = cid[j]; tpr[j] = cpr[j]; }",
    TAP_X="for (uint i = 0; i < 18u; i++) { tX[c * 18u + i] = X[i]; } "
          "thist[c * 3u] = lst; thist[c * 3u + 1u] = n16; thist[c * 3u + 2u] = n64;",
    TAP_Z="if (j < 16u) { tz[j] = zt[j]; tiss[j] = (j < 16u && pst[j] != 0u) ? 1u : 0u; }",
    TAP_INFO="tinfo[0] = p; tinfo[1] = np; tinfo[2] = om; tinfo[3] = fr; tinfo[4] = P0; "
             "for (uint i = 5; i < 8u; i++) { tinfo[i] = 0u; } for (uint i = 0; i < 4u; i++) tinfo[8 + i] = w[4 + i];",
)
_F16_TAP_OUT = [("tS", (NE,), mx.float32), ("tcid", (16,), mx.uint32), ("tpr", (16,), mx.float32),
                ("tlid", (48,), mx.uint32), ("tlp", (48,), mx.float32), ("tX", (16 * F16_NX,), mx.float32),
                ("thist", (48,), mx.uint32), ("tz", (16,), mx.float32), ("tiss", (16,), mx.uint32),
                ("tinfo", (12,), mx.uint32)]


def f16_kernel(tap=False):
    """The f16 finish kernel (tap: also outputs S, the 16 ids, pr, the lens rows, X, the history reads, z, the pass
    mask and info [p, np, ood mask, fresh, P0, 0 x 3, the 4 issue words]); shared by Offload2 and check_f16.py."""
    src = _F16_SRC.replace("LOGEPS", f"0x{F16_LOGEPS:08x}u")
    for k, v in _F16_TAP.items():
        src = src.replace(k, v if tap else "")
    outs = ["done"] + ([n for n, _, _ in _F16_TAP_OUT] if tap else [])
    return mx.fast.metal_kernel(
        name="fq4_offload2_f16" + ("tap" if tap else ""),
        input_names=["part", "lmy", "cv", "lg3", "hist", "prev", "mu", "sd", "W1", "E1", "b1", "w2", "b2", "prior",
                     "lgap", "fbuf", "pring"],
        output_names=outs, source=src, header=HEADER, atomic_outputs=False)


def f16_kw(t, sh, nring, thrb, tap=False):
    """Launch arguments of target t's f16 finish (t = 9-39; sh = 1 for f16s; thrb = thr32's bits as int32)."""
    assert RT_NT < t < NL, t
    shapes, dtypes = [(1,)], [mx.uint32]
    if tap:
        shapes += [s for _, s, _ in _F16_TAP_OUT]
        dtypes += [d for _, _, d in _F16_TAP_OUT]
    return dict(template=[("NB", RT_NBL), ("T", t), ("M", t - 1), ("NRING", nring), ("SH", int(sh)),
                          ("HB", (t - RT_NT - 1) * F16_HW), ("THRB", int(thrb))],
                grid=(NE, 1, 1), threadgroup=(NE, 1, 1), output_shapes=shapes, output_dtypes=dtypes)


def f16_thr32(tau):
    """thr32: the smallest float32 >= logit_of(tau) (stagea/models.py logit_of: p clipped to [1e-6, 1 - 1e-6])."""
    p = np.clip(np.float64(tau), 1e-6, 1 - 1e-6)
    L = float(np.log(p / (1 - p)))
    t = np.float32(L)
    if float(t) < L:
        t = np.nextafter(t, np.float32(np.inf))
    assert float(t) >= L and float(np.nextafter(t, np.float32(-np.inf))) < L
    return t


def f16_lgap():
    """lgap[g] = float32(log(min(g, 4096)) / log(4096)) in float64 for g = 1..4096 (xfeat's X16); lgap[0] unused (0)."""
    g = np.arange(4097, dtype=np.int64)
    with np.errstate(divide="ignore"):
        v = np.log(np.minimum(g, 4096)) / np.log(4096)
    v[0] = 0.0
    return v.astype(np.float32)


def f16_hist_init(hv, d0, pkey, prows):
    """Fill the history buffer view hv (F16_NT, F16_HW) uint32 for a decode starting at position d0, from the
    prefill's last keys pkey (NL * NE, key = position * 320 + layer * 8 + s, -1 = never) and rows prows[t]
    (list of (n, 8) arrays per layer, the last n prefill positions in order). Returns the snapshot Ref A reads."""
    hv[:] = 0
    snap = dict(d0=int(d0), last={}, rows={})
    k = min(64, int(d0))
    for t in range(RT_NT + 1, NL):
        r = hv[t - RT_NT - 1]
        keys = pkey[t * NE:(t + 1) * NE]
        lastpos = np.where(keys >= 0, keys // (NL * K8), -1)
        if lastpos.max() >= d0:
            raise RuntimeError(f"offload2: f16 history init: layer {t} has a key at or after d0 = {d0}")
        r[2:2 + NE] = (lastpos + 1).astype(np.uint32)
        rows = np.concatenate(prows[t]) if len(prows[t]) else np.zeros((0, K8), np.uint8)
        n = len(rows)
        if not (n == d0 or (n >= 64 and n <= d0)):
            raise RuntimeError(f"offload2: f16 history init: layer {t} holds {n} prefill rows for d0 = {d0}")
        R = rows[n - k:].astype(np.int64) if k else np.zeros((0, K8), np.int64)
        if k and lastpos[np.unique(R[-1])].min() != d0 - 1:
            raise RuntimeError(f"offload2: f16 history init: layer {t}'s last row is not position d0 - 1")
        pos = d0 - k + np.arange(k)
        ring = r[258:258 + 64 * K8].reshape(64, K8)
        ring[pos % 64] = R
        c16 = np.zeros(NE, np.int64)
        c64 = np.zeros(NE, np.int64)
        np.add.at(c16, R[max(0, k - 16):].reshape(-1), 1)
        np.add.at(c64, R.reshape(-1), 1)
        r[770:770 + NE] = c16.astype(np.uint32)
        r[1026:1026 + NE] = c64.astype(np.uint32)
        r[0] = d0
        r[1] = 1
        snap["last"][t] = lastpos.copy()
        snap["rows"][t] = R.copy()
    return snap


def _rt_q8aff(x):
    """bench/2026-12-12-q4-fctl/capture/ctltrace.py _q8aff, copied op for op (the capture's bytes):
    x (n, d) float32 -> uint8 (n, d), fp16 (n, 2) [min, step]."""
    mn = mx.min(x, axis=-1, keepdims=True).astype(mx.float16)
    st = mx.maximum((mx.max(x, axis=-1, keepdims=True) - mn.astype(mx.float32)) / 255.0, 1e-4).astype(mx.float16)
    q = mx.clip(mx.round((x - mn.astype(mx.float32)) / st.astype(mx.float32)), 0, 255).astype(mx.uint8)
    return q, mx.concatenate([mn, st], axis=-1)


def _rt_q8sym(x):
    """ctltrace.py _q8sym, copied op for op: x (n, d) float32 -> int8 (n, d), fp16 (n, d / 64) scales."""
    n, d = x.shape
    g = x.reshape(n, d // RT_GS, RT_GS)
    s = mx.maximum(mx.max(mx.abs(g), axis=-1, keepdims=True) / 127.0, 6.2e-5).astype(mx.float16)
    q = mx.clip(mx.round(g / s.astype(mx.float32)), -127, 127).astype(mx.int8)
    return q.reshape(n, d), s.reshape(n, d // RT_GS)


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


class Offload2:
    def __init__(self, model, expert_dir, C, B=128, D=4, DPF=2, nphys=144, reserve=4, poll_us=0, idle_us=2000,
                 nring=4096, rlog_gates=65536, iocap=1 << 19, rqcap=1 << 16, pf_threads=8, prefetch=True, pf_min=256):
        C = int(C)
        assert K8 <= C <= NL * NE
        assert nphys >= B + 2 * K8, (nphys, B)     # staged <= B, zombies and the call's reads fit beside them
        lay = json.load(open(os.path.join(expert_dir, "layout.json")))
        assert lay["rec_bytes"] == REC and lay["part_offsets"] == PART_OFF and lay["n_experts"] == NE
        assert lay["parts"] == [f"{p}.{q}" for p, q in PARTS]
        self.lib = _lib()
        self.C, self.B, self.D, self.DPF, self.nphys, self.reserve = C, int(B), int(D), int(DPF), int(nphys), int(reserve)
        self.poll_us, self.idle_us, self.nring = int(poll_us), int(idle_us), int(nring)
        self.K0 = C // 64 + 2
        assert 64 * self.K0 > C
        self.prefetch, self.pf_min, self.pf_threads, self._pend = bool(prefetch), int(pf_min), int(pf_threads), None
        self.layers = model.language_model.model.layers
        assert len(self.layers) == NL

        # free the original expert arrays first (no 18 + 5.2 GB peak)
        mx.synchronize()
        moe._wcache.clear()
        mem0 = mx.get_active_memory()
        specs = None
        for l in range(NL):
            glu = self.layers[l].mlp.switch_mlp
            sp = []
            for i, (p, q) in enumerate(PARTS):
                proj = getattr(glu, p)
                a = proj[q]
                assert a.shape[0] == NE and a.nbytes == NE * PART_BYTES[i], (l, p, q, a.shape)
                sp.append((tuple(a.shape[1:]), a.dtype))
                proj[q] = mx.zeros((1,), a.dtype)
                del a
            if specs is None:
                specs = sp
            assert sp == specs, l
        gc.collect()
        mx.clear_cache()
        self.mem_freed = mem0 - mx.get_active_memory()
        if self.mem_freed < 0.95 * NL * NE * REC:
            raise RuntimeError(f"fastq4.offload2: only {self.mem_freed / 1e9:.2f} GB freed (another reference holds the "
                               f"expert arrays); not allocating the pool")
        self.pool = [mx.zeros((C,) + shp, dt) for shp, dt in specs]
        mx.eval(self.pool)
        self.glu_layer, self.blk_layer, self.lidx = {}, {}, {}
        for l in range(NL):
            blk = self.layers[l].mlp
            glu = blk.switch_mlp
            for (p, q), a in zip(PARTS, self.pool):
                getattr(glu, p)[q] = a
            self.glu_layer[id(glu)] = l
            self.blk_layer[id(blk)] = l
            self.lidx[id(self.layers[l])] = l
        moe._wcache.clear()
        self._pviews = [shared_view(a) for a in self.pool]
        self._pptrs = (ctypes.c_void_p * NP)(*[v[0].ctypes.data for v in self._pviews])

        self.fb = mx.zeros((FB_WORDS,), mx.uint32)
        self.tab = mx.full((NL * NE,), -1, mx.int32)
        self.last = mx.zeros((max(C, 1024),), mx.uint32)      # metal_kernel puts tiny inputs in constant space
        self.staging = mx.zeros((self.nphys * REC // 4,), mx.uint32)
        self.pring = mx.zeros((self.nring * PRW,), mx.uint32)
        self.rlog_gates = int(rlog_gates)
        self.rlog = mx.zeros((self.rlog_gates * K8,), mx.uint32)
        mx.eval(self.fb, self.tab, self.last, self.staging, self.pring, self.rlog)
        self.fb_np, _ = shared_view(self.fb)
        self.tab_np, _ = shared_view(self.tab)
        self.last_np, _ = shared_view(self.last)
        self.st_np, _ = shared_view(self.staging)
        self.pr_np, _ = shared_view(self.pring)
        self.rl_np, _ = shared_view(self.rlog)
        self.fb_np[:] = 0
        self.iolog = np.zeros(int(iocap) * 5, np.uint64)
        self.rqlog = np.zeros(int(rqcap) * 6, np.uint64)
        self.iocap, self.rqcap = int(iocap), int(rqcap)
        self.s2r = np.full(C, -1, np.int64)          # Python's slot map (prefill; rebuilt from tab after a run)
        self.mem_pool = sum(a.nbytes for a in self.pool) + self.staging.nbytes

        self.fd = os.open(os.path.join(expert_dir, "experts.bin"), os.O_RDONLY)
        fcntl.fcntl(self.fd, F_NOCACHE, 1)
        self.plen = np.array(PART_BYTES, np.int64)
        self.h = self.lib.oio2_start(self.fb_np.ctypes.data, self.tab_np.ctypes.data, self.last_np.ctypes.data,
                                     self.pr_np.ctypes.data, self.nring, NL, NE, C, self.st_np.ctypes.data,
                                     self.nphys, REC, self.fd, self.D, self.DPF, self.B, self.reserve, self.poll_us,
                                     self.idle_us, self.iolog.ctypes.data, self.iocap, self.rqlog.ctypes.data,
                                     self.rqcap)
        if not self.h:
            raise RuntimeError("offload2: coordinator did not start")
        atexit.register(self.stop)

        self.gate_k = mx.fast.metal_kernel(
            name="fq4_offload2_gate", input_names=["inds", "tab", "last", "fbuf", "staging", "rlog"] + _PNAMES + ["pdone"],
            output_names=["slots"], source=_gate_src(), header=HEADER, atomic_outputs=False)
        self.gin = [self.tab, self.last, self.fb, self.staging, self.rlog] + self.pool
        # FUSE.md section 6 (H1 fix): gate l takes layer l's post `done` as an input it never reads, so MLX orders the
        # post before the gate by a real buffer dependency (barrier or fence), also across command buffers. Layers
        # without a post this step get a constant evaluated once.
        self._pd0 = mx.zeros((1,), mx.uint32)
        mx.eval(self._pd0)
        self._po = [None] * NL
        self.gkw = {l: dict(template=[("LAYER", l), ("CAP", C), ("NIDS", K8), ("NSTAGE", NSTAGE), ("MAXIT", MAXIT)],
                            grid=(1024, 1, 1), threadgroup=(1024, 1, 1), output_shapes=[(1, K8)],
                            output_dtypes=[mx.uint32]) for l in range(NL)}
        self.post_k = mx.fast.metal_kernel(
            name="fq4_offload2_post", input_names=["hs", "trace", "fbuf", "pring"], output_names=["done"],
            source=_POST_SRC, header=HEADER, atomic_outputs=False)
        self.pkw = {l: dict(template=[("M", l), ("NLY", NL), ("NRING", self.nring)], grid=(1, 1, 1),
                            threadgroup=(1, 1, 1), output_shapes=[(1,)], output_dtypes=[mx.uint32])
                    for l in range(NL)}
        self.lpost_k = mx.fast.metal_kernel(
            name="fq4_offload2_lpost", input_names=["hs", "ids", "fbuf", "pring"], output_names=["done"],
            source=_LPOST_SRC, header=HEADER, atomic_outputs=False)
        self.lkw = {(l, n): dict(template=[("M", l), ("NRING", self.nring), ("NPOST", n)], grid=(1, 1, 1),
                                 threadgroup=(1, 1, 1), output_shapes=[(1,)], output_dtypes=[mx.uint32])
                    for l in range(NL - 1) for n in (0, K8)}
        self.lhc = [layer.mlp_hyper_connection for layer in self.layers]     # the lens (target t: lhc[t], lgate[t])
        self.lgate = [layer.mlp.gate for layer in self.layers]
        # fused lens (FUSE.md): the exact router gemv on the gate weight, then one finish + post kernel
        self.lgw = [moe._gate_w(layer.mlp) for layer in self.layers]
        # FUSE.md section 11: adopted after F3 (default True); False keeps the stock lens (softmax + argsort)
        self.lens_fused, self.lens_lid = True, None
        self.lensf_k = mx.fast.metal_kernel(
            name="fq4_offload2_lensf", input_names=["logits", "fbuf", "pring"], output_names=["done", "lid"],
            source=_LENSF_SRC, header=HEADER, atomic_outputs=False)
        self.lfkw = {(l, n): dict(template=[("M", l), ("NRING", self.nring), ("NPOST", n)], grid=(32, 1, 1),
                                  threadgroup=(32, 1, 1), output_shapes=[(1,), (K8,)],
                                  output_dtypes=[mx.uint32, mx.uint32])
                     for l in range(NL - 1) for n in (0, K8)}
        self.lens_tap = None    # optional callable (l, x, order, g) at each lens (parity tests; never in timed runs)
        self.rt, self.tab_k, self._ltok, self._tf, self._kind = None, None, None, None, None
        self.rt_tap = None      # optional callable (l, t, parts) at each rt8_lmap post (parity tests; never timed)
        self.rt_fused = True    # E2 section 2: the fused kernels; False = the stock-op reference (rt_post's else branch)
        self.rtr_k = self.rtl_k = self.rtf_k = None
        self.rtkw = {}
        # f16 / f16s (E3): load_f16 fills these; f16_tap is the parity tap (never in timed runs); f16_optA = the T = 3
        # lens rows (R0 (a) decides; False = Option B, three T = 1 calls)
        self.f16, self.f16_k, self.f16t_k, self.f16kw = None, None, None, {}
        self.f16_tap, self.f16_optA = None, True
        # f16k Stage 1b attempt S (bench/2026-12-15-q4-f16k RESULTS.md, adopted: exact, 7.84 us per target): the finish
        # with its small tables staged in threadgroup memory (fastq4/f16stage.py); False = the frozen kernel's source.
        # env Q4_F16_STAGED=0 restores the frozen kernel, as every run before this adoption used (timing3, timing0b,
        # timing1a, timing1b: their f16s arms are the frozen finish)
        self.f16_staged = os.environ.get("Q4_F16_STAGED", "1") != "0"
        self.f16_hist = self.f16_hv = None
        self._f16_h, self._f16_prev, self._f16_dummy = [None] * NL, [None] * NL, None
        self.f16_snap = None
        self.fcopy_k = mx.fast.metal_kernel(
            name="fq4_offload2_fcopy", input_names=["pairs"] + _PNAMES + ["f" + n for n in _PNAMES],
            output_names=["done"], source=_fcopy_src(), header=HEADER, atomic_outputs=False)
        self.pcopy_k = mx.fast.metal_kernel(
            name="fq4_offload2_pcopy", input_names=["pairs"] + _PNAMES + ["f" + n for n in _PNAMES],
            output_names=["done"], source=_fcopy_src(to_pool=True), header=HEADER, atomic_outputs=False)
        self.F = None
        self.mode, self.trace, self.trace_np = "none", None, None
        self.running = False
        self.run_info = None
        self.on_start = None    # optional callable, run at decode start after the fix reads, before begin_run;
        #                         its result goes in run_info["on_start"] (the E0 bench reads disk counters)
        self._reset_prefill()
        self.pf = None
        self.reset_prefill_stats()

    # ------------------------------------------------------------------------------------------------ run control
    def set_mode(self, mode, trace=None):
        """'none' (no lists), 'oracle' (trace: (ntok, 40, 8) routed ids of the decode, step-major), 'lens8' (the GPU
        lens d1's first 8 ids) or 'lens8s' (shadow: the lens and post kernel run, nothing is issued)."""
        if self.running:
            raise RuntimeError("offload2: set_mode during a run")
        if mode == "none":
            self.mode, self.trace, self.trace_np = "none", None, None
        elif mode == "oracle":
            t = np.ascontiguousarray(trace, np.uint32)
            assert t.ndim == 3 and t.shape[1:] == (NL, K8) and t.max() < NE, t.shape
            self.mode, self.trace_np = "oracle", t
            self.trace = mx.array(t.reshape(-1))
            mx.eval(self.trace)
        elif mode in ("lens8", "lens8s"):
            self.mode, self.trace, self.trace_np = mode, None, None
        elif mode in RT_MODES:
            if self.rt is None:
                raise RuntimeError("offload2: rt8_lmap needs load_rt first")
            self.mode, self.trace, self.trace_np = mode, None, None
            self._ltok = self._tf = self._kind = None
        elif mode in F16_MODES:
            if self.rt is None or self.f16 is None:
                raise RuntimeError("offload2: f16 needs load_rt and load_f16 first")
            self.mode, self.trace, self.trace_np = mode, None, None
            self._ltok = self._tf = self._kind = None
        else:
            raise ValueError(mode)

    def load_rt(self, ridge, lmap, tables, sha, alpha=None):
        """rt8_lmap's inputs (E2; FREEZE_F16 section 3 with Amendment A1): ridge_tab ALL for targets 1-8
        (pf_ridge_tab_all.npz: mx (8, 2306), W (8, 2306, 256), my (8, 256)), lmap ALL for targets 9-39 at its frozen
        alphas (pf_lmap_all.npz: per t mx, Q, e, QtY, my, scale, pick), the token tables of layers 1-8
        (e2 build_inputs.py). sha: {path: sha256}; every file must be listed and match. alpha: optional {t: alpha}
        that must equal the stored picks. lmap's M_t = Q_t @ (QtY_t / (e_t + pick_t scale_t)) is folded in float64
        and kept as float32."""
        for p in (ridge, lmap, tables):
            if sha.get(p) != _sha256(p):
                raise RuntimeError(f"offload2: sha256 of {p} differs from the frozen value")
        z = np.load(ridge)
        assert [int(v) for v in z["targets"]] == list(range(1, RT_NT + 1)), z["targets"]
        W = np.ascontiguousarray(z["W"], np.float32)
        assert W.shape == (RT_NT, 2 * 1024 + NE + 2, NE), W.shape
        R = dict(rmx=mx.array(np.ascontiguousarray(z["mx"], np.float32)), rW=mx.array(W),
                 rmy=mx.array(np.ascontiguousarray(z["my"], np.float32)), lm={})
        z = np.load(lmap)
        for t in range(RT_NT + 1, NL):
            pick = float(z[f"pick_{t}"])
            if alpha is not None:
                assert float(alpha[t]) == pick, (t, alpha[t], pick)
            d = z[f"e_{t}"].astype(np.float64) + pick * float(z[f"scale_{t}"])
            M = (z[f"Q_{t}"].astype(np.float64) @ (z[f"QtY_{t}"].astype(np.float64) / d[:, None])).astype(np.float32)
            R["lm"][t] = (mx.array(np.ascontiguousarray(z[f"mx_{t}"], np.float32)), mx.array(M),
                          mx.array(np.ascontiguousarray(z[f"my_{t}"], np.float32)))
        z = np.load(tables)
        T = {k: z[k] for k in ("ku", "kb", "f0", "u_dflt", "u_offs", "u_ex", "u_val", "b_dflt", "b_offs", "b_ex",
                               "b_val")}
        assert T["ku"].dtype == np.int64 and T["kb"].dtype == np.int64 and T["f0"].shape == (RT_NT, NE)
        assert (np.diff(T["ku"]) > 0).all() and (np.diff(T["kb"]) > 0).all()
        for s in "ub":
            n = len(T["k" + s])
            assert T[s + "_dflt"].shape == (n, RT_NT) and len(T[s + "_offs"]) == n * RT_NT + 1
            assert T[s + "_offs"][-1] == len(T[s + "_ex"]) == len(T[s + "_val"])
        R["tab_in"] = [mx.array(np.ascontiguousarray(T[k])) for k in
                       ("kb", "ku", "f0", "b_dflt", "b_offs", "b_ex", "b_val", "u_dflt", "u_offs", "u_ex", "u_val")]
        R["tab_kw"] = dict(template=[("NB", int(len(T["kb"]))), ("NU", int(len(T["ku"]))), ("NLT", RT_NT)],
                           grid=(NE, 1, 1), threadgroup=(NE, 1, 1), output_shapes=[(RT_NT * NE,), (1,)],
                           output_dtypes=[mx.float16, mx.int32])
        mx.eval(R["rmx"], R["rW"], R["rmy"], [v for tl in R["lm"].values() for v in tl], R["tab_in"])
        R["nbytes"] = int(sum(a.nbytes for a in [R["rmx"], R["rW"], R["rmy"]] + R["tab_in"]) +
                          sum(a.nbytes for tl in R["lm"].values() for a in tl))
        if self.tab_k is None:
            self.tab_k = mx.fast.metal_kernel(
                name="fq4_offload2_tab",
                input_names=["prev", "cur", "kb", "ku", "f0", "bdflt", "boffs", "bex", "bval", "udflt", "uoffs",
                             "uex", "uval"],
                output_names=["tf", "kd"], source=_TAB_SRC, atomic_outputs=False)
        if self.rtr_k is None:
            self.rtr_k, self.rtl_k, self.rtf_k = rt_kernels()
            self.rtkw = {(t, n): rt_kw(t, t - 1, n, self.nring) for t in range(1, NL) for n in (0, K8)}
        self.rt = R
        return R["nbytes"]

    def load_f16(self, share, model_path, prior_path, build_json):
        """f16's frozen inputs (E3 section 2): the MLP pf_f16_all_{share}.npz (sha256 = F16_SHA[share]), the prior
        e2/inputs/tables_prior.npz (file sha256 as e2/inputs/build.json lists it, array bytes = F16_PRIOR_SHA), tau and
        thr32. The pool's share must be the model's: C = round(share * 10240) - 128."""
        share = float(share)
        if share not in F16_SHARES:
            raise ValueError(f"offload2: f16 share {share} (0.2, 0.3 or 0.4)")
        if self.C != round(share * NL * NE) - 128:
            raise RuntimeError(f"offload2: f16 share {share} with a pool of C = {self.C}")
        if _sha256(model_path) != F16_SHA[share]:
            raise RuntimeError(f"offload2: sha256 of {model_path} differs from the frozen value")
        bj = json.load(open(build_json))
        if _sha256(prior_path) != bj["sha256"] or bj["arrays"]["prior"][2] != F16_PRIOR_SHA:
            raise RuntimeError(f"offload2: sha256 of {prior_path} differs from {build_json}")
        z = np.load(model_path)
        assert np.array_equal(z["cols"], np.arange(F16_NX)) and int(z["ns"]) == 1, (z["cols"], z["ns"])
        F = {k: np.ascontiguousarray(z[k], np.float32) for k in ("mu", "sd", "P_W1", "P_E1", "P_b1", "P_w2", "P_b2")}
        assert F["mu"].shape == F["sd"].shape == (F16_NX + 1,) and F["P_W1"].shape == (F16_NX + 1, 32)
        assert F["P_E1"].shape == (NL - 1, 32) and F["P_b1"].shape == F["P_w2"].shape == (32,)
        assert F["P_b2"].shape == (1,)
        pr = np.ascontiguousarray(np.load(prior_path)["prior"], np.float32)
        assert pr.shape == (NL * NE,), pr.shape
        import hashlib
        if hashlib.sha256(pr.tobytes()).hexdigest() != F16_PRIOR_SHA:
            raise RuntimeError("offload2: the prior array's bytes differ from the frozen value")
        tau = F16_SHARES[share]
        thr = f16_thr32(tau)
        thrb = int(np.array([thr], np.float32).view(np.int32)[0])
        R = dict(share=share, tau=tau, thr=float(thr), thrb=thrb, mu=mx.array(F["mu"]), sd=mx.array(F["sd"]),
                 W1=mx.array(F["P_W1"]), E1=mx.array(F["P_E1"]), b1=mx.array(F["P_b1"]), w2=mx.array(F["P_w2"]),
                 b2=mx.array(F["P_b2"]), prior=mx.array(pr), lgap=mx.array(f16_lgap()))
        mx.eval([v for v in R.values() if isinstance(v, mx.array)])
        if self.f16_k is None:
            if self.f16_staged:
                from fastq4 import f16stage
                self.f16_k, self.f16t_k = f16stage.f16s_kernel(False), f16stage.f16s_kernel(True)
            else:
                self.f16_k, self.f16t_k = f16_kernel(False), f16_kernel(True)
        self.f16kw = {(t, sh, tp): f16_kw(t, sh, self.nring, thrb, tp)
                      for t in range(RT_NT + 1, NL) for sh in (0, 1) for tp in (False, True)}
        if self.f16_hist is None:
            self.f16_hist = mx.zeros((F16_NT * F16_HW,), mx.uint32)
            mx.eval(self.f16_hist)
            self.f16_hv, _ = shared_view(self.f16_hist)
            self.f16_hv[:] = 0
            self._f16_dummy = mx.zeros((1, K8), mx.uint32)
            mx.eval(self._f16_dummy)
        self.f16 = R
        return dict(share=share, tau=tau, thr=float(thr), thrb=thrb, staged=bool(self.f16_staged),
                    finish_src_sha256=self._f16_src_sha())

    def _f16_src_sha(self):
        """sha256 of the finish kernel's source before tap and LOGEPS substitution (staged or frozen)."""
        import hashlib
        if self.f16_staged:
            from fastq4 import f16stage
            return hashlib.sha256(f16stage.staged_src().encode()).hexdigest()
        return hashlib.sha256(_F16_SRC.encode()).hexdigest()

    def rt_tokens(self, inputs):
        """At every language-model call in an rt8 mode: keep the call's last token; at a one-token call (a decode
        pass), look up the table row of (previous call's last token, this token). Pass 0 processes the last prompt
        token, and prefill processed the prompt without it, so its previous token is the prefill's last."""
        cur = inputs[0, -1:].astype(mx.int32)
        if inputs.shape[1] == 1:
            if self._ltok is None:
                raise RuntimeError("offload2: rt8 decode pass with no previous token")
            tf, kd = self.tab_k(inputs=[self._ltok, cur] + self.rt["tab_in"], **self.rt["tab_kw"])
            self._tf, self._kind = tf.reshape(RT_NT, NE), kd
        else:
            self._tf = self._kind = None
        self._ltok = cur

    def rt_post(self, l, x):
        """rt8_lmap's list for target t = l + 1 (l < 39) from the streams x entering layer l (FREEZE_F16 section 3,
        Amendment A1); returns x tied to the post. ridge_tab (t <= 8): S = (X - mx) @ W + my, X = [deq8(q8sym(m)),
        TF row, kind == 2, kind == 1]. lmap (t >= 9): q = centre(deqaff(q8aff(raw gate logits of m))),
        S = q + ((q - mx) @ M + my). The first 8 of a stable argsort(-S) are posted (n = 0 in rt8_lmaps)."""
        from . import fused
        t = l + 1
        R = self.rt
        r = self.lhc[t](x)
        m = r[0]
        if self.mode in F16_MODES and l >= RT_NT - 2:       # f16: h_6, h_7 are lens rows d3/d2 of targets 9, 10
            self._f16_h[l] = r[1].reshape(1, -1)
        f32 = mx.float32
        parts = {}
        if self.rt_fused:
            from . import router
            n = K8 if self.mode in ("rt8_lmap", "f16") else 0
            pkw, fkw = self.rtkw[(t, n)]
            if t <= RT_NT:
                part, liq, lis = self.rtr_k(inputs=[m.reshape(-1), self._tf, self._kind, R["rmx"], R["rW"]], **pkw)
                po, S, lid = self.rtf_k(inputs=[part, R["rmy"], R["rmy"], self.fb, self.pring], **fkw)
                if self.rt_tap is not None:
                    parts.update(li_q=liq.reshape(1, -1), li_s=lis.reshape(1, -1), tf=self._tf[t - 1], kind=self._kind)
            else:
                lmx, M, lmy = R["lm"][t]
                lg = router.gemv(m.reshape(1, -1), self.lgw[t], TM=1, NSG=4, PRE=True)
                part, cv, lq, lp = self.rtl_k(inputs=[lg.reshape(-1), lmx, M], **pkw)
                po, S, lid = self.rtf_k(inputs=[part, lmy, cv, self.fb, self.pring], **fkw)
                if self.rt_tap is not None:
                    parts.update(lq=lq.reshape(1, -1), lp=lp.reshape(1, -1))
            if self.rt_tap is not None:
                S = S.reshape(1, -1)
                parts.update(S=S, order=mx.argsort(-S, axis=-1), lid=lid)
                self.rt_tap(l, t, parts)
        elif t <= RT_NT:
            q, s = _rt_q8sym(m.reshape(1, -1).astype(f32))
            li = (q.astype(f32).reshape(1, -1, RT_GS) * s.astype(f32)[..., None]).reshape(1, -1)
            kd = self._kind
            X = mx.concatenate([li, self._tf[t - 1:t].astype(f32), (kd == 2).astype(f32).reshape(1, 1),
                                (kd == 1).astype(f32).reshape(1, 1)], axis=-1)
            S = (X - R["rmx"][t - 1]) @ R["rW"][t - 1] + R["rmy"][t - 1]
            if self.rt_tap is not None:
                parts.update(li_q=q, li_s=s, tf=self._tf[t - 1], kind=kd)
        else:
            lg = self.lgate[t](m)
            q8, pp = _rt_q8aff(lg.reshape(1, -1).astype(f32))
            pf = pp.astype(f32)
            q = q8.astype(f32) * pf[..., 1:2] + pf[..., 0:1]
            q = q - mx.mean(q, axis=-1, keepdims=True)
            lmx, M, lmy = R["lm"][t]
            S = q + ((q - lmx) @ M + lmy)
            if self.rt_tap is not None:
                parts.update(lq=q8, lp=pp)
        if not self.rt_fused:
            order = mx.argsort(-S, axis=-1)
            if self.rt_tap is not None:
                parts.update(S=S, order=order)
                self.rt_tap(l, t, parts)
            po = self.lpost_k(inputs=[x, order[..., :K8], self.fb, self.pring],
                              **self.lkw[(l, K8 if self.mode == "rt8_lmap" else 0)])[0]
        self._po[l] = po                         # FUSE section 6: gate l reads this post's done (H1)
        p = fused._pending[0]
        if p is not None and p[0] is x:          # fused HC handoff: tie the parts the next HC reads
            hs2, hy2 = mx.depends([x, p[1]], [po])
            fused._pending[0] = (hs2, hy2, p[2], p[3])
            return hs2
        return mx.depends([x], [po])[0]

    def f16_post(self, l, x):
        """f16's list for target t = l + 1 (t = 9-39; E3 section 2) from the streams entering layers l, l - 1, l - 2;
        returns x tied to the post. Option A: the three lens rows through target t's mixer and gate gemv at T = 3;
        Option B: row 0 as E2 (T = 1 on the hook's streams), rows 1-2 at T = 1 on the kept h."""
        from . import fused, hc, router
        t = l + 1
        gr = self.lhc[t]
        if self.f16_optA:
            p = fused._pending[0]
            if p is not None and p[0] is x:      # h_l is a pending fused injection: its T = 1 INJ norm only
                nw, eps = fused._w(gr)[:2]
                h = hc.norm(p[1], nw, eps, p[2], p[3])[0].reshape(1, -1)
            else:
                h = x.reshape(1, -1)
        else:
            r = gr(x)
            h = r[1].reshape(1, -1)
        self._f16_h[l] = h
        h1, h2 = self._f16_h[l - 1], self._f16_h[l - 2]
        if h1 is None or h2 is None:
            raise RuntimeError(f"offload2: f16 at hook {l} without the streams of hooks {l - 1} and {l - 2}")
        gw = self.lgw[t]
        if self.f16_optA:
            m3 = fused._gr(gr, mx.concatenate([h, h1, h2], 0))[0]
            lg3 = router.gemv(m3.reshape(3, -1), gw, TM=1, NSG=4, PRE=True)
        else:
            ms = [r[0].reshape(1, -1)] + [fused._gr(gr, hd)[0].reshape(1, -1) for hd in (h1, h2)]
            lg3 = mx.concatenate([router.gemv(m, gw, TM=1, NSG=4, PRE=True) for m in ms], 0)
        lmx, M, lmy = self.rt["lm"][t]
        pkw, _ = self.rtkw[(t, 0)]
        part, cv, lq, lp = self.rtl_k(inputs=[lg3[0], lmx, M], **pkw)
        F = self.f16
        tap = self.f16_tap is not None
        sh = 1 if self.mode == "f16s" else 0
        k = self.f16t_k if tap else self.f16_k
        outs = k(inputs=[part, lmy, cv, lg3.reshape(-1), self.f16_hist, self._f16_prev[t], F["mu"], F["sd"], F["W1"],
                         F["E1"], F["b1"], F["w2"], F["b2"], F["prior"], F["lgap"], self.fb, self.pring],
                 **self.f16kw[(t, sh, tap)])
        po = outs[0]
        if tap:
            parts = {n: a for (n, _, _), a in zip(_F16_TAP_OUT, outs[1:])}
            parts.update(lq=lq.reshape(1, -1), lp=lp.reshape(1, -1), lg3=lg3)
            self.f16_tap(l, t, parts)
        self._po[l] = po                         # FUSE section 6: gate l reads this post's done (H1)
        p = fused._pending[0]
        if p is not None and p[0] is x:          # fused HC handoff: tie the parts the next HC reads
            hs2, hy2 = mx.depends([x, p[1]], [po])
            fused._pending[0] = (hs2, hy2, p[2], p[3])
            return hs2
        return mx.depends([x], [po])[0]

    def _reset_prefill(self):
        self._pkey = np.full(NL * NE, -1, np.int64)
        self._ppos = np.zeros(NL, np.int64)
        self._prows = [[] for _ in range(NL)]

    def _decode_start(self):
        """The first one-token pass of a decode, at layer 0 before anything of it is built: pool := gexport's WARM state
        over the last WARM prefill positions, LRU ranks, run counters, then the coordinator serves."""
        t0 = time.perf_counter()
        mx.synchronize()
        self._take_pending(-1)          # a prefill prefetch still in flight writes F only: wait for it, drop it
        if (self._ppos != self._ppos[0]).any():
            raise RuntimeError(f"offload2: prefill positions differ by layer: {self._ppos.tolist()}")
        d0 = int(self._ppos[0])
        nw = min(d0, WARM)
        if nw:
            ids = np.stack([np.concatenate(self._prows[l])[-nw:] for l in range(NL)], 1)      # (nw, 40, 8)
            assert ids.shape == (nw, NL, K8), ids.shape
        else:
            ids = np.zeros((0, NL, K8), np.int64)
        rows = warm_rows(ids, nw)
        S = lru_warm(rows, self.C, self.lib).astype(np.int64)
        C = self.C
        used = np.nonzero(self._pkey >= 0)[0]
        kept = used if len(used) <= C else used[np.argpartition(-self._pkey[used], C - 1)[:C]]
        inS = np.zeros(NL * NE, bool)
        inS[S] = True
        tab = self.tab_np
        res_before = int((tab >= 0).sum())
        need = S[tab[S] < 0]
        hold = self.s2r
        free = np.nonzero((hold < 0) | ~inS[np.maximum(hold, 0)])[0]
        if len(free) < len(need):
            raise AssertionError((len(free), len(need)))
        fix = free[:len(need)]
        t1 = time.perf_counter()
        if len(need):
            recs = np.ascontiguousarray(need, np.int32)
            sl = np.ascontiguousarray(fix, np.int32)
            err = self.lib.oio2_read_slots(self.fd, REC, recs.ctypes.data, sl.ctypes.data, len(recs),
                                           ctypes.cast(self._pptrs, ctypes.c_void_p), self.plen.ctypes.data,
                                           self.pf_threads)
            if err:
                raise OSError(err, "offload2: decode-start read")
        t2 = time.perf_counter()
        slot = np.where(tab[S] >= 0, tab[S], -1).astype(np.int64)
        slot[tab[S] < 0] = fix
        tab[:] = -1
        tab[S] = slot.astype(np.int32)
        self.s2r[:] = -1
        self.s2r[slot] = S
        self.last_np[:] = 0
        self.last_np[slot] = np.arange(1, len(S) + 1, dtype=np.uint32)
        fb = self.fb_np
        fb[2] = self.K0 - 1
        fb[3] = fb[4] = fb[5] = 0
        fb[6] = self.K0
        fb[7] = self.rlog_gates
        fb[9] = 0
        fb[10] = 0 if self.trace_np is None else len(self.trace_np)
        self.rl_np[:] = 0
        self._post0 = int(fb[8])
        if self.mode in F16_MODES:              # E3 section 2: the 31 history buffers from the prefill's routing
            self.f16_snap = f16_hist_init(self.f16_hv.reshape(F16_NT, F16_HW), d0, self._pkey, self._prows)
            self._f16_h = [None] * NL
            self._f16_prev = [self._f16_dummy] * NL
        pre = self.on_start() if self.on_start is not None else None
        r = self.lib.oio2_begin_run(self.h)
        if r:
            raise RuntimeError("offload2: begin_run found reads in flight, a pending plan or a non-empty stage")
        self.running = True
        self.run_info = dict(d0=d0, nw=nw, n_lru=len(S), resident_before=res_before, kept=len(kept),
                             kept_in_lru=int(inS[kept].sum()), fixed=len(need), t_fix_read=t2 - t1,
                             t_hook=time.perf_counter() - t0, mode=self.mode, ntok=int(fb[10]), on_start=pre)
        if self.mode in F16_MODES:
            self.run_info["f16"] = dict(share=self.f16["share"], thr=self.f16["thr"], optA=bool(self.f16_optA),
                                        staged=bool(self.f16_staged))
        self.warm_set = S.astype(np.int32)        # least recent first: the coordinator's starting LRU order
        self.warm_ids = ids.astype(np.uint8)
        self._reset_prefill()

    def end_run(self):
        """After a generation: wait for the GPU, stop serving, drop the stage; returns the run's record."""
        if not self.running:
            raise RuntimeError("offload2: end_run without a run")
        mx.synchronize()
        err = self.lib.oio2_end_run(self.h)
        self.running = False
        st = self.run_stats()
        st["end_err"] = int(err)
        tab = self.tab_np
        self.s2r[:] = -1
        r = np.nonzero(tab >= 0)[0]
        self.s2r[tab[r]] = r
        if len(np.unique(tab[r])) != len(r):
            raise RuntimeError("offload2: two records share a slot after the run")
        if err:
            raise RuntimeError(f"offload2: end_run error {err}: {st}")
        return st

    def run_stats(self):
        out = np.zeros(len(COUNTERS) + len(TAIL), np.int64)
        self.lib.oio2_stats(self.h, out.ctypes.data)
        c = {n: int(v) for n, v in zip(COUNTERS + TAIL, out)}
        fb = self.fb_np
        gates = int(fb[2]) - (self.K0 - 1)
        return dict(counters=c, gates=gates, rang=int(fb[3]), gate_fails=int(fb[4]), max_spin=int(fb[5]),
                    posts=int(fb[8]) - self._post0, steps_posted=int(fb[9]), info=dict(self.run_info or {}))

    def routing(self):
        """The run's routed ids, one row of 8 per gate in gate order (from the gates' log)."""
        n = int(self.fb_np[2]) - (self.K0 - 1)
        n = min(n, self.rlog_gates)
        return self.rl_np[:n * K8].reshape(n, K8).copy()

    def logs(self):
        """(iolog (nio, 5), rqlog (nrq, 6)) of the last run (ring order; complete when under capacity)."""
        out = np.zeros(len(COUNTERS) + len(TAIL), np.int64)
        self.lib.oio2_stats(self.h, out.ctypes.data)
        nio, nrq = int(out[len(COUNTERS)]), int(out[len(COUNTERS) + 1])
        io = self.iolog.reshape(-1, 5)[:min(nio, self.iocap)].copy()
        rq = self.rqlog.reshape(-1, 6)[:min(nrq, self.rqcap)].copy()
        return io, rq, nio > self.iocap or nrq > self.rqcap

    def check(self):
        out = np.zeros(len(COUNTERS) + len(TAIL), np.int64)
        self.lib.oio2_stats(self.h, out.ctypes.data)
        c = dict(zip(COUNTERS + TAIL, out.tolist()))
        if int(self.fb_np[4]) or c["err"] or not c["alive"]:
            raise RuntimeError(f"offload2: gate failures {int(self.fb_np[4])}, coordinator error {c['err']}, "
                               f"alive {c['alive']}")

    def verify_pool(self, n=None, seed=0):
        """Compare pool slots with their records in experts.bin (n random mapped slots, or all). Returns mismatches."""
        tab = self.tab_np
        r = np.nonzero(tab >= 0)[0]
        if n is not None and n < len(r):
            r = np.random.default_rng(seed).choice(r, n, replace=False)
        bad = 0
        buf = bytearray(REC)
        for rec in r.tolist():
            s = int(tab[rec])
            got = os.preadv(self.fd, [buf], rec * REC)
            assert got == REC
            b = np.frombuffer(buf, np.uint8)
            for i, (v, _) in enumerate(self._pviews):
                pv = v.reshape(self.C, -1).view(np.uint8)[s]
                if not np.array_equal(pv, b[PART_OFF[i]:PART_OFF[i] + PART_BYTES[i]]):
                    bad += 1
                    break
        return bad, len(r)

    # ------------------------------------------------------------------------------------------------ decode
    def remap(self, blk, inds):
        l = self.blk_layer.get(id(blk))
        if l is None:
            return inds
        if inds.shape != (1, K8):
            raise RuntimeError(f"fastq4.offload2: gate for {inds.shape} ids (one row of {K8} only)")
        if not self.running:
            raise RuntimeError("fastq4.offload2: a one-token MoE call outside a run (decode start not seen)")
        pd, self._po[l] = self._po[l], None
        if self.mode in F16_MODES:
            self._f16_prev[l] = inds             # E3: layer l's routed ids feed target l's history next pass
        return self.gate_k(inputs=[inds] + self.gin + [self._pd0 if pd is None else pd], **self.gkw[l])[0]

    def post(self, l, x):
        """Oracle list for layer l + 1 (or layer 0 of the next step) posted at layer l's start; returns x tied to it."""
        from . import fused
        po = self.post_k(inputs=[x, self.trace, self.fb, self.pring], **self.pkw[l])[0]
        self._po[l] = po                         # FUSE section 6: gate l reads this post's done (H1)
        p = fused._pending[0]
        if p is not None and p[0] is x:          # fused HC handoff: tie the parts the next HC reads
            hs2, hy2 = mx.depends([x, p[1]], [po])
            fused._pending[0] = (hs2, hy2, p[2], p[3])
            return hs2
        return mx.depends([x], [po])[0]

    def lens_post(self, l, x):
        """lens8 list for layer l + 1 (l < 39) from the streams x entering layer l; returns x tied to the post."""
        from . import fused
        t = l + 1
        n = K8 if self.mode == "lens8" else 0
        if self.lens_fused:
            from . import router
            m = self.lhc[t](x)[0]
            lg = router.gemv(m.reshape(1, -1), self.lgw[t], TM=1, NSG=4, PRE=True)
            po, lid = self.lensf_k(inputs=[lg, self.fb, self.pring], **self.lfkw[(l, n)])
            if self.lens_tap is not None:              # the stock lens on the same m, as the reference
                self.lens_lid = lid
                g = mx.softmax(self.lgate[t](m), axis=-1, precise=True)
                self.lens_tap(l, x, mx.argsort(-g, axis=-1), g)
        else:
            g = mx.softmax(self.lgate[t](self.lhc[t](x)[0]), axis=-1, precise=True)
            order = mx.argsort(-g, axis=-1)
            if self.lens_tap is not None:
                self.lens_tap(l, x, order, g)
            po = self.lpost_k(inputs=[x, order[..., :K8], self.fb, self.pring], **self.lkw[(l, n)])[0]
        self._po[l] = po                         # FUSE section 6: gate l reads this post's done (H1)
        p = fused._pending[0]
        if p is not None and p[0] is x:          # fused HC handoff: tie the parts the next HC reads
            hs2, hy2 = mx.depends([x, p[1]], [po])
            fused._pending[0] = (hs2, hy2, p[2], p[3])
            return hs2
        return mx.depends([x], [po])[0]

    # ------------------------------------------------------------------------------------------------ prefill
    def _ensure_F(self):
        if self.F is not None:
            return
        self.F = [mx.zeros((NE,) + tuple(a.shape[1:]), a.dtype) for a in self.pool]
        mx.eval(self.F)
        self._Fkeep = [shared_view(a) for a in self.F]
        self._Fptrs = (ctypes.c_void_p * NP)(*[v[0].ctypes.data for v in self._Fkeep])

    def reset_prefill_stats(self):
        self.pf = {"calls": 0, "tokens": 0, "read": 0, "resident": 0, "t_sync": 0.0, "t_read": 0.0, "t_copy": 0.0,
                   "t_run": 0.0, "kept_in": 0, "t_keep": 0.0, "pf_started": 0, "pf_used": 0, "pf_unused": 0,
                   "pf_late": 0, "pf_dropped": 0, "pf_wait": 0.0}

    def glu_call(self, prev, glu, x, indices, weights, shared, residual):
        l = self.glu_layer[id(glu)]
        from . import generate as fg
        c = fg._CTRL
        if self.running or (c is not None and c.active and c.decoding):
            raise RuntimeError("fastq4.offload2: a SwitchGLU call during a decode run (end_run() first)")
        t0 = time.perf_counter()
        pend = self._take_pending(l)
        mx.eval(indices)
        idx = np.array(indices.astype(mx.uint32)).reshape(-1, K8)
        ids = np.unique(idx).astype(np.uint32)
        sl = self.tab_np[l * NE + ids.astype(np.int64)]
        miss = np.ascontiguousarray(ids[sl < 0])
        res = sl >= 0
        self._ensure_F()
        t1 = time.perf_counter()
        s = self.pf
        if pend is not None:
            err = self.lib.oio2_read_wait(pend[2])
            if err:
                raise OSError(err, f"fastq4.offload2: prefill prefetch of layer {l}")
            s["pf_wait"] += time.perf_counter() - t1
            got = np.isin(miss, pend[1])
            s["pf_used"] += int(got.sum())
            s["pf_unused"] += len(pend[1]) - int(got.sum())
            miss = np.ascontiguousarray(miss[~got])
            s["pf_late"] += len(miss)
        if len(miss):
            err = self.lib.oio2_read_batch(self.fd, REC, l, NE, miss.ctypes.data, len(miss),
                                           ctypes.cast(self._Fptrs, ctypes.c_void_p), self.plen.ctypes.data,
                                           self.pf_threads)
            if err:
                raise OSError(err, f"fastq4.offload2: prefill read of layer {l}")
        t2 = time.perf_counter()
        if res.any():
            pairs = mx.array(np.stack([sl[res].astype(np.uint32), ids[res]], 1).reshape(-1))
            done = self.fcopy_k(inputs=[pairs] + self.pool + self.F, grid=(4096, int(res.sum()), 1),
                                threadgroup=(256, 1, 1), output_shapes=[(1,)], output_dtypes=[mx.uint32])[0]
            mx.eval(done)
        t3 = time.perf_counter()
        saved = []
        try:
            for (p, q), fa in zip(PARTS, self.F):
                proj = getattr(glu, p)
                saved.append((proj, q, proj[q]))
                proj[q] = fa
            out = prev(glu, x, indices, weights, shared, residual)
            mx.eval(out)    # F is reused by the next call: its reads here must be complete before any write
        finally:
            for proj, q, a in saved:
                proj[q] = a
        t4 = time.perf_counter()
        s["kept_in"] += self._keep(l, idx)
        T = int(x.shape[1]) if x.ndim == 3 else 0
        if self.prefetch and T >= self.pf_min and l + 1 < NL:
            nl = l + 1
            nonres = np.ascontiguousarray(np.nonzero(self.tab_np[nl * NE:(nl + 1) * NE] < 0)[0].astype(np.uint32))
            h = self.lib.oio2_read_start(self.fd, REC, nl, NE, nonres.ctypes.data, len(nonres),
                                         ctypes.cast(self._Fptrs, ctypes.c_void_p), self.plen.ctypes.data,
                                         self.pf_threads)
            if not h:
                raise MemoryError("fastq4.offload2: prefetch start")
            self._pend = (nl, nonres, h)
            s["pf_started"] += 1
        t5 = time.perf_counter()
        s["calls"] += 1
        s["tokens"] += T
        s["read"] += len(miss)
        s["resident"] += int(res.sum())
        s["t_sync"] += t1 - t0
        s["t_read"] += t2 - t1
        s["t_copy"] += t3 - t2
        s["t_run"] += t4 - t3
        s["t_keep"] += t5 - t4
        return out

    def _take_pending(self, l):
        p, self._pend = self._pend, None
        if p is None:
            return None
        if p[0] == l:
            return p
        self.lib.oio2_read_wait(p[2])
        if self.pf is not None:
            self.pf["pf_dropped"] += 1
        return None

    def _keep(self, l, idx):
        """Global keep after layer l's call over positions ppos[l] .. + len(idx) - 1: the pool holds the top C records
        by last use; kept records of layer l not yet resident come from F (they were routed in this call)."""
        T = len(idx)
        pos = self._ppos[l] + np.arange(T, dtype=np.int64)
        recs = (l * NE + idx.astype(np.int64)).reshape(-1)
        keys = (pos[:, None] * (NL * K8) + l * K8 + np.arange(K8)[None, :]).reshape(-1)
        np.maximum.at(self._pkey, recs, keys)
        self._ppos[l] += T
        rows = self._prows[l]
        rows.append(idx.astype(np.uint8))
        tot = sum(len(r) for r in rows)
        while rows and tot - len(rows[0]) >= WARM:
            tot -= len(rows[0])
            rows.pop(0)
        C = self.C
        used = np.nonzero(self._pkey >= 0)[0]
        kept = used if len(used) <= C else used[np.argpartition(-self._pkey[used], C - 1)[:C]]
        km = np.zeros(NL * NE, bool)
        km[kept] = True
        lr = np.arange(l * NE, (l + 1) * NE)
        tab = self.tab_np
        need = lr[km[lr] & (tab[lr] < 0)]
        if not len(need):
            return 0
        hold = self.s2r
        ok = (hold < 0) | ~km[np.maximum(hold, 0)]
        cand = np.nonzero(ok)[0]
        # empty slots first, then the records of the oldest last use (other prefills' leftovers have key -1)
        ck = np.where(hold[cand] < 0, -2, self._pkey[np.maximum(hold[cand], 0)])
        cand = cand[np.argsort(ck, kind="stable")]
        if len(cand) < len(need):
            raise AssertionError((len(cand), len(need)))
        vs = cand[:len(need)]
        old = hold[vs]
        tab[old[old >= 0]] = -1
        tab[need] = vs.astype(np.int32)
        hold[vs] = need
        pairs = mx.array(np.stack([vs.astype(np.uint32), (need - l * NE).astype(np.uint32)], 1).reshape(-1))
        done = self.pcopy_k(inputs=[pairs] + self.pool + self.F, grid=(4096, len(need), 1),
                            threadgroup=(256, 1, 1), output_shapes=[(1,)], output_dtypes=[mx.uint32])[0]
        mx.eval(done)
        return len(need)

    # ------------------------------------------------------------------------------------------------ resize
    def resize(self, C):
        """E3-final section 3: a new pool of C records in the same process. Refuses during a run. Stops the
        coordinator, unbinds the pool from the 40 layers and frees it, allocates C records and binds them, rebuilds
        the views, the slot map, `last`, the clocks (K0) and the gate kernels' CAP, clears the table, the feedback
        words, the ring and the gate log, and restarts the coordinator with the same settings. The table is left
        empty, so the next prefill fills the pool as after install. The mode becomes none and f16's per-share model
        is dropped (load_f16 again for the new share); rt8_lmap's inputs stay. __init__ is not changed by this
        method; R1 (e3f README section 3) checks that a resized pool behaves like a fresh one."""
        C = int(C)
        assert K8 <= C <= NL * NE
        if self.running:
            raise RuntimeError("offload2: resize during a run")
        if not getattr(self, "h", None):
            raise RuntimeError("offload2: resize after stop")
        t0 = time.perf_counter()
        mx.synchronize()
        p, self._pend = self._pend, None
        if p is not None:
            self.lib.oio2_read_wait(p[2])
        cpu = ctypes.c_double(0)
        r = self.lib.oio2_stop(self.h, ctypes.byref(cpu))
        self.h = None
        self.coord_cpu_resized = getattr(self, "coord_cpu_resized", []) + [cpu.value]    # stop() records the last one
        self.coord_nrq_resized = getattr(self, "coord_nrq_resized", []) + [int(r)]   # oio2_stop: requests, or -err
        if r < 0:
            raise RuntimeError(f"offload2: coordinator stop returned error {-r} before resize")
        specs = [(tuple(a.shape[1:]), a.dtype) for a in self.pool]
        mem0 = mx.get_active_memory()
        for l in range(NL):
            glu = self.layers[l].mlp.switch_mlp
            for (pp, q), (shp, dt) in zip(PARTS, specs):
                getattr(glu, pp)[q] = mx.zeros((1,), dt)
        self.gin = self._pviews = self._pptrs = self.pool = None
        self.last_np = None
        self.last = None
        moe._wcache.clear()
        gc.collect()
        mx.clear_cache()
        freed = mem0 - mx.get_active_memory()
        self.pool = [mx.zeros((C,) + shp, dt) for shp, dt in specs]
        mx.eval(self.pool)
        for l in range(NL):
            glu = self.layers[l].mlp.switch_mlp
            for (pp, q), a in zip(PARTS, self.pool):
                getattr(glu, pp)[q] = a
        moe._wcache.clear()
        self._pviews = [shared_view(a) for a in self.pool]
        self._pptrs = (ctypes.c_void_p * NP)(*[v[0].ctypes.data for v in self._pviews])
        self.last = mx.zeros((max(C, 1024),), mx.uint32)
        mx.eval(self.last)
        self.last_np, _ = shared_view(self.last)
        self.C, self.K0 = C, C // 64 + 2
        assert 64 * self.K0 > C
        self.tab_np[:] = -1
        self.last_np[:] = 0
        self.fb_np[:] = 0
        self.pr_np[:] = 0
        self.rl_np[:] = 0
        self.iolog[:] = 0
        self.rqlog[:] = 0
        self.s2r = np.full(C, -1, np.int64)
        self.mem_pool = sum(a.nbytes for a in self.pool) + self.staging.nbytes
        self.h = self.lib.oio2_start(self.fb_np.ctypes.data, self.tab_np.ctypes.data, self.last_np.ctypes.data,
                                     self.pr_np.ctypes.data, self.nring, NL, NE, C, self.st_np.ctypes.data,
                                     self.nphys, REC, self.fd, self.D, self.DPF, self.B, self.reserve, self.poll_us,
                                     self.idle_us, self.iolog.ctypes.data, self.iocap, self.rqlog.ctypes.data,
                                     self.rqcap)
        if not self.h:
            raise RuntimeError("offload2: coordinator did not restart after resize")
        self.gin = [self.tab, self.last, self.fb, self.staging, self.rlog] + self.pool
        self._po = [None] * NL
        self.gkw = {l: dict(template=[("LAYER", l), ("CAP", C), ("NIDS", K8), ("NSTAGE", NSTAGE), ("MAXIT", MAXIT)],
                            grid=(1024, 1, 1), threadgroup=(1024, 1, 1), output_shapes=[(1, K8)],
                            output_dtypes=[mx.uint32]) for l in range(NL)}
        self.f16, self.f16kw, self.f16_snap = None, {}, None
        self._f16_h, self._f16_prev = [None] * NL, [None] * NL
        self.mode, self.trace, self.trace_np = "none", None, None
        self._ltok = self._tf = self._kind = None
        self.run_info = None
        self._reset_prefill()
        self.reset_prefill_stats()
        return dict(C=C, K0=self.K0, freed=int(freed), pool=int(self.mem_pool), active=int(mx.get_active_memory()),
                    t_s=round(time.perf_counter() - t0, 3))

    # ------------------------------------------------------------------------------------------------ teardown
    def stop(self):
        p, self._pend = getattr(self, "_pend", None), None
        if p is not None:
            self.lib.oio2_read_wait(p[2])
        if getattr(self, "h", None):
            if self.running:
                try:
                    mx.synchronize()
                except Exception:
                    pass
                self.lib.oio2_end_run(self.h)
                self.running = False
            cpu = ctypes.c_double(0)
            r = self.lib.oio2_stop(self.h, ctypes.byref(cpu))
            self.h = None
            self.coord_cpu_s = cpu.value
            os.close(self.fd)
            return r
        return None


class RouteLog:
    """Routing of the one-token passes without offload (resident arm R): the 40 layers' ids of a pass are stacked into
    one (40, 8) array at layer 39 (one small kernel per pass, tied into layer 39's expert call)."""

    def __init__(self, model):
        self.blk_layer = {id(layer.mlp): l for l, layer in enumerate(model.language_model.model.layers)}
        self.steps, self._cur = [], [None] * NL
        if moe._state["remap"] is not None:
            raise RuntimeError("RouteLog: moe already has a remap (offload installed?)")
        moe._state["remap"] = self.remap

    def remap(self, blk, inds):
        l = self.blk_layer.get(id(blk))
        if l is None or inds.shape != (1, K8):
            return inds
        self._cur[l] = inds
        if l == NL - 1:
            if any(a is None for a in self._cur):
                raise RuntimeError("RouteLog: a layer's ids are missing in this pass")
            st = mx.concatenate(self._cur, 0)
            self.steps.append(st)
            self._cur = [None] * NL
            return mx.depends([inds], [st])[0]
        return inds

    def take(self):
        mx.synchronize()
        out = np.stack([np.array(a) for a in self.steps]) if self.steps else np.zeros((0, NL, K8), np.uint32)
        self.steps, self._cur = [], [None] * NL
        return out

    def uninstall(self):
        if moe._state["remap"] == self.remap:
            moe._state["remap"] = None


_OFF2 = None
_prev_glu = None
_prev_layer = None
_prev_lm = None


def _glu_call(self, x, indices, weights=None, shared=None, residual=None):
    o = _OFF2
    if o is None or id(self) not in o.glu_layer:
        return _prev_glu(self, x, indices, weights, shared, residual)
    return o.glu_call(_prev_glu, self, x, indices, weights, shared, residual)


def _layer_call(self, *a, **k):
    o = _OFF2
    x = a[0] if a else k.get("hidden_states")
    if o is None or not isinstance(x, mx.array) or x.ndim != 3 or x.shape[1] != 1:
        return _prev_layer(self, *a, **k)
    l = o.lidx.get(id(self))
    if l is None:
        return _prev_layer(self, *a, **k)
    if l == 0 and not o.running:
        o._decode_start()
    if o.running and o.mode == "oracle":
        x2 = o.post(l, x)
        if a:
            a = (x2,) + tuple(a[1:])
        else:
            k = dict(k, hidden_states=x2)
    elif o.running and o.mode in ("lens8", "lens8s") and l < NL - 1:
        x2 = o.lens_post(l, x)
        if a:
            a = (x2,) + tuple(a[1:])
        else:
            k = dict(k, hidden_states=x2)
    elif o.running and o.mode in RT_MODES and l < NL - 1:
        x2 = o.rt_post(l, x)
        if a:
            a = (x2,) + tuple(a[1:])
        else:
            k = dict(k, hidden_states=x2)
    elif o.running and o.mode in F16_MODES and l < NL - 1:
        x2 = o.rt_post(l, x) if l < RT_NT else o.f16_post(l, x)
        if a:
            a = (x2,) + tuple(a[1:])
        else:
            k = dict(k, hidden_states=x2)
    return _prev_layer(self, *a, **k)


def _lm_call(self, *a, **k):
    """The language model's call: in an rt8 mode, rt_tokens sees every call's token ids first (E2 section 2)."""
    o = _OFF2
    if o is not None and (o.mode in RT_MODES or o.mode in F16_MODES):
        inputs = a[0] if a else k.get("inputs")
        if not isinstance(inputs, mx.array) or inputs.ndim != 2 or inputs.shape[0] != 1:
            raise RuntimeError("offload2: rt8 needs the token ids of one sequence at every language-model call")
        o.rt_tokens(inputs)
    return _prev_lm(self, *a, **k)


def install(model, expert_dir, C, **kw):
    """The E0 device (after moe.install with max_t=1 and pfsched; before verify/mtp). Returns Offload2."""
    global _OFF2, _prev_glu, _prev_layer, _prev_lm
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpDecoderLayer
    from mlx_vlm.models.switch_layers import SwitchGLU
    from . import offload
    if _OFF2 is not None or offload._OFF is not None:
        raise RuntimeError("an offload device is already installed")
    if moe._state["prev"] is None or not moe._state["on"] or moe._state["max_t"] != 1:
        raise RuntimeError("fastq4.offload2 needs fastq4.moe installed with max_t=1")
    if moe._state["remap"] is not None:
        raise RuntimeError("fastq4.offload2: moe already has a remap")
    o = Offload2(model, expert_dir, C, **kw)
    _OFF2 = o
    _prev_glu = SwitchGLU.__call__
    SwitchGLU.__call__ = _glu_call
    _prev_layer = Qwen4ExpDecoderLayer.__call__
    Qwen4ExpDecoderLayer.__call__ = _layer_call
    lm_cls = type(model.language_model)
    _prev_lm = lm_cls.__call__
    lm_cls.__call__ = _lm_call
    moe._state["remap"] = o.remap
    return o
