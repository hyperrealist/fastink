"""Exact expert offload for Qwen4 (Stage 1 v1, 2026-12-09): per-layer pools of resident experts, misses read from SSD.

Each offloaded layer l keeps caps[l] < 256 of its 256 routed experts in pool arrays (caps[l], ...) that replace the
layer's SwitchGLU weight/scales/biases; the original arrays are freed. The rest are read on demand from the repacked
file (fastq4/offload_repack.py: experts.bin, one contiguous 1,769,472 B record per (layer, expert)). Values are the
stock ones byte for byte, so the output must be identical to the engine without offload.

Decode (one-token passes through fastq4/moe.py's fused kernels): after routing, a miss-gate kernel per offloaded
layer maps the 8 expert ids to pool slots through a shared table (TAB). On a miss its thread 0 posts the call's ids
to a mailbox and spins until the IO thread (offload_io.c) answers: the IO thread picks LRU victims (never a slot this
call uses), reads the missing records into staging, updates TAB and publishes a plan; the gate then copies the
staging records into the pool (folded mode, default) and outputs the slot ids, which the expert kernels take in
place of the ids. In direct mode the IO thread reads straight into the pool and the gate only waits. No host sync
happens inside a step (the gated decode in fastq4/generate.py builds a step before its token is known; a sync there
would deadlock). Hazards: the expert kernels read the pool after the gate through the slot-id dependency; a slot is
overwritten only by a later step's gate, which runs after the step that last read it (token dependency).
T-row passes (2026-12-09, MTP verify: fastq4/verify.py's rows(T) raises moe's max_t to T): the gate takes the call's
8 T ids (repeats allowed; the IO thread loads each missing expert once and never evicts a slot any row uses) and
returns (T, 8) slots; staging holds 8 max_rows records (max_rows = 2 by default). The next round's verify or plain
step takes its input through an mtploop gate the host opens only after reading this round's tokens, so the token
dependency above holds for rounds too; a rolled-back row leaves its experts in the pool, which changes only speed.

Prefill (SwitchGLU calls on an offloaded layer, i.e. any pass of more than max_t tokens): the routed ids are evaluated
(a host sync is fine outside gated steps), the layer's missing experts are read in parallel into a persistent
full-layer buffer F (9 arrays of 256 experts, 453 MB), the resident ones are copied there from the pool on the GPU,
and the stock or moepf path runs on F with the original ids. Then (warm=True, v1.1) the pool is brought to the state
an LRU would have after this chunk's positions: the caps[l] most recently routed experts (positions in order; the
experts routed last are the most recent), filled up with the previous residents by their last use if the chunk
routed fewer. Newcomers are copied from F (they were read for this call), victims leave TAB, and the IO thread's slot
map is rebuilt; no extra reads. Decode then starts from the prompt's recent experts, as Stage 0's simulator assumed.
Prefill runs with no gated step in flight (the gated decode's end() waits for its last step), so the IO thread is idle.
With prefetch=True (v1.2), once a call of at least pf_min tokens is done with F, every expert of the next offloaded
layer that is not in its pool is read into F by worker threads while the GPU computes that layer's attention and
routing (a prompt chunk of 2,048 tokens routes nearly all 256 experts per layer); the next call waits for those reads
and reads only what they missed. Prefetched records come from the file, so they are right whatever the pool holds.
Defaults (Stage 1.1, bench/2026-12-09-q4-offload2 D1 and D2): warm=True and prefetch=True.

usage (after the engine's other installs, e.g. enginex.install, in the bench script):
    from fastq4 import offload
    off = offload.install(model, "models/qwen4-ext-il-experts", caps, hot_order)   # caps (40,), hot_order (40, 256)
    off.stats(); off.reset_stats(); off.check()      # check() raises if a gate failed or the IO thread stopped
"""
import atexit
import ctypes
import fcntl
import json
import os
import subprocess
import time

import mlx.core as mx
import numpy as np

from . import moe

NE, NL, NP, K8 = 256, 40, 9, 8
REC = 1769472
PARTS = [(p, q) for p in ("gate_proj", "up_proj", "down_proj") for q in ("weight", "scales", "biases")]
PART_BYTES = [524288, 32768, 32768] * 3
PART_OFF = [int(x) for x in np.cumsum([0] + PART_BYTES[:-1])]
assert sum(PART_BYTES) == REC
FB_WORDS = 1024
NSTAGE = 8
MAXIDS = 32
MAXIT = 4_000_000          # as fastq4/gate.py and the miss-gate toys (no timeouts there at ms waits)
CLOCK0 = 256
F_NOCACHE = 48
HERE = os.path.dirname(os.path.abspath(__file__))
SRC, LIB = os.path.join(HERE, "offload_io.c"), os.path.join(HERE, "_offload_io.dylib")

HEADER = r"""
#pragma METAL internals : enable
#ifndef __METAL_MEMORY_SCOPE_SYSTEM__
#define __METAL_MEMORY_SCOPE_SYSTEM__ 3
namespace metal {
constexpr constant metal::thread_scope thread_scope_system = static_cast<thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__);
}
#endif
#define SYSFENCE metal::atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system)
"""

_PNAMES = ["gw", "gs", "gb", "uw", "us", "ub", "dw", "ds", "db"]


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
    threadgroup uint miss_tg, ok_tg, clk_tg, bad_tg;
    volatile coherent(system) device uint* fb = (volatile coherent(system) device uint*)(fbuf);
    volatile coherent(system) device int* tb = (volatile coherent(system) device int*)(tab) + LAYER * 256;
    volatile coherent(system) device uint* lu = (volatile coherent(system) device uint*)(last) + SBASE;
    if (tid == 0) { miss_tg = 0u; ok_tg = 1u; bad_tg = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    SYSFENCE;
    if (tid < NIDS) { if (tb[inds[tid] & 255u] < 0) miss_tg = 1u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (miss_tg != 0u) {
        if (tid == 0) {
            uint w = fb[1] + 1u;
            fb[1] = w;
            fb[513] = LAYER;
            fb[514] = NIDS;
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
        if (FOLD != 0 && ok_tg != 0u) {
            uint n = fb[64];
            n = n > NSTAGE ? 0u : n;
            coherent(system) device uint4* src = (coherent(system) device uint4*)(staging);
            for (uint k = 0; k < n; k++) {
                ulong s = (ulong)fb[65 + k];
                ulong so = (ulong)k * """ + str(REC // 16) + r"""ul;
""" + copy + r"""
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
    if (tid == 0) { clk_tg = fb[2] + 1u; fb[2] = clk_tg; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    SYSFENCE;
    if (tid < NIDS) {
        int s = tb[inds[tid] & 255u];
        if (s < 0 || s >= CAP || ok_tg == 0u) { slots[tid] = 0u; bad_tg = 1u; }
        else { slots[tid] = (uint)s; lu[s] = clk_tg; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0 && bad_tg != 0u) fb[4] = fb[4] + 1u;
"""


def _fcopy_src(to_pool=False):
    """pairs (slot, expert): pool slot -> F[expert], or with to_pool F[expert] -> pool slot."""
    cp = []
    for name, nb in zip(_PNAMES, PART_BYTES):
        n4 = nb // 16
        if to_pool:
            cp.append(f"    {{ const device uint4* a = (const device uint4*)(f{name}) + e * {n4}ul;\n"
                      f"      device uint4* b = (device uint4*)({name}) + s * {n4}ul;\n"
                      f"      for (uint j = gx; j < {n4}u; j += GX) b[j] = a[j]; }}")
        else:
            cp.append(f"    {{ const device uint4* a = (const device uint4*)({name}) + s * {n4}ul;\n"
                      f"      device uint4* b = (device uint4*)(f{name}) + e * {n4}ul;\n"
                      f"      for (uint j = gx; j < {n4}u; j += GX) b[j] = a[j]; }}")
    return r"""
    uint gx = thread_position_in_grid.x;
    uint GX = threads_per_grid.x;
    uint k = thread_position_in_grid.y;
    ulong s = (ulong)pairs[2 * k];
    ulong e = (ulong)pairs[2 * k + 1];
""" + "\n".join(cp) + r"""
    if (gx == 0 && k == 0) done[0] = 1u;
"""


def _lib():
    if not os.path.exists(LIB) or os.path.getmtime(LIB) < os.path.getmtime(SRC):
        tmp = LIB + f".{os.getpid()}.tmp"
        subprocess.run(["clang", "-O2", "-Wall", "-Werror", "-shared", "-fPIC", "-o", tmp, SRC], check=True)
        os.replace(tmp, LIB)
    h = ctypes.CDLL(LIB)
    P, I, L = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    h.oio_start.restype = P
    h.oio_start.argtypes = [P, P, P, I, I, P, P, P, I, L, I, P, P, P, I, I, I, P, L]
    h.oio_stats.restype = None
    h.oio_stats.argtypes = [P, P]
    h.oio_reset_stats.restype = None
    h.oio_reset_stats.argtypes = [P]
    h.oio_stop.restype = L
    h.oio_stop.argtypes = [P, ctypes.POINTER(ctypes.c_double)]
    h.oio_read_batch.restype = I
    h.oio_read_batch.argtypes = [I, L, I, I, P, I, P, P, I]
    h.oio_now.restype = ctypes.c_uint64
    h.oio_resync.restype = None
    h.oio_resync.argtypes = [P]
    h.oio_read_start.restype = P
    h.oio_read_start.argtypes = [I, L, I, I, P, I, P, P, I]
    h.oio_read_wait.restype = I
    h.oio_read_wait.argtypes = [P]
    return h


def shared_view(a):
    """A writable NumPy view of an evaluated, row-contiguous MLX array's buffer (bf16 as uint16), checked by a write
    through the view that MLX must see. Returns (view, keep): keep holds the array the view was taken from."""
    v = a.view(mx.uint16) if a.dtype == mx.bfloat16 else a
    mx.eval(v)
    n = np.array(v, copy=False)
    if not n.flags.writeable or not n.flags.c_contiguous:
        raise RuntimeError("no writable contiguous NumPy view of an MLX buffer")
    f = n.reshape(-1)
    old = f[0].copy()
    f[0] = old ^ 1
    seen = a.reshape(-1)[:1]      # read back through the original array: a copying .view() would fail here
    seen = int((seen.view(mx.uint16) if a.dtype == mx.bfloat16 else seen).item())
    f[0] = old
    if seen != int(old ^ 1):
        raise RuntimeError("the NumPy view does not share the MLX buffer")
    return n, v


class Offload:
    def __init__(self, model, expert_dir, caps, hot_order, mode="folded", sleep_us=100, idle_us=2000,
                 ring=1 << 16, pf_threads=8, warm=True, prefetch=True, pf_min=256, max_rows=2):
        caps = np.asarray(caps, np.int64)
        assert 1 <= max_rows <= MAXIDS // K8, max_rows
        self.max_rows = int(max_rows)              # gates take T <= max_rows rows (MTP verify: T = 2)
        self.nstage = NSTAGE * self.max_rows       # a T-row call can miss up to 8 T experts
        hot_order = np.asarray(hot_order, np.int64)
        assert caps.shape == (NL,) and hot_order.shape == (NL, NE)
        assert all(sorted(hot_order[l].tolist()) == list(range(NE)) for l in range(NL)), "hot_order rows: permutations"
        assert mode in ("folded", "direct")
        lay = json.load(open(os.path.join(expert_dir, "layout.json")))
        assert lay["rec_bytes"] == REC and lay["part_offsets"] == PART_OFF and lay["n_experts"] == NE
        assert lay["parts"] == [f"{p}.{q}" for p, q in PARTS]
        self.mode, self.fold = mode, int(mode == "folded")
        self.warm = bool(warm)
        self.prefetch, self.pf_min, self._pend = bool(prefetch), int(pf_min), None
        self.lib = _lib()
        self.layers = model.language_model.model.layers
        assert len(self.layers) == NL
        self.off = [l for l in range(NL) if caps[l] < NE]
        assert all(caps[l] >= 16 for l in self.off)
        self.caps = np.where(caps < NE, caps, 0).astype(np.int32)
        self.base = np.zeros(NL, np.int32)
        b = 0
        for l in self.off:
            self.base[l] = b
            b += int(caps[l])
        self.nslots = b
        mem0 = mx.get_active_memory()

        self.fb = mx.zeros((FB_WORDS,), mx.uint32)
        self.tab = mx.array(np.tile(np.arange(NE, dtype=np.int32), NL))
        self.last = mx.zeros((max(self.nslots, 1024),), mx.uint32)   # metal_kernel puts tiny inputs in constant space
        self.staging = mx.zeros((self.nstage * REC // 4 if self.fold else 1024,), mx.uint32)
        mx.eval(self.fb, self.tab, self.last, self.staging)
        self.fb_np, _ = shared_view(self.fb)
        self.tab_np, _ = shared_view(self.tab)
        self.last_np, _ = shared_view(self.last)
        self.st_np, _ = shared_view(self.staging)

        # pools: the hot_order[l][:caps[l]] experts, slot s = hot_order[l][s]; originals freed
        moe._wcache.clear()
        self.pools, self.glu_layer, self.blk_gate, self._keep = {}, {}, {}, []
        pool_ptrs = (ctypes.c_void_p * (NL * NP))()
        for l in self.off:
            c = int(caps[l])
            blk = self.layers[l].mlp
            glu = blk.switch_mlp
            ids = mx.array(hot_order[l][:c].astype(np.uint32))
            arrs = []
            for i, (p, q) in enumerate(PARTS):
                proj = getattr(glu, p)
                orig = proj[q]
                assert orig.shape[0] == NE and orig.nbytes == NE * PART_BYTES[i], (l, p, q, orig.shape)
                pa = mx.take(orig, ids, axis=0)
                mx.eval(pa)
                proj[q] = pa
                del orig
                arrs.append(pa)
            self.pools[l] = arrs
            for i, a in enumerate(arrs):
                n, keep = shared_view(a)
                self._keep.append((n, keep))
                pool_ptrs[l * NP + i] = n.ctypes.data
            t = self.tab_np[l * NE:(l + 1) * NE]
            t[:] = -1
            t[hot_order[l][:c]] = np.arange(c, dtype=np.int32)
            self.last_np[self.base[l]:self.base[l] + c] = np.arange(c, 0, -1, dtype=np.uint32)  # hottest last
            self.glu_layer[id(glu)] = l
            self.blk_gate[id(blk)] = l
            mx.clear_cache()
        self.mem_freed = mem0 - mx.get_active_memory()
        self.fb_np[:] = 0
        self.fb_np[2] = CLOCK0

        self.fd = os.open(os.path.join(expert_dir, "experts.bin"), os.O_RDONLY)
        fcntl.fcntl(self.fd, F_NOCACHE, 1)
        self.poff = np.array(PART_OFF, np.int64)
        self.plen = np.array(PART_BYTES, np.int64)
        self.ring = np.zeros((ring, 6), np.uint64)
        self._pool_ptrs = pool_ptrs
        self._caps32 = np.ascontiguousarray(self.caps, np.int32)
        self._base32 = np.ascontiguousarray(self.base, np.int32)
        self.h = self.lib.oio_start(self.fb_np.ctypes.data, self.tab_np.ctypes.data, self.last_np.ctypes.data, NL, NE,
                                    self._caps32.ctypes.data, self._base32.ctypes.data, self.st_np.ctypes.data, self.nstage,
                                    REC, self.fd, self.poff.ctypes.data, self.plen.ctypes.data,
                                    ctypes.cast(pool_ptrs, ctypes.c_void_p), 1 - self.fold, int(sleep_us),
                                    int(idle_us), self.ring.ctypes.data, ring)
        if not self.h:
            raise RuntimeError("offload IO thread did not start")
        atexit.register(self.stop)

        self.gate_k = mx.fast.metal_kernel(
            name="fq4_offload_gate", input_names=["inds", "tab", "last", "fbuf", "staging"] + _PNAMES,
            output_names=["slots"], source=_gate_src(), header=HEADER, atomic_outputs=False)
        self.nt = 1024 if self.fold else 32
        self.gin = {l: [self.tab, self.last, self.fb, self.staging] + self.pools[l] for l in self.off}
        self.gkw = {(l, T): dict(template=[("LAYER", l), ("SBASE", int(self.base[l])), ("CAP", int(caps[l])),
                                           ("NIDS", K8 * T), ("FOLD", self.fold), ("NSTAGE", self.nstage),
                                           ("MAXIT", MAXIT)],
                                 grid=(self.nt, 1, 1), threadgroup=(self.nt, 1, 1), output_shapes=[(T, K8)],
                                 output_dtypes=[mx.uint32])
                    for l in self.off for T in range(1, self.max_rows + 1)}
        self.fcopy_k = mx.fast.metal_kernel(
            name="fq4_offload_fcopy", input_names=["pairs"] + _PNAMES + ["f" + n for n in _PNAMES],
            output_names=["done"], source=_fcopy_src(), header=HEADER, atomic_outputs=False)
        self.pcopy_k = mx.fast.metal_kernel(
            name="fq4_offload_pcopy", input_names=["pairs"] + _PNAMES + ["f" + n for n in _PNAMES],
            output_names=["done"], source=_fcopy_src(to_pool=True), header=HEADER, atomic_outputs=False)
        self.F = None
        self.pf_threads = int(pf_threads)
        self._next_off = {l: self.off[i + 1] for i, l in enumerate(self.off[:-1])}
        self.reset_stats()

    # ------------------------------------------------------------------------------------------------ decode
    def remap(self, blk, inds):
        l = self.blk_gate.get(id(blk))
        if l is None:
            return inds
        T = int(inds.shape[0]) if inds.ndim == 2 else 0
        if inds.shape != (T, K8) or not 1 <= T <= self.max_rows:
            raise RuntimeError(f"fastq4.offload: gate for {inds.shape} ids (1..{self.max_rows} rows of {K8})")
        return self.gate_k(inputs=[inds] + self.gin[l], **self.gkw[(l, T)])[0]

    # ------------------------------------------------------------------------------------------------ prefill
    def _ensure_F(self):
        if self.F is not None:
            return
        g = self.pools[self.off[0]]
        self.F = [mx.zeros((NE,) + tuple(a.shape[1:]), a.dtype) for a in g]
        mx.eval(self.F)
        views = [shared_view(a) for a in self.F]
        self._Fkeep = views
        self._Fptrs = (ctypes.c_void_p * NP)(*[v[0].ctypes.data for v in views])

    def glu_call(self, prev, glu, x, indices, weights, shared, residual):
        l = self.glu_layer[id(glu)]
        from . import generate as fg
        c = fg._CTRL
        if c is not None and c.active and c.decoding:
            raise RuntimeError("fastq4.offload: a SwitchGLU call on an offloaded layer inside a gated decode step "
                               "(it would need a host sync there)")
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
            err = self.lib.oio_read_wait(pend[2])
            if err:
                raise OSError(err, f"fastq4.offload: prefill prefetch of layer {l}")
            s["pf_wait"] += time.perf_counter() - t1
            got = np.isin(miss, pend[1])
            s["pf_used"] += int(got.sum())
            s["pf_unused"] += len(pend[1]) - int(got.sum())
            miss = np.ascontiguousarray(miss[~got])
            s["pf_late"] += len(miss)
        if len(miss):
            err = self.lib.oio_read_batch(self.fd, REC, l, NE, miss.ctypes.data, len(miss),
                                          ctypes.cast(self._Fptrs, ctypes.c_void_p), self.plen.ctypes.data,
                                          self.pf_threads)
            if err:
                raise OSError(err, f"fastq4.offload: prefill read of layer {l}")
        t2 = time.perf_counter()
        if res.any():
            pairs = mx.array(np.stack([sl[res].astype(np.uint32), ids[res]], 1).reshape(-1))
            done = self.fcopy_k(inputs=[pairs] + self.pools[l] + self.F, grid=(4096, int(res.sum()), 1),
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
        moved = self._warm(l, idx) if self.warm else 0
        T = int(x.shape[1]) if x.ndim == 3 else 0
        if self.prefetch and T >= self.pf_min and l in self._next_off:
            nl = self._next_off[l]
            nonres = np.ascontiguousarray(np.nonzero(self.tab_np[nl * NE:(nl + 1) * NE] < 0)[0].astype(np.uint32))
            h = self.lib.oio_read_start(self.fd, REC, nl, NE, nonres.ctypes.data, len(nonres),
                                        ctypes.cast(self._Fptrs, ctypes.c_void_p), self.plen.ctypes.data,
                                        self.pf_threads)
            if not h:
                raise MemoryError("fastq4.offload: prefetch start")
            self._pend = (nl, nonres, h)
            s["pf_started"] += 1
        t5 = time.perf_counter()
        s["calls"] += 1
        s["tokens"] += int(x.shape[1]) if x.ndim == 3 else 0
        s["read"] += len(miss)
        s["resident"] += int(res.sum())
        s["t_sync"] += t1 - t0
        s["t_read"] += t2 - t1
        s["t_copy"] += t3 - t2
        s["t_run"] += t4 - t3
        s["warm_moved"] += moved
        s["t_warm"] += t5 - t4
        return out

    def _take_pending(self, l):
        """The prefetch started for layer l, if any (not yet waited for). A prefetch for another layer is waited for and
        dropped (F is about to be written)."""
        p, self._pend = self._pend, None
        if p is None:
            return None
        if p[0] == l:
            return p
        self.lib.oio_read_wait(p[2])
        self.pf["pf_dropped"] += 1
        return None

    def _warm(self, l, idx):
        """Pool of layer l := the LRU state after this call's positions (idx: (positions, 8) routed ids, in order);
        newcomers copied from F. Returns the number of experts moved in."""
        if int(self.fb_np[512]) != int(self.fb_np[0]):
            raise RuntimeError("fastq4.offload: a miss request is pending during prefill")
        c, b = int(self.caps[l]), int(self.base[l])
        tabl = self.tab_np[l * NE:(l + 1) * NE]
        lastpos = np.full(NE, -1, np.int64)
        np.maximum.at(lastpos, idx.reshape(-1).astype(np.int64), np.repeat(np.arange(len(idx)), K8))
        key = np.full(NE, -1, np.int64)
        res = np.nonzero(tabl >= 0)[0]
        key[res] = self.last_np[b + tabl[res]].astype(np.int64)        # previous residents: their last use
        used = lastpos >= 0
        key[used] = (1 << 40) + lastpos[used]                            # routed here: more recent than anything before
        order = np.argsort(-key, kind="stable")[:c]                      # ties: lower expert id first
        assert key[order[-1]] >= 0
        want = np.zeros(NE, bool)
        want[order] = True
        new = order[tabl[order] < 0]
        vict = res[~want[res]]
        assert len(new) == len(vict), (len(new), len(vict))
        if len(new):
            vs = tabl[vict].astype(np.int64)                             # victim slots (any pairing is fine)
            pairs = mx.array(np.stack([vs.astype(np.uint32), new.astype(np.uint32)], 1).reshape(-1))
            done = self.pcopy_k(inputs=[pairs] + self.pools[l] + self.F, grid=(4096, len(new), 1),
                                threadgroup=(256, 1, 1), output_shapes=[(1,)], output_dtypes=[mx.uint32])[0]
            mx.eval(done)
            tabl[vict] = -1
            tabl[new] = vs.astype(np.int32)
        clk = int(self.fb_np[2])
        rank = np.arange(c, dtype=np.int64)
        self.last_np[b + tabl[order].astype(np.int64)] = np.maximum(clk - 1 - rank, 0).astype(np.uint32)
        self.lib.oio_resync(self.h)
        return len(new)

    # ------------------------------------------------------------------------------------------------ fork / rewind
    def snapshot(self):
        """The pools' state (the expert in each slot, the LRU clocks) for restore(). For benches that decode several
        times from one prefill (mtpgen fork/rewind, bench/2026-12-09-q4-planner PL2): without it every decode after
        the first finds the experts its tokens route to already resident (same tokens, same experts), so it misses
        less than a real decode would. Only with no gated step in flight."""
        mx.synchronize()
        self._snap = (self.tab_np.copy(), self.last_np.copy(), int(self.fb_np[2]))
        return self._snap

    def restore(self, snap=None):
        """Pools := the snapshot's: every slot whose expert changed gets the snapshot's expert again, read from the
        file into F and copied to the slot on the GPU (as the prefill warm-up copies newcomers); TAB is set back and
        the LRU clocks too, shifted by the clock's advance since the snapshot (same order, all older than any later
        use). Speed only: a slot always holds the record of the expert TAB maps to it. Only with no gated step in
        flight. Returns the number of experts read."""
        tab0, last0, clk0 = self._snap if snap is None else snap
        mx.synchronize()
        if int(self.fb_np[512]) != int(self.fb_np[0]):
            raise RuntimeError("fastq4.offload: a miss request is pending at restore")
        p, self._pend = getattr(self, "_pend", None), None
        if p is not None:                       # a prefill prefetch into F: wait, drop
            self.lib.oio_read_wait(p[2])
            self.pf["pf_dropped"] += 1
        self._ensure_F()
        n = 0
        for l in self.off:
            c = int(self.caps[l])
            t0, t = tab0[l * NE:(l + 1) * NE], self.tab_np[l * NE:(l + 1) * NE]
            own0 = np.full(c, -1, np.int64)
            r0 = np.nonzero(t0 >= 0)[0]
            own0[t0[r0]] = r0
            own = np.full(c, -1, np.int64)
            r = np.nonzero(t >= 0)[0]
            own[t[r]] = r
            ch = np.nonzero(own != own0)[0]                              # slots to refill
            if len(ch):
                es = own0[ch]
                assert (es >= 0).all(), l
                ids = np.ascontiguousarray(es.astype(np.uint32))
                err = self.lib.oio_read_batch(self.fd, REC, l, NE, ids.ctypes.data, len(ids),
                                              ctypes.cast(self._Fptrs, ctypes.c_void_p), self.plen.ctypes.data,
                                              self.pf_threads)
                if err:
                    raise OSError(err, f"fastq4.offload: restore read of layer {l}")
                pairs = mx.array(np.stack([ch.astype(np.uint32), ids], 1).reshape(-1))
                done = self.pcopy_k(inputs=[pairs] + self.pools[l] + self.F, grid=(4096, len(ch), 1),
                                    threadgroup=(256, 1, 1), output_shapes=[(1,)], output_dtypes=[mx.uint32])[0]
                mx.eval(done)
                n += len(ch)
            t[:] = t0
        self.last_np[:] = last0 + np.uint32((int(self.fb_np[2]) - clk0) & 0xFFFFFFFF)
        self.lib.oio_resync(self.h)
        return n

    # ------------------------------------------------------------------------------------------------ stats
    def io_stats(self):
        out = np.zeros(16 + NL, np.int64)
        self.lib.oio_stats(self.h, out.ctypes.data)
        return out

    def reset_stats(self):
        self.lib.oio_reset_stats(self.h)
        self.fb_np[3] = self.fb_np[4] = self.fb_np[5] = 0
        self.clock0 = int(self.fb_np[2])
        self.pf = {"calls": 0, "tokens": 0, "read": 0, "resident": 0, "t_sync": 0.0, "t_read": 0.0, "t_copy": 0.0,
                   "t_run": 0.0, "warm_moved": 0, "t_warm": 0.0, "pf_started": 0, "pf_used": 0, "pf_unused": 0,
                   "pf_late": 0, "pf_dropped": 0, "pf_wait": 0.0}

    def stats(self):
        io = self.io_stats()
        fb = self.fb_np
        n = int(io[0])
        r = dict(gate_calls=int(fb[2]) - self.clock0, gate_miss_calls=int(fb[3]), gate_fails=int(fb[4]),
                 gate_max_spin=int(fb[5]), io_requests=n, io_loads=int(io[1]), io_read_ms=io[2] / 1e6,
                 io_read_max_ms=io[3] / 1e6, io_service_ms=io[4] / 1e6, io_service_max_ms=io[5] / 1e6,
                 io_err=int(io[6]), io_alive=int(io[7]), loads_per_layer=[int(v) for v in io[16:16 + NL]],
                 prefill=dict(self.pf))
        return r

    def check(self):
        io = self.io_stats()
        if int(self.fb_np[4]) or int(io[6]) or not int(io[7]):
            raise RuntimeError(f"fastq4.offload: gate failures {int(self.fb_np[4])}, IO thread error {int(io[6])}, "
                               f"alive {int(io[7])}")

    def requests(self):
        """Per-request records of the IO thread (oldest first, at most the ring size): ns timestamps seen, read start,
        read end, flag; layer; records loaded."""
        n = int(self.io_stats()[0])
        cap = len(self.ring)
        if n <= cap:
            return self.ring[:n].copy()
        i = n % cap
        return np.concatenate([self.ring[i:], self.ring[:i]])

    def stop(self):
        p, self._pend = getattr(self, "_pend", None), None
        if p is not None:
            self.lib.oio_read_wait(p[2])
        if getattr(self, "h", None):
            cpu = ctypes.c_double(0)
            r = self.lib.oio_stop(self.h, ctypes.byref(cpu))
            self.h = None
            self.io_cpu_s = cpu.value
            os.close(self.fd)
            return r
        return None


_OFF = None
_prev_glu = None


def _glu_call(self, x, indices, weights=None, shared=None, residual=None):
    o = _OFF
    if o is None or id(self) not in o.glu_layer:
        return _prev_glu(self, x, indices, weights, shared, residual)
    return o.glu_call(_prev_glu, self, x, indices, weights, shared, residual)


def install(model, expert_dir, caps, hot_order, **kw):
    """Offload the experts of every layer with caps[l] < 256 (after moe.install and moepf.install). Returns Offload."""
    global _OFF, _prev_glu
    from mlx_vlm.models.switch_layers import SwitchGLU
    if _OFF is not None:
        raise RuntimeError("already installed")
    if moe._state["prev"] is None or not moe._state["on"] or moe._state["max_t"] != 1:
        raise RuntimeError("fastq4.offload needs fastq4.moe installed with max_t=1 (decode passes through the gates)")
    o = Offload(model, expert_dir, caps, hot_order, **kw)
    _OFF = o
    _prev_glu = SwitchGLU.__call__
    SwitchGLU.__call__ = _glu_call
    moe._state["remap"] = o.remap
    return o
