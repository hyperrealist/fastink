"""GPU gate for one decode step's n-gram rows: the step is committed before its token is known, and a kernel at
the top of the PLE waits for the host to write the rows.

The host side (fastq4/generate.py) learns the token when the previous step finishes, works out the 16 row ids
(fastq4/ngram.py HostNGram), reads the rows from SSD into `rows` (slot seq % 2) through a NumPy view of the
MLX buffer, issues a memory barrier and then writes `seq` into `flag`. The kernel's thread 0 spins on the
flag through a volatile coherent(system) pointer with a system-scope fence each iteration (relaxed atomics
never saw the host's write in the Dec 6 toy: the GPU kept the cache line), up to MAXIT iterations; then all
threads copy the slot into the packed weights, scales and biases. status = spin iterations + 1, or 0 when
the cap was reached (the outputs are then wrong and the caller must fail the request).

`seq` is process-wide and only grows, so a flag left from an earlier step or request never matches.
mx.fast.metal_kernel passes small inputs in the constant address space, so `flag` and `rows` are kept large
(checked by the self-test, which prints the generated signature).

usage (self-test, GPU, no model): .venv-qwen4/bin/python -m fastq4.gate
"""
import ctypes
import time

import mlx.core as mx
import numpy as np

from .ngram import ROW_WORDS

ROWS = 16
SLOT_WORDS = ROWS * ROW_WORDS  # 320
FLAG_WORDS = 1024
ROW_BUF_WORDS = 2048           # two slots, padded
MAXIT = 4_000_000              # see the self-test for the time per iteration

_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_barrier = _libc.OSMemoryBarrier
_barrier.restype = None

HEADER = r"""
#pragma METAL internals : enable
#ifndef __METAL_MEMORY_SCOPE_SYSTEM__
#define __METAL_MEMORY_SCOPE_SYSTEM__ 3
namespace metal {
constexpr constant metal::thread_scope thread_scope_system = static_cast<thread_scope>(__METAL_MEMORY_SCOPE_SYSTEM__);
}
#endif
"""

SOURCE = r"""
    uint tid = thread_position_in_threadgroup.x;
    threadgroup uint ok;
    uint w = want[0];
    if (tid == 0) {
        volatile coherent(system) device uint* f = (volatile coherent(system) device uint*)(flag);
        uint it = 0; uint got = 0;
        while (it < MAXIT) {
            metal::atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
            got = f[0];
            if (got == w) break;
            it++;
        }
        ok = (got == w) ? it + 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    metal::atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
    volatile coherent(system) device uint* r = (volatile coherent(system) device uint*)(rows) + (w % 2) * SLOT;
    for (uint i = tid; i < SLOT; i += threads_per_threadgroup.x) {
        uint v = r[i];
        uint row = i / W;
        uint col = i % W;
        if (col < 16) packed[row * 16 + col] = v;
        else if (col < 18) scales[row * 2 + (col - 16)] = v;
        else biases[row * 2 + (col - 18)] = v;
    }
    if (tid == 0) status[0] = ok;
"""


class Gate:
    _seq = 0

    def __init__(self, maxit=MAXIT):
        self.maxit = maxit
        self.kernel = mx.fast.metal_kernel(
            name="fastq4_ngram_gate", input_names=["flag", "want", "rows"],
            output_names=["packed", "scales", "biases", "status"], source=SOURCE, header=HEADER,
            atomic_outputs=False)
        self.flag = mx.zeros((FLAG_WORDS,), dtype=mx.uint32)
        self.rows = mx.zeros((ROW_BUF_WORDS,), dtype=mx.uint32)
        mx.eval(self.flag, self.rows)
        self.flag_view = np.array(self.flag, copy=False)
        self.rows_view = np.array(self.rows, copy=False)
        self.rows_view[0] = 0xABCD
        if not (self.flag_view.flags.writeable and int(self.rows[0].item()) == 0xABCD):
            raise RuntimeError("the NumPy view does not share the MLX buffer")
        self.rows_view[0] = 0

    @classmethod
    def claim(cls):
        cls._seq = cls._seq + 1 if cls._seq < 2**32 - 2 else 1
        return cls._seq

    def lookup(self, seq, verbose=False):
        """Rows for step `seq` as (16, 128) bf16, plus the kernel's raw outputs (packed, scales, biases, status)."""
        want = mx.array([seq], dtype=mx.uint32)
        outs = self.kernel(
            inputs=[self.flag, want, self.rows],
            template=[("MAXIT", self.maxit), ("SLOT", SLOT_WORDS), ("W", ROW_WORDS)],
            grid=(64, 1, 1), threadgroup=(64, 1, 1),
            output_shapes=[(ROWS, 16), (ROWS, 2), (ROWS, 2), (1,)], output_dtypes=[mx.uint32] * 4,
            verbose=verbose)
        packed, scales, biases, _status = outs
        values = mx.dequantize(packed, mx.view(scales, mx.bfloat16), mx.view(biases, mx.bfloat16),
                               group_size=32, bits=4)
        return values, outs

    def slot(self, seq):
        base = (seq % 2) * SLOT_WORDS
        return self.rows_view[base:base + SLOT_WORDS].reshape(ROWS, ROW_WORDS)

    def publish(self, seq):
        _barrier()
        self.flag_view[0] = seq


if __name__ == "__main__":
    import os
    import sys
    import tempfile
    g = Gate()
    rng = np.random.default_rng(3)
    # 1. the generated signature: flag and rows must be device buffers. MLX prints the source from C++, so
    # capture file descriptor 1 itself (contextlib.redirect_stdout would see nothing)
    _libc.fflush.argtypes = [ctypes.c_void_p]
    sys.stdout.flush()
    _libc.fflush(None)
    saved = os.dup(1)
    with tempfile.TemporaryFile() as tf:
        os.dup2(tf.fileno(), 1)
        try:
            s = g.claim()
            v, o = g.lookup(s, verbose=True)
            g.slot(s)[:] = 0
            g.publish(s)
            mx.eval(v, *o)
        finally:
            sys.stdout.flush()
            _libc.fflush(None)
            os.dup2(saved, 1)
            os.close(saved)
        tf.seek(0)
        text = tf.read().decode(errors="replace")
    sig = {n: ln.strip() for ln in text.splitlines() for n in ("flag", "want", "rows") if f" {n} [[buffer" in ln}
    print("signature:", *sig.values(), sep="\n  ")
    assert set(sig) == {"flag", "want", "rows"}, f"signature not found in the captured source ({len(text)} chars)"
    assert "device" in sig["flag"] and "device" in sig["rows"], "flag/rows are not device buffers"

    # 2. correctness and spin time with the host writing after commit
    def ref_values(words):
        w = mx.array(words)
        return mx.dequantize(w[:, :16], mx.view(w[:, 16:18], mx.bfloat16), mx.view(w[:, 18:20], mx.bfloat16),
                             group_size=32, bits=4)
    for delay in (0.0, 0.0005, 0.001, 0.002, 0.005, 0.02, 0.0, 0.0):
        s = g.claim()
        v, o = g.lookup(s)
        out = (v.astype(mx.float32) * 1.0).sum()
        mx.async_eval(out, *o)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < delay:
            pass
        words = rng.integers(0, 2**32, size=(ROWS, ROW_WORDS), dtype=np.uint64).astype(np.uint32)
        words[:, 16:] &= 0x3FFF3FFF  # finite bf16 scales and biases
        g.slot(s)[:] = words
        g.publish(s)
        t1 = time.perf_counter()
        mx.eval(out, *o)
        t2 = time.perf_counter()
        same = np.array_equal(np.array(v.astype(mx.float32)), np.array(ref_values(words).astype(mx.float32)))
        print(f"delay {delay * 1e3:5.1f} ms: rows correct {same}, spun {int(o[3].item()):9d} iterations, "
              f"done {1e3 * (t2 - t1):.3f} ms after the flag")
        assert same
    # 3. the cap: nobody publishes, so the kernel must give up and report 0
    gt = Gate(maxit=200_000)
    s = gt.claim()
    v, o = gt.lookup(s)
    t0 = time.perf_counter()
    mx.eval(v, *o)
    print(f"cap 200000 iterations, no flag: status {int(o[3].item())} (0 = gave up) after {1e3 * (time.perf_counter() - t0):.1f} ms")
    assert int(o[3].item()) == 0
