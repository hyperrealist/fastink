"""Native table reads (fastq4/rowread.c through ctypes) for fastq4.ngram.RowReader(native=True).

The Python reader spends a few µs of interpreter time per row (shard lookup, pread, copies) holding the GIL,
which the thread that drives the GPU also needs. Here the row offsets are computed with numpy and one C call reads
every row (on `threads` pthreads, after F_RDADVISE hints if `advise`); ctypes releases the GIL for the call. The
bytes written are the same as the Python reader's (fastq4/check_ngram.py compares them against stock).

The library is compiled with clang on first use into fastq4/_rowread.dylib (rebuilt when rowread.c is newer).
"""
import ctypes
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC, LIB = os.path.join(HERE, "rowread.c"), os.path.join(HERE, "_rowread.dylib")
_lib = None


def lib():
    global _lib
    if _lib is None:
        if not os.path.exists(LIB) or os.path.getmtime(LIB) < os.path.getmtime(SRC):
            tmp = f"{LIB}.{os.getpid()}.tmp"
            subprocess.run(["clang", "-O2", "-Wall", "-Werror", "-shared", "-fPIC", "-o", tmp, SRC], check=True)
            os.replace(tmp, LIB)
        h = ctypes.CDLL(LIB)   # CDLL: the GIL is released during calls
        h.fq4_read_rows.restype = ctypes.c_int
        h.fq4_read_rows.argtypes = [ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        _lib = h
    return _lib


class Native:
    """Offsets for a RowReader's layout: `starts` (row start of each shard) and `shards` (per shard, a list of
    (fd, base offset, bytes per row) parts in output order), as RowReader builds them."""

    def __init__(self, starts, shards, row_count, row_bytes):
        self.starts = np.asarray(starts, np.int64)
        self.nparts = len(shards[0])
        if any(len(s) != self.nparts for s in shards):
            raise ValueError("every shard needs the same parts")
        self.fd = np.array([[p[0] for p in s] for s in shards], np.int32)
        self.base = np.array([[p[1] for p in s] for s in shards], np.int64)
        self.nbytes = np.array([p[2] for p in shards[0]], np.int64)
        if any([p[2] for p in s] != list(self.nbytes) for s in shards) or int(self.nbytes.sum()) != row_bytes:
            raise ValueError("part sizes differ between shards or do not add up to a row")
        self.row_count, self.row_bytes = row_count, row_bytes
        lib()

    def read(self, ids, out, threads, advise):
        ids = np.asarray(ids, np.int64).reshape(-1)
        n = ids.size
        if out.dtype.itemsize * out.size != n * self.row_bytes or not out.flags.c_contiguous or not out.flags.writeable:
            raise ValueError("out must be a writable C-contiguous array of len(ids) rows")
        if n == 0:
            return
        if ids.min() < 0 or ids.max() >= self.row_count:
            raise IndexError("n-gram row outside the table")
        k = np.searchsorted(self.starts, ids, side="right") - 1
        local = ids - self.starts[k]
        off = np.ascontiguousarray(self.base[k] + local[:, None] * self.nbytes[None, :])
        fd = np.ascontiguousarray(self.fd[k])
        ln = np.ascontiguousarray(np.broadcast_to(self.nbytes.astype(np.int32), (n, self.nparts)))
        r = lib().fq4_read_rows(n, self.nparts, self.row_bytes, fd.ctypes.data, off.ctypes.data, ln.ctypes.data,
                                out.ctypes.data, int(threads), int(bool(advise)))
        if r != 0:
            raise OSError(-r, "n-gram table read: " + os.strerror(-r))
