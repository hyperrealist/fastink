"""Drop files' pages from the macOS page cache, e.g. the model weight files once they are loaded.

mlx-vlm loads the weights with mx.load and evaluates them, so they are copied into MLX buffers and the files are
not read again; their pages stay in the page cache (about 7 GiB after a Qwen4 load on a 32 GB Mac) until the
kernel reclaims them. msync(MS_INVALIDATE) on a read-only shared mapping drops a file's clean pages (checked with
mincore and the disk driver's read counters, bench/2026-12-07-q4-lookup/evict_test.py). Host only: no computed
value changes.
"""
import ctypes
import os
import time

_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
_libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_PROT_READ, _MAP_SHARED, _MS_INVALIDATE = 1, 1, 2


def drop(paths):
    """Drop the cached pages of each file in `paths` (deduplicated by real path). Returns (files, bytes, seconds)."""
    t, files, total = time.perf_counter(), sorted({os.path.realpath(p) for p in paths}), 0
    for fn in files:
        size = os.path.getsize(fn)
        if size == 0:
            continue
        fd = os.open(fn, os.O_RDONLY)
        try:
            a = _libc.mmap(None, size, _PROT_READ, _MAP_SHARED, fd, 0)
            if a is None or a == ctypes.c_void_p(-1).value:
                raise OSError(ctypes.get_errno(), "mmap " + fn)
            try:
                if _libc.msync(a, size, _MS_INVALIDATE) != 0:
                    raise OSError(ctypes.get_errno(), "msync " + fn)
            finally:
                _libc.munmap(a, size)
        finally:
            os.close(fd)
        total += size
    return len(files), total, time.perf_counter() - t


class dropping:
    """Context manager: drop the pages of `paths` every `every` seconds from a background thread, e.g. around
    mlx-vlm's load, so the page cache does not hold a second copy of the weights while they are copied into MLX
    buffers (bench/2026-12-10-q4-loadcache). Dropped clean pages are read again from the file if needed; the data
    read never changes. On exit it drops once more and records `self.n` (drops) and `self.secs` (time in them)."""

    def __init__(self, paths, every=0.25):
        self.paths, self.every, self.n, self.secs = list(paths), every, 0, 0.0

    def _loop(self):
        while not self._stop.wait(self.every):
            self.secs += drop(self.paths)[2]
            self.n += 1

    def __enter__(self):
        import threading
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._th.join()
        self.secs += drop(self.paths)[2]
        self.n += 1
        return False


def weight_files(model_dir):
    """The safetensors files mlx-vlm loads from `model_dir` (real paths)."""
    return sorted(os.path.realpath(os.path.join(model_dir, f)) for f in os.listdir(model_dir)
                  if f.endswith(".safetensors"))
