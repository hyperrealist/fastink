"""Memory readings for the engine's own decisions (elastic residency, reserve and pressure; ELASTIC.md sections 4-5).

proc(): this process's phys_footprint (what macOS charges it, what decides swap), the peak since reset_interval(),
wired and resident bytes, and its disk bytes read and written (libproc proc_pid_rusage, rusage_info_v4; the same
words as bench/2026-12-14-q4-f16eng/e0/sysio.py).

system(): the host's page counts (host_statistics64, HOST_VM_INFO64) in bytes: free, inactive, speculative,
purgeable (their sum is `available`, the benches' start-gate definition: vm_stat's free + inactive + speculative +
purgeable), compressor-held pages, swap-ins and swap-outs (counts), and kern.memorystatus_level (percent).

All reads are system calls of a few microseconds; nothing is written anywhere.
"""
import ctypes
import os

_sys = ctypes.CDLL("/usr/lib/libSystem.dylib")
_proc = ctypes.CDLL("/usr/lib/libproc.dylib")
VP = ctypes.c_void_p

_proc.proc_pid_rusage.restype = ctypes.c_int
_proc.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, VP]
_proc.proc_reset_footprint_interval.restype = ctypes.c_int
_proc.proc_reset_footprint_interval.argtypes = [ctypes.c_int]
_RU = (ctypes.c_uint64 * 64)()
RUSAGE_INFO_V4 = 4
_W = dict(wired=5, resident=6, footprint=7, diskio_read=16, diskio_written=17, lifetime_max_footprint=28,
          interval_max_footprint=33)


def proc(pid=None):
    if _proc.proc_pid_rusage(os.getpid() if pid is None else pid, RUSAGE_INFO_V4, ctypes.cast(_RU, VP)):
        return None
    return {k: int(_RU[2 + w]) for k, w in _W.items()}


def footprint():
    p = proc()
    return None if p is None else p["footprint"]


def reset_interval(pid=None):
    return int(_proc.proc_reset_footprint_interval(os.getpid() if pid is None else pid))


class _VM64(ctypes.Structure):
    _fields_ = [("free_count", ctypes.c_uint32), ("active_count", ctypes.c_uint32),
                ("inactive_count", ctypes.c_uint32), ("wire_count", ctypes.c_uint32),
                ("zero_fill_count", ctypes.c_uint64), ("reactivations", ctypes.c_uint64),
                ("pageins", ctypes.c_uint64), ("pageouts", ctypes.c_uint64), ("faults", ctypes.c_uint64),
                ("cow_faults", ctypes.c_uint64), ("lookups", ctypes.c_uint64), ("hits", ctypes.c_uint64),
                ("purges", ctypes.c_uint64), ("purgeable_count", ctypes.c_uint32),
                ("speculative_count", ctypes.c_uint32), ("decompressions", ctypes.c_uint64),
                ("compressions", ctypes.c_uint64), ("swapins", ctypes.c_uint64), ("swapouts", ctypes.c_uint64),
                ("compressor_page_count", ctypes.c_uint32), ("throttled_count", ctypes.c_uint32),
                ("external_page_count", ctypes.c_uint32), ("internal_page_count", ctypes.c_uint32),
                ("total_uncompressed_pages_in_compressor", ctypes.c_uint64)]


HOST_VM_INFO64 = 4
_sys.mach_host_self.restype = ctypes.c_uint32
_sys.host_statistics64.restype = ctypes.c_int
_sys.host_statistics64.argtypes = [ctypes.c_uint32, ctypes.c_int, VP, ctypes.POINTER(ctypes.c_uint32)]
_sys.sysctlbyname.restype = ctypes.c_int
_sys.sysctlbyname.argtypes = [ctypes.c_char_p, VP, ctypes.POINTER(ctypes.c_size_t), VP, ctypes.c_size_t]
_HOST = _sys.mach_host_self()


def _sysctl_int(name, ctype=ctypes.c_int64):
    v = ctype(0)
    n = ctypes.c_size_t(ctypes.sizeof(v))
    if _sys.sysctlbyname(name.encode(), ctypes.byref(v), ctypes.byref(n), None, 0):
        return None
    return int(v.value)


PAGE = _sysctl_int("hw.pagesize") or 16384


def system():
    vm = _VM64()
    cnt = ctypes.c_uint32(ctypes.sizeof(_VM64) // 4)
    if _sys.host_statistics64(_HOST, HOST_VM_INFO64, ctypes.byref(vm), ctypes.byref(cnt)):
        return None
    b = lambda n: int(n) * PAGE  # noqa: E731
    out = dict(free=b(vm.free_count), inactive=b(vm.inactive_count), speculative=b(vm.speculative_count),
               purgeable=b(vm.purgeable_count), compressor=b(vm.compressor_page_count), wired=b(vm.wire_count),
               swapins=int(vm.swapins), swapouts=int(vm.swapouts))
    out["available"] = out["free"] + out["inactive"] + out["speculative"] + out["purgeable"]
    out["level"] = _sysctl_int("kern.memorystatus_level", ctypes.c_int32)
    return out
