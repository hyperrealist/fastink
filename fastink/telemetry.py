"""Local telemetry for measuring real use (opt-in: `--telemetry DIR`). macOS on Apple Silicon, no sudo.

Two JSON-lines files per day in DIR, numbers only (no prompt or reply text):
- `<date>-thermal.jsonl`, one sample per second from a separate process (`python -m fastink.telemetry DIR`,
  started by the server), so sampling never competes with the decode loop for the GIL:
  - `gpu_mhz`, `gpu_busy`: GPU clock while busy (residency-weighted over the P-states) and the busy share
    of the second (IOReport "GPU Performance States"; the clock table from the `pmgr` registry entry).
  - `gpu_w`, `cpu_w`, `dram_w`: power (IOReport "Energy Model"); `sys_w`: whole machine (SMC `PSTR`).
  - `t_gpu`, `t_cpu`: hottest GPU / CPU sensor (SMC `Tg*` / `Tp*`; null while the GPU is powered down);
    `t_die`, `t_die_avg`: SoC die sensors (IOHID "PMU tdie*", read every 5 s); `t_bat`: battery.
  - `fan`: fan speeds (rpm); `therm`: macOS thermal pressure (0 nominal, 1 moderate, 2 heavy, 3 trapping,
    4 sleeping); `mem`: memory pressure (1 normal, 2 warning, 4 critical); `swap_mb`; `load1`;
    `ac`: on mains power; `lowpower`: Low Power Mode.
- `<date>-requests.jsonl`, written by the server (`Recorder.event`): one record per request, prefill ahead
  and failure, plus the server's configuration at start. A request's `content` counts its reply's tokens
  by kind (`Segments`): thinking, prose, code (inside ``` fences), tool calls by tool (Claude Code's own
  tool names; any other tool is `tool:other` or `tool:mcp`), and struct (message headers); for each, the
  tokens from speculation rounds (`spec`), those rounds and the drafts they checked (a round that spans
  kinds is split by its tokens), and the tokens from plain steps. `last`: what the prompt ends with
  (tool_result, user, assistant).

`tools/telemetry_report.py` joins the two. A field is null where a source can't be read on this Mac.
"""
import ctypes
import json
import os
import plistlib
import struct
import subprocess
import sys
import threading
import time
from ctypes import byref, c_bool, c_char_p, c_double, c_int32, c_int64, c_long, c_size_t, c_uint8, c_uint16, \
    c_uint32, c_uint64, c_void_p, sizeof

INTERVAL = 1.0


def _day():
    return time.strftime("%Y-%m-%d")


def _write(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")


class Recorder:
    """(server) Appends event records to <dir>/<date>-requests.jsonl and runs the sampler process."""

    def __init__(self, d):
        self.dir = os.path.abspath(d)
        os.makedirs(self.dir, exist_ok=True)
        self.lock = threading.Lock()
        self.proc = None

    def event(self, kind, **fields):
        rec = {"t": round(time.time(), 3), "kind": kind, **fields}
        try:
            with self.lock:
                _write(os.path.join(self.dir, f"{_day()}-requests.jsonl"), rec)
        except Exception as e:  # noqa: BLE001  (telemetry must never fail a request)
            print(f"[telemetry] write failed: {e}", flush=True)

    def start_sampler(self):
        log = open(os.path.join(self.dir, "sampler.log"), "a")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.proc = subprocess.Popen([sys.executable, "-m", "fastink.telemetry", self.dir, "--ppid", str(os.getpid())],
                                     cwd=root, stdout=log, stderr=log, stdin=subprocess.DEVNULL)

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()


# Tool names recorded as themselves (Claude Code's built-in tools); any other name is "other" or "mcp".
TOOLS = {"Agent", "AskUserQuestion", "Bash", "BashOutput", "Edit", "ExitPlanMode", "Glob", "Grep", "KillShell", "LS",
         "Monitor", "MultiEdit", "NotebookEdit", "Read", "Skill", "SlashCommand", "Task", "TaskCreate", "TaskGet",
         "TaskList", "TaskOutput", "TaskStop", "TaskUpdate", "TodoWrite", "ToolSearch", "WebFetch", "WebSearch",
         "Write"}


class Segments:
    """Labels each generated token by the kind of text it belongs to and counts, per label, tokens and the
    speculation rounds that produced them: what kind of text drafts land on. The server feeds every emitted
    token, then calls mark() once per round or plain step."""

    def __init__(self, tok, model_msg, think, text, tool_json, end_msg, special_min):
        self.tok = tok
        self.ids = (model_msg, think, text, tool_json, end_msg, special_min)
        self.kind, self.header, self.tool = None, [], "tool:other"
        self.code, self.run = False, 0  # inside a ``` fence; backticks in a row so far
        self.pend = []                  # labels of the tokens fed since the last mark
        self.acc = {}                   # label -> [tokens, rounds, drafts checked, plain-step tokens, round tokens]
        self.text = {}                  # token id -> decoded text (single tokens: backticks are ASCII)

    def wrap(self, emit):
        def f(t):
            try:
                self.feed(t)
            except Exception:  # noqa: BLE001  (telemetry must never fail a request)
                self.pend.append("error")
            return emit(t)
        return f

    def _backticks(self, s):
        for ch in s:
            if ch == "`":
                self.run += 1
                continue
            if self.run >= 3:
                self.code = not self.code
            self.run = 0

    def feed(self, t):
        model_msg, think, text, tool_json, end_msg, special_min = self.ids
        lab = "struct"
        if t >= special_min:
            if t == model_msg:
                self.kind, self.header = "header", []
            elif t in (think, text):
                self.kind, self.code, self.run = "thinking" if t == think else "text", False, 0
            elif t == tool_json:
                name = self.tok.decode(self.header).strip()
                self.kind = "tool"
                self.tool = "tool:" + (name if name in TOOLS else "mcp" if name.startswith("mcp__") else "other")
            elif t == end_msg:
                self.kind = None
        elif self.kind == "header":
            self.header.append(t)
        elif self.kind == "tool":
            lab = self.tool
        else:  # thinking, text, or text outside a message
            s = self.text.get(t)
            if s is None:
                s = self.text[t] = self.tok.decode([t])
            lab = "code" if self.code else "thinking" if self.kind == "thinking" else "prose"
            self._backticks(s)
        self.pend.append(lab)

    def mark(self, k=None, plain=False):
        """The tokens fed since the last mark came from one speculation round that checked k drafts, from
        plain steps (plain=True), or from neither (the first token, sampled from the prefill)."""
        m = len(self.pend)
        for lab in self.pend:
            a = self.acc.setdefault(lab, [0, 0.0, 0.0, 0, 0])
            a[0] += 1
            if k is not None:
                a[1] += 1 / m
                a[2] += k / m
                a[4] += 1
            elif plain:
                a[3] += 1
        self.pend = []

    def stats(self):
        self.mark()
        return {lab: {"tokens": a[0], "spec": a[4], "rounds": round(a[1], 2), "drafts": round(a[2], 2),
                      "plain": a[3]} for lab, a in sorted(self.acc.items())}


def last_message(msgs):
    """What the prompt ends with: a tool result, a user message, or an assistant turn to continue."""
    if not msgs:
        return None
    m = msgs[-1]
    if m.get("role") == "tool":
        return "tool_result"
    c = m.get("content")
    if isinstance(c, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in c):
        return "tool_result"
    return m.get("role")


# ======================================================================================
# Sources. Each is optional: a failure leaves its fields null.
# ======================================================================================
_CF = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
_IOKit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
_UTF8 = 0x08000100
for _n, _r, _a in [("CFStringCreateWithCString", c_void_p, [c_void_p, c_char_p, c_uint32]),
                   ("CFStringGetCString", c_bool, [c_void_p, c_char_p, c_long, c_uint32]),
                   ("CFNumberCreate", c_void_p, [c_void_p, c_int32, c_void_p]),
                   ("CFDictionaryCreate", c_void_p, [c_void_p, c_void_p, c_void_p, c_long, c_void_p, c_void_p]),
                   ("CFDictionaryCreateMutableCopy", c_void_p, [c_void_p, c_long, c_void_p]),
                   ("CFDictionaryGetValue", c_void_p, [c_void_p, c_void_p]),
                   ("CFArrayGetCount", c_long, [c_void_p]),
                   ("CFArrayGetValueAtIndex", c_void_p, [c_void_p, c_long]),
                   ("CFEqual", c_bool, [c_void_p, c_void_p]),
                   ("CFRelease", None, [c_void_p])]:
    _f = getattr(_CF, _n)
    _f.restype, _f.argtypes = _r, _a


def _cfstr(s):
    return _CF.CFStringCreateWithCString(None, s.encode(), _UTF8)


_BUF = ctypes.create_string_buffer(512)


def _pystr(cf):
    return _BUF.value.decode() if cf and _CF.CFStringGetCString(cf, _BUF, 512, _UTF8) else ""


class IOReport:
    """GPU clock / busy share and GPU, CPU, DRAM power over each interval."""
    SCALE = {"mJ": 1e-3, "uJ": 1e-6, "nJ": 1e-9}

    def __init__(self):
        R = self.R = ctypes.CDLL("/usr/lib/libIOReport.dylib")
        for n, r, a in [("IOReportCopyChannelsInGroup", c_void_p, [c_void_p, c_void_p, c_uint64, c_uint64, c_uint64]),
                        ("IOReportMergeChannels", None, [c_void_p, c_void_p, c_void_p]),
                        ("IOReportCreateSubscription", c_void_p, [c_void_p, c_void_p, ctypes.POINTER(c_void_p), c_uint64,
                                                                  c_void_p]),
                        ("IOReportCreateSamples", c_void_p, [c_void_p, c_void_p, c_void_p]),
                        ("IOReportCreateSamplesDelta", c_void_p, [c_void_p, c_void_p, c_void_p]),
                        ("IOReportChannelGetGroup", c_void_p, [c_void_p]),
                        ("IOReportChannelGetChannelName", c_void_p, [c_void_p]),
                        ("IOReportChannelGetUnitLabel", c_void_p, [c_void_p]),
                        ("IOReportSimpleGetIntegerValue", c_int64, [c_void_p, c_int32]),
                        ("IOReportStateGetCount", c_int32, [c_void_p]),
                        ("IOReportStateGetNameForIndex", c_void_p, [c_void_p, c_int32]),
                        ("IOReportStateGetResidency", c_int64, [c_void_p, c_int32])]:
            f = getattr(R, n)
            f.restype, f.argtypes = r, a
        ch = R.IOReportCopyChannelsInGroup(_cfstr("Energy Model"), None, 0, 0, 0)
        gpu = R.IOReportCopyChannelsInGroup(_cfstr("GPU Stats"), _cfstr("GPU Performance States"), 0, 0, 0)
        R.IOReportMergeChannels(ch, gpu, None)
        self.chans = _CF.CFDictionaryCreateMutableCopy(None, 0, ch)
        self.subbed = c_void_p()
        self.sub = R.IOReportCreateSubscription(None, self.chans, byref(self.subbed), 0, None)
        if not self.sub:
            raise RuntimeError("IOReport subscription failed")
        self.key = _cfstr("IOReportChannels")
        self.freqs = self._gpu_freqs()
        self.prev = R.IOReportCreateSamples(self.sub, self.subbed, None)
        self.tprev = time.monotonic()

    @staticmethod
    def _gpu_freqs():
        """GPU P-state clocks (MHz), P1 first: the pmgr entry's voltage-states9, (Hz, mV) pairs."""
        out = subprocess.run(["/usr/sbin/ioreg", "-a", "-r", "-n", "pmgr"], capture_output=True, check=True).stdout
        for e in plistlib.loads(out):
            raw = e.get("voltage-states9")
            if raw:
                hz = [struct.unpack_from("<I", raw, i)[0] for i in range(0, len(raw), 8)]
                return [h / 1e6 for h in hz if h]
        return []

    def sample(self):
        R = self.R
        cur = R.IOReportCreateSamples(self.sub, self.subbed, None)
        now = time.monotonic()
        dt, self.tprev = max(now - self.tprev, 1e-3), now
        d = R.IOReportCreateSamplesDelta(self.prev, cur, None)
        _CF.CFRelease(self.prev)
        self.prev = cur
        res = {"gpu_mhz": None, "gpu_busy": None, "gpu_w": None, "cpu_w": None, "dram_w": None}
        try:
            arr = _CF.CFDictionaryGetValue(d, self.key)
            dram = 0.0
            for i in range(_CF.CFArrayGetCount(arr) if arr else 0):
                c = _CF.CFArrayGetValueAtIndex(arr, i)
                group, name = _pystr(R.IOReportChannelGetGroup(c)), _pystr(R.IOReportChannelGetChannelName(c))
                if group == "Energy Model":
                    if name in ("GPU Energy", "CPU Energy") or name.startswith("DRAM"):
                        w = R.IOReportSimpleGetIntegerValue(c, 0) * self.SCALE.get(
                            _pystr(R.IOReportChannelGetUnitLabel(c)), 1e-3) / dt
                        if name.startswith("DRAM"):
                            dram += w
                        else:
                            res["gpu_w" if name.startswith("GPU") else "cpu_w"] = round(w, 2)
                elif name == "GPUPH":
                    busy = tot = mhz = 0.0
                    p = 0
                    for j in range(R.IOReportStateGetCount(c)):
                        r = R.IOReportStateGetResidency(c, j)
                        tot += r
                        if _pystr(R.IOReportStateGetNameForIndex(c, j)).startswith("P"):
                            busy += r
                            if self.freqs:
                                mhz += r * self.freqs[min(p, len(self.freqs) - 1)]
                            p += 1
                    if tot:
                        res["gpu_busy"] = round(busy / tot, 3)
                    if busy and self.freqs:
                        res["gpu_mhz"] = round(mhz / busy)
            res["dram_w"] = round(dram, 2)
        finally:
            _CF.CFRelease(d)
        return res


class HIDTemps:
    """SoC die and battery temperatures from the IOHID temperature sensors."""

    def __init__(self):
        K = _IOKit
        for n, r, a in [("IOHIDEventSystemClientCreate", c_void_p, [c_void_p]),
                        ("IOHIDEventSystemClientSetMatching", None, [c_void_p, c_void_p]),
                        ("IOHIDEventSystemClientCopyServices", c_void_p, [c_void_p]),
                        ("IOHIDServiceClientCopyProperty", c_void_p, [c_void_p, c_void_p]),
                        ("IOHIDServiceClientCopyEvent", c_void_p, [c_void_p, c_int64, c_int32, c_int64]),
                        ("IOHIDEventGetFloatValue", c_double, [c_void_p, c_int32])]:
            f = getattr(K, n)
            f.restype, f.argtypes = r, a
        num = [ctypes.c_int32(0xff00), ctypes.c_int32(5)]  # usage page AppleVendor, usage TemperatureSensor
        keys = (c_void_p * 2)(_cfstr("PrimaryUsagePage"), _cfstr("PrimaryUsage"))
        vals = (c_void_p * 2)(*[_CF.CFNumberCreate(None, 3, byref(x)) for x in num])
        kcb = ctypes.addressof(c_void_p.in_dll(_CF, "kCFTypeDictionaryKeyCallBacks"))
        vcb = ctypes.addressof(c_void_p.in_dll(_CF, "kCFTypeDictionaryValueCallBacks"))
        self.client = K.IOHIDEventSystemClientCreate(None)
        K.IOHIDEventSystemClientSetMatching(self.client, _CF.CFDictionaryCreate(None, keys, vals, 2, kcb, vcb))
        self.prod = _cfstr("Product")
        self.svcs, self.names, self.at = None, [], 0.0
        self.last, self.read_at = {}, 0.0

    def _refresh(self):
        if self.svcs:
            _CF.CFRelease(self.svcs)
        self.svcs = _IOKit.IOHIDEventSystemClientCopyServices(self.client)
        self.names = []
        for i in range(_CF.CFArrayGetCount(self.svcs) if self.svcs else 0):
            p = _IOKit.IOHIDServiceClientCopyProperty(_CF.CFArrayGetValueAtIndex(self.svcs, i), self.prod)
            self.names.append(_pystr(p))
            if p:
                _CF.CFRelease(p)
        self.at = time.monotonic()

    def sample(self):
        """Every 5 s (~30 ms a read, and die temperatures move slowly); the last values in between."""
        if time.monotonic() - self.read_at < 5:
            return self.last
        self.read_at = time.monotonic()
        if self.svcs is None or time.monotonic() - self.at > 600:  # services can change (sleep / wake)
            self._refresh()
        die, bat = [], []
        for i, name in enumerate(self.names):
            if not (name.startswith("PMU tdie") or name.startswith("gas gauge")):
                continue
            ev = _IOKit.IOHIDServiceClientCopyEvent(_CF.CFArrayGetValueAtIndex(self.svcs, i), 15, 0, 0)
            if not ev:
                continue
            v = _IOKit.IOHIDEventGetFloatValue(ev, 15 << 16)
            _CF.CFRelease(ev)
            (die if name.startswith("PMU") else bat).append(v)
        self.last = {"t_die": round(max(die), 1) if die else None,
                     "t_die_avg": round(sum(die) / len(die), 1) if die else None,
                     "t_bat": round(max(bat), 1) if bat else None}
        return self.last


class SMC:
    """GPU and CPU temperatures, fans and whole-machine power from the System Management Controller."""

    class _Vers(ctypes.Structure):
        _fields_ = [("major", c_uint8), ("minor", c_uint8), ("build", c_uint8), ("reserved", c_uint8),
                    ("release", c_uint16)]

    class _PLimit(ctypes.Structure):
        _fields_ = [("version", c_uint16), ("length", c_uint16), ("cpu", c_uint32), ("gpu", c_uint32),
                    ("mem", c_uint32)]

    class _KeyInfo(ctypes.Structure):
        _fields_ = [("dataSize", c_uint32), ("dataType", c_uint32), ("dataAttributes", c_uint8)]

    class _Data(ctypes.Structure):
        pass

    _Data._fields_ = [("key", c_uint32), ("vers", _Vers), ("pLimit", _PLimit), ("keyInfo", _KeyInfo),
                      ("result", c_uint8), ("status", c_uint8), ("data8", c_uint8), ("data32", c_uint32),
                      ("bytes", c_uint8 * 32)]

    GPU = ["Tg05", "Tg0D", "Tg0L", "Tg0T", "Tg0f", "Tg0j", "Tg0P", "Tg0X", "Tg0b", "Tg1Y", "Tg1k"]
    CPU = ["Tp01", "Tp05", "Tp09", "Tp0D", "Tp0H", "Tp0L", "Tp0P", "Tp0T", "Tp0X", "Tp0b", "Tp0f", "Tp0j",
           "Tp1h", "Tp1t", "Tp1p", "Tp1l"]

    def __init__(self):
        K = _IOKit
        K.IOServiceMatching.restype, K.IOServiceMatching.argtypes = c_void_p, [c_char_p]
        K.IOServiceGetMatchingService.restype, K.IOServiceGetMatchingService.argtypes = c_uint32, [c_uint32, c_void_p]
        K.IOServiceOpen.argtypes = [c_uint32, c_uint32, c_uint32, ctypes.POINTER(c_uint32)]
        K.IOConnectCallStructMethod.argtypes = [c_uint32, c_uint32, c_void_p, c_size_t, c_void_p,
                                                ctypes.POINTER(c_size_t)]
        task = c_uint32.in_dll(ctypes.CDLL("/usr/lib/libSystem.dylib"), "mach_task_self_").value
        svc = K.IOServiceGetMatchingService(0, K.IOServiceMatching(b"AppleSMC"))
        self.conn = c_uint32()
        if not svc or K.IOServiceOpen(svc, task, 0, byref(self.conn)):
            raise RuntimeError("AppleSMC not available")
        self.info = {}
        n = self.read("FNum")
        self.fans = [f"F{i}Ac" for i in range(int(n or 0))]
        self.gpu = [k for k in self.GPU if isinstance(self.read(k), float)]
        self.cpu = [k for k in self.CPU if isinstance(self.read(k), float)]

    def _call(self, inp):
        out, n = self._Data(), c_size_t(sizeof(self._Data))
        r = _IOKit.IOConnectCallStructMethod(self.conn.value, 2, byref(inp), sizeof(self._Data), byref(out), byref(n))
        return out if r == 0 and out.result == 0 else None

    def read(self, key):
        k = struct.unpack(">I", key.encode())[0]
        if key not in self.info:
            o = self._call(self._Data(key=k, data8=9))
            self.info[key] = None if o is None else (o.keyInfo.dataSize, struct.pack(">I", o.keyInfo.dataType))
        if self.info[key] is None:
            return None
        size, typ = self.info[key]
        i = self._Data(key=k, data8=5)
        i.keyInfo.dataSize = size
        o = self._call(i)
        if o is None:
            return None
        b = bytes(o.bytes[:size])
        if typ == b"flt " and size == 4:
            return struct.unpack("<f", b)[0]
        if typ.startswith(b"ui"):
            return int.from_bytes(b, "big")
        return None

    def sample(self):
        def hottest(keys):
            v = [x for x in (self.read(k) for k in keys) if x is not None and 15 < x < 130]  # GPU off: ~9
            return round(max(v), 1) if v else None
        sw = self.read("PSTR")
        return {"t_gpu": hottest(self.gpu), "t_cpu": hottest(self.cpu),
                "fan": [round(self.read(k) or 0) for k in self.fans],
                "sys_w": None if sw is None else round(sw, 2)}


class System:
    """Thermal and memory pressure, swap, load, power source, Low Power Mode."""

    def __init__(self):
        libc = self.libc = ctypes.CDLL("/usr/lib/libSystem.dylib")
        libc.notify_register_check.argtypes = [c_char_p, ctypes.POINTER(c_int32)]
        libc.notify_get_state.argtypes = [c_int32, ctypes.POINTER(c_uint64)]
        libc.sysctlbyname.argtypes = [c_char_p, c_void_p, ctypes.POINTER(c_size_t), c_void_p, c_size_t]
        self.tok = c_int32()
        self.therm_ok = libc.notify_register_check(b"com.apple.system.thermalpressurelevel", byref(self.tok)) == 0
        _IOKit.IOPSCopyPowerSourcesInfo.restype = c_void_p
        _IOKit.IOPSGetProvidingPowerSourceType.restype, _IOKit.IOPSGetProvidingPowerSourceType.argtypes = \
            c_void_p, [c_void_p]
        self.ac_str = _cfstr("AC Power")
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
        objc.objc_getClass.restype, objc.objc_getClass.argtypes = c_void_p, [c_char_p]
        objc.sel_registerName.restype, objc.sel_registerName.argtypes = c_void_p, [c_char_p]
        send = ctypes.cast(objc.objc_msgSend, c_void_p).value
        pinfo = ctypes.CFUNCTYPE(c_void_p, c_void_p, c_void_p)(send)(objc.objc_getClass(b"NSProcessInfo"),
                                                                    objc.sel_registerName(b"processInfo"))
        lowp = ctypes.CFUNCTYPE(c_bool, c_void_p, c_void_p)(send)
        sel = objc.sel_registerName(b"isLowPowerModeEnabled")
        self.lowpower = lambda: bool(lowp(pinfo, sel))
        self.slow, self.at = {}, 0.0

    def _sysctl_int(self, name):
        v, n = c_int32(), c_size_t(4)
        return v.value if self.libc.sysctlbyname(name, byref(v), byref(n), None, 0) == 0 else None

    def _swap_mb(self):
        buf, n = (c_uint8 * 32)(), c_size_t(32)  # xsw_usage: total, avail, used (u64), pagesize, encrypted
        if self.libc.sysctlbyname(b"vm.swapusage", buf, byref(n), None, 0):
            return None
        return round(struct.unpack_from("<QQQ", bytes(buf))[2] / 2**20)

    def sample(self):
        st = c_uint64()
        therm = st.value if self.therm_ok and self.libc.notify_get_state(self.tok, byref(st)) == 0 else None
        if time.monotonic() - self.at > 30:  # slow-changing: every 30 s
            ps = _IOKit.IOPSCopyPowerSourcesInfo()
            src = _IOKit.IOPSGetProvidingPowerSourceType(ps) if ps else None
            ac = bool(src and _CF.CFEqual(src, self.ac_str))
            if ps:
                _CF.CFRelease(ps)
            self.slow, self.at = {"ac": ac, "lowpower": self.lowpower()}, time.monotonic()
        return {"therm": therm, "mem": self._sysctl_int(b"kern.memorystatus_vm_pressure_level"),
                "swap_mb": self._swap_mb(), "load1": round(os.getloadavg()[0], 2), **self.slow}


def sources():
    out = []
    for cls in (IOReport, HIDTemps, SMC, System):
        try:
            out.append(cls())
        except Exception as e:  # noqa: BLE001
            print(f"telemetry: {cls.__name__} unavailable: {e}", flush=True)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Sample GPU clock, power and temperatures once a second.")
    ap.add_argument("dir")
    ap.add_argument("--ppid", type=int, default=0, help="exit when this process (the server) is gone")
    ap.add_argument("--interval", type=float, default=INTERVAL)
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    src = sources()
    print(f"telemetry: sampling {', '.join(type(s).__name__ for s in src)} every {a.interval:g} s into {a.dir}",
          flush=True)
    fails = {}
    nxt = time.monotonic()
    while True:
        if a.ppid and os.getppid() != a.ppid:
            return
        rec = {"t": round(time.time(), 2)}
        for s in src:
            try:
                rec.update(s.sample())
            except Exception as e:  # noqa: BLE001
                n = fails[type(s).__name__] = fails.get(type(s).__name__, 0) + 1
                if n in (1, 100, 10000):
                    print(f"telemetry: {type(s).__name__} failed ({n}x): {e}", flush=True)
        _write(os.path.join(a.dir, f"{_day()}-thermal.jsonl"), rec)
        nxt += a.interval
        now = time.monotonic()
        if nxt < now:  # fell behind (sleep / wake): don't catch up
            nxt = now + a.interval
        time.sleep(nxt - now)


if __name__ == "__main__":
    main()
