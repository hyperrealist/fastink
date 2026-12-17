"""Clock sidecar for the clock tests (README), written before any run (2026-12-11).

bench/2026-12-11-q4-mtphost/explore/iosampler.py (its Raw class copied unchanged) plus the SMC: every INTERVAL
seconds one line with the GPU P-state residencies and the GPU / CPU / DRAM energy since the last line (IOReport), the
GPU die temperatures (SMC Tg05, Tg0D, Tg0L, Tg0T; about 9 when the GPU is powered off), the hottest CPU temperature
(SMC Tp*), the fan speeds and the whole-machine power (SMC PSTR, W). The IOHID SoC die temperatures (PMU tdie*, max
and mean) are read every 5 s and repeated in between. Meant to run under `taskpolicy -c background` (E-cores). Times
are CLOCK_UPTIME_RAW, the clock of .venv-qwen4's time.perf_counter().
usage: /usr/sbin/taskpolicy -c background /usr/bin/python3 -I sampler.py OUT.jsonl [INTERVAL_S (0.25)]
Stops on SIGTERM or SIGINT.
"""
import json
import os
import signal
import sys
import time

clk = lambda: time.clock_gettime(time.CLOCK_UPTIME_RAW)     # noqa: E731

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # the repository root
from fastink.telemetry import _CF, SMC, HIDTemps, IOReport, _pystr  # noqa: E402

OUT, IV = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
stop = []
signal.signal(signal.SIGTERM, lambda *a: stop.append(1))
signal.signal(signal.SIGINT, lambda *a: stop.append(1))


class Raw(IOReport):
    def raw(self):
        """Deltas since the last call: P-state residencies (GPUPH, in state order) and energies in J."""
        R = self.R
        t0 = clk()
        cur = R.IOReportCreateSamples(self.sub, self.subbed, None)
        t1 = clk()
        d = R.IOReportCreateSamplesDelta(self.prev, cur, None)
        _CF.CFRelease(self.prev)
        self.prev = cur
        res = {"t0": round(t0, 6), "t1": round(t1, 6), "gpu_j": 0.0, "cpu_j": 0.0, "dram_j": 0.0, "states": None,
               "res": None}
        try:
            arr = _CF.CFDictionaryGetValue(d, self.key)
            for i in range(_CF.CFArrayGetCount(arr) if arr else 0):
                c = _CF.CFArrayGetValueAtIndex(arr, i)
                group, name = _pystr(R.IOReportChannelGetGroup(c)), _pystr(R.IOReportChannelGetChannelName(c))
                if group == "Energy Model":
                    if name in ("GPU Energy", "CPU Energy") or name.startswith("DRAM"):
                        j = R.IOReportSimpleGetIntegerValue(c, 0) * self.SCALE.get(
                            _pystr(R.IOReportChannelGetUnitLabel(c)), 1e-3)
                        k = "dram_j" if name.startswith("DRAM") else ("gpu_j" if name.startswith("GPU") else "cpu_j")
                        res[k] = round(res[k] + j, 6)
                elif name == "GPUPH":
                    n = R.IOReportStateGetCount(c)
                    res["states"] = [_pystr(R.IOReportStateGetNameForIndex(c, j)) for j in range(n)]
                    res["res"] = [R.IOReportStateGetResidency(c, j) for j in range(n)]
        finally:
            _CF.CFRelease(d)
        return res


io, smc, hid = Raw(), SMC(), HIDTemps()
hid.read_at = -1e9     # its 5 s rate limit uses time.monotonic(), which starts at 0 per process in this Python
f = open(OUT, "a")
f.write(json.dumps({"kind": "setup", "freqs": io.freqs, "interval": IV, "t": round(clk(), 6), "gpu_keys": smc.gpu,
                    "cpu_keys": smc.cpu, "fans": smc.fans}) + "\n")
f.flush()
states_written = False
nxt = clk() + IV
while not stop:
    time.sleep(max(0.0, nxt - clk()))
    nxt = max(nxt + IV, clk() + IV / 2)      # no catch-up bursts after a late wake-up
    r = io.raw()
    tg = [smc.read(k) for k in smc.gpu]
    tp = [x for x in (smc.read(k) for k in smc.cpu) if x is not None and 15 < x < 130]
    sw = smc.read("PSTR")
    h = hid.sample()
    r.update(tg=[None if x is None else round(x, 2) for x in tg], tp=round(max(tp), 2) if tp else None,
             fan=[round(smc.read(k) or 0) for k in smc.fans], sys_w=None if sw is None else round(sw, 3),
             t_die=h.get("t_die"), t_die_avg=h.get("t_die_avg"), t2=round(clk(), 6))
    if not states_written and r["states"]:
        f.write(json.dumps({"kind": "states", "states": r["states"]}) + "\n")
        states_written = True
    r.pop("states")
    f.write(json.dumps(r) + "\n")
    f.flush()
f.write(json.dumps({"kind": "stop", "t": round(clk(), 6)}) + "\n")
f.close()
