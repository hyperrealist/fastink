"""GPU power-down after idle: decode step latency after an idle gap, with and without a tiny GPU
command every N seconds during the gap (the server's --gpu-keepalive, server.KEEPALIVE_EVERY).

On M1 Max the GPU powers down after ~1-1.5 s idle and the first command afterwards waits ~200-400 ms;
a tiny kernel every <= 1.0 s prevents it (HARDWARE.md "GPU power-down"). On a new Mac, find the
largest interval that still keeps the first step fast and set KEEPALIVE_EVERY below it.

usage: PYTHONPATH=. python tools/gpu_wake.py [IDLE_S=8] [INTERVALS=0,2,1.5,1,0.5]   (0 = no keep-alive)
  env  STEPS=4   decode steps timed after each gap (the clocks ramp up over the first few)
"""
import os
import sys
import time

os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100000")
import mlx.core as mx  # noqa: E402

mx.set_wired_limit(int(mx.device_info()["max_recommended_working_set_size"]))  # as the server
from tools.cc_prompts import prefilled_engine  # noqa: E402

IDLE = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
INTERVALS = [float(v) for v in (sys.argv[2] if len(sys.argv) > 2 else "0,2,1.5,1,0.5").split(",")]
lm, tok, eng, ids = prefilled_engine("code_write", max_ctx=8192)
P0 = eng.pos
x = mx.array([ids[-1]], mx.int32)
tick = mx.zeros((1,))


def steps(n):
    out = []
    for _ in range(n):
        eng.pos = P0
        t = time.perf_counter()
        mx.eval(eng.step(x))
        out.append(1e3 * (time.perf_counter() - t))
    return out


def idle(every):
    end = time.perf_counter() + IDLE
    while (left := end - time.perf_counter()) > 0:
        time.sleep(min(every, left) if every else left)
        if every and time.perf_counter() < end:
            mx.eval(tick + 1)


steps(5)
warm = sorted(steps(9))[4]
print(f"decode step, GPU awake: {warm:.1f} ms (median of 9)")
for every in INTERVALS:
    idle(every)
    s = steps(int(os.environ.get("STEPS", 4)))
    what = f"tiny kernel every {every:g} s" if every else "no keep-alive"
    print(f"after {IDLE:g} s idle, {what:24s}: first step {s[0]:6.1f} ms (+{s[0] - warm:5.1f}), "
          f"next {' '.join(f'{v:.1f}' for v in s[1:])}", flush=True)
