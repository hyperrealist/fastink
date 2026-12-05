"""Where does decode time go besides kernels? CPU graph-build time per step, synchronous
step time, pipelined time, and GPU time with the CPU side taken out of the picture.
usage: PYTHONPATH=. python tools/step_overhead.py [depth]"""
import os, sys, time
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")  # same as the server
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100000")
import mlx.core as mx
from mlx_vlm.utils import load
from fastink.engine import Engine

d = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
model, _ = load("models/mlx4")
eng = Engine(model.language_model, max_ctx=d + 4096)
eng.reset(need=d + 2048)
eng.pos = d
y = mx.array([1000], mx.int32)
for _ in range(5):
    mx.eval(eng.next_token(y))


def med(xs):
    return 1e3 * sorted(xs)[len(xs) // 2]


build, sync = [], []
for _ in range(30):
    t0 = time.perf_counter(); o = eng.next_token(y); t1 = time.perf_counter(); mx.eval(o); t2 = time.perf_counter()
    build.append(t1 - t0); sync.append(t2 - t0)
print(f"graph build (CPU) {med(build):.2f} ms | synchronous step {med(sync):.2f} ms -> GPU+submit {med(sync) - med(build):.2f} ms")
# pipelined (like the server)
ny = eng.next_token(y); mx.async_eval(ny)
t0 = time.perf_counter()
for _ in range(100):
    cur = ny; ny = eng.next_token(cur); mx.async_eval(ny); cur.item()
print(f"pipelined {10*(time.perf_counter() - t0):.2f} ms/token")
# GPU-only: build 8 steps into one graph (tokens chained), eval once
outs = []
t0 = time.perf_counter()
cur = y
for _ in range(8):
    cur = eng.next_token(cur)
tb = time.perf_counter()
mx.eval(cur)
t1 = time.perf_counter()
print(f"8 chained steps, one eval: build {1e3*(tb-t0)/8:.2f} ms/step, GPU {1e3*(t1-tb)/8:.2f} ms/step")
