"""True GPU cost of one dependent launch in the real pipelined decode: inject X extra tiny
pass-through kernels on the residual stream after every experts call and time the step.
usage: PYTHONPATH=. python tools/launch_inject.py [X,X,...] [depth]"""
import os, sys, time
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100000")
import mlx.core as mx
from mlx_vlm.utils import load
from fastink import kern as K
from fastink.engine import Engine

xs = [int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "0,4,0,4").split(",")]
d = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
pt = mx.fast.metal_kernel(name="passthru", input_names=["x"], output_names=["out"],
                          source="uint i = thread_position_in_grid.x; out[i] = x[i];")
orig = K.experts
EXTRA = [0]


def ex(*a, **kw):
    out = orig(*a, **kw)
    for _ in range(EXTRA[0]):
        out = pt(inputs=[out], grid=(out.size, 1, 1), threadgroup=(256, 1, 1),
                 output_shapes=[out.shape], output_dtypes=[out.dtype])[0]
    return out


K.experts = ex
model, _ = load("models/mlx4")
eng = Engine(model.language_model, max_ctx=d + 4096)
eng.reset(need=d + 2048)
y = mx.array([1000], mx.int32)
for X in xs:
    EXTRA[0] = X
    eng.pos = d
    for _ in range(5):
        mx.eval(eng.next_token(y))
    ny = eng.next_token(y); mx.async_eval(ny)
    t0 = time.perf_counter()
    for _ in range(100):
        cur = ny; ny = eng.next_token(cur); mx.async_eval(ny); cur.item()
    ms = 10 * (time.perf_counter() - t0)
    print(f"+{X} launches/visit ({48 * X}/token): pipelined {ms:.2f} ms/token", flush=True)
