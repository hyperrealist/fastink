"""Per-chunk prefill cost vs depth, server-identical setup (fp16, per-layer eval, blocked
attention, server buffer settings). Prefills real text in 1024-token chunks up to D tokens and
prints each chunk's time, split into global attention / sliding attention / MoE / rest.
usage: PYTHONPATH=. [WIRED=1] python tools/chunk_trace.py D [EVERY]   (print every EVERY-th chunk;
WIRED=1 wires MLX memory like the server does)"""
import os
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100000")
import sys, glob, time, collections
import mlx.core as mx
from mlx_vlm.utils import load
from mlx_vlm.models.inkling2 import language as L2
from fastink import prefill_attn
from fastink.prefix_cache import make_cache

D = int(sys.argv[1]); EVERY = int(sys.argv[2]) if len(sys.argv) > 2 else 1
model, proc = load("models/mlx4")
if os.environ.get("WIRED"):
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
lm = model.language_model
tok = proc.tokenizer
lm.set_dtype(mx.float16, predicate=lambda d: d == mx.bfloat16)
prefill_attn.install()
T = collections.defaultdict(float)


def timed(cls, attr, name_of):
    f = getattr(cls, attr)

    def g(self, x, *a, **k):
        if x.shape[1] == 1:
            return f(self, x, *a, **k)
        mx.eval(x)
        t0 = time.perf_counter()
        out = f(self, x, *a, **k)
        mx.eval(out)
        T[name_of(self)] += time.perf_counter() - t0
        return out
    setattr(cls, attr, g)


timed(L2.Attention, "__call__", lambda s: "attn_sliding" if s.is_sliding else "attn_global")
timed(L2.SparseMoE, "__call__", lambda s: "moe")
files = sorted(glob.glob(".venv/lib/python3.12/site-packages/mlx_vlm/**/*.py", recursive=True))
ids = tok.encode("\n\n".join(open(f).read() for f in files), add_special_tokens=False)
while len(ids) < D:
    ids = ids + ids
cache = make_cache(lm, 8)
for c in cache:
    if hasattr(c[0], "reserve"):
        c[0].reserve(D + 32768)
pos, i = 0, 0
print(f"{'depth':>7} {'total':>6} {'glob':>6} {'slide':>6} {'moe':>6} {'rest':>6}  active GiB")
while pos < D:
    n = min(1024, D - pos)
    T.clear()
    t0 = time.perf_counter()
    lm(mx.array([ids[pos:pos + n]]), cache=cache, skip_logits=True)
    mx.eval([c.state for c in cache])
    tt = time.perf_counter() - t0
    pos += n; i += 1
    if i % EVERY == 0 or pos >= D:
        rest = tt - sum(T.values())
        print(f"{pos:>7} {tt:6.2f} {T['attn_global']:6.2f} {T['attn_sliding']:6.2f} {T['moe']:6.2f} {rest:6.2f}  "
              f"{mx.get_active_memory() / 2**30:.1f}", flush=True)
