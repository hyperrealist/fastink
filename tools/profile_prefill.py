"""Prefill time breakdown (attention / MoE / rest) per chunk, bf16 or fp16.
usage: PYTHONPATH=. python tools/profile_prefill.py N CHUNK [fp16]"""
import sys, glob, time, collections
import mlx.core as mx
from mlx_vlm.utils import load
from mlx_vlm.models.inkling2 import language as L2
from fastink import prefill_attn
from fastink.prefix_cache import make_cache

N, CH = int(sys.argv[1]), int(sys.argv[2])
model, proc = load("models/mlx4")
lm = model.language_model
tok = proc.tokenizer
mx.set_cache_limit(2 << 30)
prefill_attn.install()
if "fp16" in sys.argv:
    lm.set_dtype(mx.float16, predicate=lambda d: d == mx.bfloat16)
T = collections.defaultdict(float)


def timed(cls, attr, name):
    f = getattr(cls, attr)

    def g(self, x, *a, **k):
        if x.shape[1] == 1:
            return f(self, x, *a, **k)
        mx.eval(x)
        t0 = time.perf_counter()
        out = f(self, x, *a, **k)
        mx.eval(out)
        T[name] += time.perf_counter() - t0
        return out
    setattr(cls, attr, g)


timed(L2.Attention, "__call__", "attention (proj+core)")
timed(L2.SwitchGLU if hasattr(L2, "SwitchGLU") else type(lm.model.layers[0].mlp.switch_mlp), "__call__", "experts (SwitchGLU)")
timed(L2.SparseMoE, "__call__", "moe total")
timed(L2.DecoderLayer, "__call__", "layer total")
files = sorted(glob.glob(".venv/lib/python3.12/site-packages/mlx_vlm/**/*.py", recursive=True))
ids = tok.encode("\n\n".join(open(f).read() for f in files), add_special_tokens=False)[:N]
cache = make_cache(lm, 8)
pos = 0
while pos < N:
    T.clear()
    t0 = time.perf_counter()
    out = lm(mx.array([ids[pos:pos + CH]]), cache=cache, skip_logits=True)
    mx.eval([c.state for c in cache])
    tot = time.perf_counter() - t0
    pos += CH
    lt = T["layer total"]
    print(f"chunk ending {pos:6d}: {tot:.2f}s ({CH/tot:.0f} tok/s) | " + " | ".join(
        f"{k} {v:.2f}" for k, v in T.items() if k != "layer total") + f" | rest {lt - T['attention (proj+core)'] - T['moe total']:.2f}", flush=True)
