"""Fixed cost of short prefills (a tool result / reply suffix) at depth, server-identical setup
(fp16, per-layer eval, blocked attention). usage: PYTHONPATH=. python tools/small_prefill.py D1,D2 T1,T2,...
Set MLX_MAX_MB_PER_BUFFER=100000 MLX_MAX_OPS_PER_BUFFER=100000 to match the server (results differ without).
REPS=n AB=async|eval: alternate per-layer eval with async_eval / no eval, median of n each."""
import os, sys, glob, time, collections, statistics
import mlx.core as mx
from mlx_vlm.utils import load
from mlx_vlm.models.inkling2 import language as L2
from fastink import prefill_attn
from fastink.prefix_cache import make_cache

depths = [int(x) for x in sys.argv[1].split(",")]
Ts = [int(x) for x in sys.argv[2].split(",")]
model, proc = load("models/mlx4")
lm = model.language_model
tok = proc.tokenizer
mx.set_cache_limit(2 << 30)
lm.set_dtype(mx.float16, predicate=lambda d: d == mx.bfloat16)
prefill_attn.install()
T = collections.defaultdict(float)
C = collections.defaultdict(int)
PROF = [False]
EVAL_ABOVE = [1]  # server: per-layer eval for every multi-token chunk
AB = os.environ.get("AB", "async")  # what REPS alternates: per-layer eval vs "async" (async_eval) or "eval" (none)
ASYNC = [AB == "async"]


def timed(cls, attr, name, ev=False):
    f = getattr(cls, attr)

    def g(self, x, *a, **k):
        if x.shape[1] == 1 or not PROF[0]:
            out = f(self, x, *a, **k)
            if ev and x.shape[1] > EVAL_ABOVE[0]:
                mx.eval(out)
            elif ev and x.shape[1] > 1 and ASYNC[0]:
                mx.async_eval(out)
            return out
        mx.eval(x)
        t0 = time.perf_counter()
        out = f(self, x, *a, **k)
        mx.eval(out)
        T[name] += time.perf_counter() - t0
        C[name] += 1
        return out
    setattr(cls, attr, g)


timed(L2.Attention, "__call__", "attn")
timed(L2.SparseMoE, "__call__", "moe")
timed(L2.DecoderLayer, "__call__", "layer", ev=True)  # server: eval after each layer
files = sorted(glob.glob(".venv/lib/python3.12/site-packages/mlx_vlm/**/*.py", recursive=True))
ids = tok.encode("\n\n".join(open(f).read() for f in files), add_special_tokens=False)
cache = make_cache(lm, 8)
pos = 0


def run(n, last=True):
    global pos
    out = lm(mx.array([ids[pos:pos + n]]), cache=cache, skip_logits=True, return_hidden=last)
    if last:
        h = out.hidden_states[0][:, -1:]
        mx.eval(lm._logits_from_norm(lm.model.norm(h))[0, -1])
    else:
        mx.eval([c.state for c in cache])
    pos += n


REPS = int(os.environ.get("REPS", 0))  # >0: alternating A/B (see AB), median of REPS; depth drifts by ~2*REPS*T
for d in depths:
    while pos < d:
        run(min(1024, d - pos), last=False)
    if REPS:
        base = pos
        for t in Ts:
            res = {True: [], False: []}
            for i in range(REPS * 2 + 2):
                EVAL_ABOVE[0] = 10**9 if i % 2 else 1
                t0 = time.perf_counter()
                run(t)
                if i >= 2:
                    res[bool(i % 2)].append(time.perf_counter() - t0)
            f = lambda v: f"{statistics.median(v)*1e3:6.0f} (min {min(v)*1e3:4.0f})"
            a, b = "per-layer-eval", ("per-layer-async" if AB == "async" else "no-layer-eval")
            print(f"depth {base:6d} T {t:4d}: {a} {f(res[False])}  {b} {f(res[True])} ms", flush=True)
        continue
    for t in Ts:
        run(t)  # warm (kernel compile for this shape)
        for prof in (False, True):
            PROF[0] = prof
            T.clear(); C.clear()
            t0 = time.perf_counter()
            run(t)
            tot = time.perf_counter() - t0
            if prof:
                print(f"depth {pos:6d}  T {t:4d}: total {tot*1e3:6.0f} ms (profiled) | layers {T['layer']*1e3:5.0f} "
                      f"(x{C['layer']}) attn {T['attn']*1e3:5.0f} moe {T['moe']*1e3:5.0f} "
                      f"other-in-layer {(T['layer']-T['attn']-T['moe'])*1e3:5.0f} | outside layers {(tot-T['layer'])*1e3:4.0f}",
                      flush=True)
            else:
                print(f"depth {pos:6d}  T {t:4d}: total {tot*1e3:6.0f} ms (server-like)", flush=True)
        PROF[0] = False
