"""Cost of an mlx-vlm multi-token verify forward (T tokens) vs. one engine decode step."""
import os, sys, time
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000"); os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100000")
import mlx.core as mx
from mlx_vlm.utils import load
from fastink.engine import Engine
from fastink import prefill_attn

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
model, proc = load("models/mlx4"); lm = model.language_model
prefill_attn.install()
L = type(lm.model.layers[0]); _orig = L.__call__
def _lc(layer, x, *a, **k):  # same as the server: commit per layer during prefill (T > 16)
    out = _orig(layer, x, *a, **k)
    if x.shape[1] > 16:
        mx.eval(out)
    return out
L.__call__ = _lc
mx.set_cache_limit(2 << 30)
eng = Engine(lm, max_ctx=N + 64)
ids = (list(range(1000, 1000 + 997)) * 20)[:N]
cache = prefill_attn.make_cache(lm, eng.vb)
for a in range(0, N, 1024):
    lm(mx.array([ids[a:a + 1024]]), cache=cache, skip_logits=True); mx.eval([c.state for c in cache])
print("prefilled", N, type(cache[0][0]).__name__, [type(c[0]).__name__ for c in cache[:6]], flush=True)
from mlx_vlm.speculative.cache_state import rollback_speculative_cache
for T in (1, 2, 4, 6, 8, 9):
    toks = mx.array([ids[:T]])
    ts = []
    for r in range(6):
        t = time.perf_counter()
        out = lm(toks, cache=cache, return_hidden=True, skip_logits=True, speculative_verify=True)
        h = out.hidden_states[-1]
        lg = lm._logits_from_norm(lm.model.norm(h))
        mx.eval(lg.argmax(-1))
        ts.append(time.perf_counter() - t)
        rollback_speculative_cache(cache, out.gdn_states, 0, T)
        mx.eval([c.state for c in cache])
    print(f"verify T={T}: {1e3*min(ts[1:]):.1f} ms  (offset after rollback {cache[0][0].offset})", flush=True)
eng.load_cache(cache, reserve=64)
cur = mx.array([5], mx.int32)
for _ in range(5): mx.eval(eng.step(cur))
t = time.perf_counter()
for _ in range(20): mx.eval(eng.step(cur))
print(f"engine step: {1e3*(time.perf_counter()-t)/20:.1f} ms")
