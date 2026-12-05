"""Compare stock vs blocked prefill attention: final logits, time, peak memory.
usage: pf_test.py N_TOKENS MODES(stock,blocked) [CHUNK]"""
import os, sys, time
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100000")
sys.path.insert(0, ".")
import mlx.core as mx
from mlx_vlm.utils import load
from fastink import prefill_attn

N = int(sys.argv[1]); modes = sys.argv[2].split(","); CH = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
model, proc = load("models/mlx4")
lm = model.language_model
tok = proc.tokenizer
mx.set_cache_limit(2 << 30)
Lc = type(lm.model.layers[0]); orig = Lc.__call__
def layer_call(layer, x, *a, **k):
    out = orig(layer, x, *a, **k)
    if x.shape[1] > 1: mx.eval(out)
    return out
Lc.__call__ = layer_call

base = open(".venv/lib/python3.12/site-packages/mlx_vlm/models/inkling2/language.py").read()
ids = tok.encode(base)
while len(ids) < N: ids = ids + ids
ids = ids[:N]
res = {}
for mode in modes:
    (prefill_attn.install if mode == "blocked" else prefill_attn.uninstall)()
    cache = lm.make_cache(); mx.clear_cache(); mx.reset_peak_memory()
    t = time.time(); pos = 0
    while pos < N:
        ch = ids[pos:pos + CH]; last = pos + len(ch) == N
        out = lm(mx.array([ch]), cache=cache, skip_logits=True, return_hidden=last)
        if last:
            h = out.hidden_states[0][:, -1:]
            lg = lm._logits_from_norm(lm.model.norm(h))[0, -1].astype(mx.float32); mx.eval(lg)
        else:
            mx.eval([c.state for c in cache])
        pos += len(ch)
    dt = time.time() - t
    print(f"{mode:8s} N={N} chunk={CH}: {dt:6.1f}s {N/dt:6.1f} tok/s peak {mx.get_peak_memory()/1e9:.2f} GB", flush=True)
    res[mode] = lg
    del cache, out; mx.clear_cache()
if len(res) == 2:
    a, b = res["stock"], res["blocked"]
    print("max|dlogit|", mx.abs(a - b).max().item(), "top1", mx.argmax(a).item(), mx.argmax(b).item(),
          "top5 overlap", len(set(mx.argsort(-a)[:5].tolist()) & set(mx.argsort(-b)[:5].tolist())))
