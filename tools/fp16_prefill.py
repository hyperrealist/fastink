"""Prefill speed and accuracy: bf16 activations (stock) vs float16 (M1 has no native bf16 math).
usage: PYTHONPATH=. python tools/fp16_prefill.py [n_tokens] [chunk]
"""
import sys, glob, time
import mlx.core as mx
from mlx_vlm.utils import load
from fastink import prefill_attn
from fastink.prefix_cache import make_cache

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4096
CH = int(sys.argv[2]) if len(sys.argv) > 2 else 1024

model, proc = load("models/mlx4")
lm = model.language_model
tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
mx.set_cache_limit(2 << 30)
prefill_attn.install()
L = type(lm.model.layers[0])
orig = L.__call__


def layer_call(layer, x, *a, **k):
    out = orig(layer, x, *a, **k)
    if x.shape[1] > 1:
        mx.eval(out)
    return out


L.__call__ = layer_call

files = sorted(glob.glob(".venv/lib/python3.12/site-packages/mlx_vlm/**/*.py", recursive=True))
ids = tok.encode("\n\n".join(open(f).read() for f in files), add_special_tokens=False)[:N]


def run(tag):
    cache = make_cache(lm, 8)
    times, pos, h = [], 0, None
    while pos < N:
        c = ids[pos:pos + CH]
        t0 = time.perf_counter()
        out = lm(mx.array([c]), cache=cache, skip_logits=True, return_hidden=True)
        h = out.hidden_states[0][:, -1:]
        mx.eval(h, [x.state for x in cache])
        times.append(time.perf_counter() - t0)
        pos += len(c)
    logits = lm._logits_from_norm(lm.model.norm(h))[0, -1].astype(mx.float32)
    mx.eval(logits)
    t = sum(times[1:]) if len(times) > 1 else times[0]
    n = N - CH if len(times) > 1 else N
    print(f"{tag}: {N} tokens, chunk {CH}: {n / t:.0f} tok/s (excl. first chunk); per chunk "
          + " ".join(f"{x:.2f}" for x in times) + f"; hidden dtype {h.dtype}", flush=True)
    del cache
    mx.clear_cache()
    return logits


run("warm")
ref = run("bf16")
ref2 = run("bf16 again")
lm.set_dtype(mx.float16, predicate=lambda d: d == mx.bfloat16)
lm.model.embed_tokens.scales  # noqa
f16 = run("fp16")
run("fp16 again")


def cmp(a, b, tag):
    pa, pb = mx.softmax(a), mx.softmax(b)
    kl = mx.sum(pa * (mx.log(pa + 1e-12) - mx.log(pb + 1e-12))).item()
    ta, tb = mx.argsort(-a)[:10].tolist(), mx.argsort(-b)[:10].tolist()
    print(f"{tag}: finite {mx.all(mx.isfinite(b)).item()}  max|dlogit| {mx.max(mx.abs(a - b)).item():.3f}  "
          f"KL {kl:.5f}  top1 {ta[0] == tb[0]}  top10 overlap {len(set(ta) & set(tb))}/10")


cmp(ref, ref2, "bf16 vs bf16 (noise floor)")
cmp(ref, f16, "bf16 vs fp16")
