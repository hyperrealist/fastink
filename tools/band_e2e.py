"""End-to-end check of the fused prefill attention (fastink.band_attn) on the real model:
fp16 prefill like the server, band kernel on vs off (INK_PF_BAND path vs stock/MLX-op path),
final-position logits compared and per-chunk times printed.
usage: PYTHONPATH=. python tools/band_e2e.py [n_tokens=12000] [chunk=1024]"""
import glob, sys, time
import mlx.core as mx
from mlx_vlm.utils import load
from fastink import prefill_attn
from fastink.prefix_cache import make_cache

N = int(sys.argv[1]) if len(sys.argv) > 1 else 12000
CH = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
model, proc = load("models/mlx4")
lm = model.language_model
tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
mx.set_cache_limit(2 << 30)
lm.set_dtype(mx.float16, predicate=lambda d: d == mx.bfloat16)
prefill_attn.install()
Lc = type(lm.model.layers[0])
orig = Lc.__call__


def layer_call(layer, x, *a, **k):
    out = orig(layer, x, *a, **k)
    if x.shape[1] > 1:
        mx.eval(out)
    return out


Lc.__call__ = layer_call
files = sorted(glob.glob(".venv/lib/python3.12/site-packages/mlx_vlm/**/*.py", recursive=True))
ids = tok.encode("\n\n".join(open(f).read() for f in files), add_special_tokens=False)[:N]
sizes, pos = [], 0
while pos < N - 120:  # full chunks, then odd tails: small sliding chunks take the stock path
    sizes.append(min(CH, N - 120 - pos)); pos += sizes[-1]
sizes += [100, 20]


def run(tag, band):
    prefill_attn.BAND = band
    cache = make_cache(lm, 8)
    times, pos = [], 0
    for n in sizes:
        t0 = time.perf_counter()
        out = lm(mx.array([ids[pos:pos + n]]), cache=cache, skip_logits=True, return_hidden=True)
        h = out.hidden_states[0][:, -1:]
        mx.eval(h, [x.state for x in cache])
        times.append(time.perf_counter() - t0)
        pos += n
    logits = lm._logits_from_norm(lm.model.norm(h))[0, -1].astype(mx.float32)
    mx.eval(logits)
    print(f"{tag}: total {sum(times):.2f} s; per chunk " + " ".join(f"{t:.2f}" for t in times), flush=True)
    del cache
    mx.clear_cache()
    return logits


def cmp(a, b, tag):
    pa, pb = mx.softmax(a), mx.softmax(b)
    kl = mx.sum(pa * (mx.log(pa + 1e-12) - mx.log(pb + 1e-12))).item()
    ta, tb = mx.argsort(-a)[:10].tolist(), mx.argsort(-b)[:10].tolist()
    print(f"{tag}: max|dlogit| {mx.max(mx.abs(a - b)).item():.3f}  KL {kl:.6f}  top1 {ta[0] == tb[0]}  "
          f"top10 overlap {len(set(ta) & set(tb))}/10")


run("warm", True)
off = run("stock/MLX-op", False)
on = run("band kernel", True)
off2 = run("stock/MLX-op again", False)
on2 = run("band kernel again", True)
cmp(off, off2, "off vs off (noise floor)")
cmp(on, on2, "on vs on")
cmp(off, on, "off vs on")
