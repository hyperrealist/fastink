"""fastink.band_attn vs references on random data (no model): sliding layers vs stock mask + SDPA,
global layers (k8v8 cache) vs the MLX-op blocked path. Errors should be ~1 fp16 ulp of the output
(1.95e-3 for outputs of magnitude 2-4); fails above 2 ulp.
usage: PYTHONPATH=. python tools/band_attn_test.py [bench]     (exit status 1 on failure)"""
import sys, time
import mlx.core as mx
import fastink.prefill_attn as PA
from fastink.prefill_attn import QSinkCache
from fastink import band_attn as BA
from mlx_vlm.models.inkling.language import banded_additive_mask
H, KV, Dh, RE = 24, 8, 128, 1024
bench = "bench" in sys.argv
def tm(f, n=5):
    mx.eval(f()); ts = []
    for _ in range(n):
        t0 = time.perf_counter(); mx.eval(f()); ts.append(time.perf_counter() - t0)
    return min(ts) * 1e3
TOL = 3.91e-3  # 2 fp16 ulp at |x| in [2, 4)
failures = 0
def err(a, b):
    global failures
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    d = mx.abs(a - b).max().item()
    failures += not d <= TOL  # also catches NaN
    return f"max abs {d:.2e}{'  FAIL' if not d <= TOL else ''} (|ref| max {mx.abs(b).max().item():.2f})"
mx.random.seed(0)
def inputs(L):
    q = (mx.random.normal((1, H, L, Dh)) * 1.5).astype(mx.float16)
    r = mx.random.normal((1, L, H, 16)).astype(mx.float16)
    proj = (mx.random.normal((16, RE)) * 0.5).astype(mx.float16)
    sinks = (mx.random.normal((1, L, H)) * 2 + 1).astype(mx.float16)
    return q, r, proj, sinks
# sliding
for L, size in [(1024, 2047), (1024, 1024), (37, 1060), (300, 300), (5, 1028)]:
    q, r, proj, sinks = inputs(L)
    k = mx.random.normal((1, KV, size, Dh)).astype(mx.float16)
    v = mx.random.normal((1, KV, size, Dh)).astype(mx.float16)
    def stock():
        mask = banded_additive_mask(r, proj, size - L, size, 1024, RE, shape_ref=k)
        mask = mx.concatenate([mask, sinks.transpose(0, 2, 1)[..., None]], axis=-1)
        kk = mx.concatenate([k, mx.zeros((1, KV, 1, Dh), k.dtype)], axis=2)
        vv = mx.concatenate([v, mx.zeros((1, KV, 1, Dh), v.dtype)], axis=2)
        o = mx.fast.scaled_dot_product_attention(q, kk, vv, scale=Dh ** -0.5, mask=mask)
        return o.transpose(0, 2, 1, 3).reshape(1, L, -1)
    new = lambda ns=None: BA.band_attention(q, r, proj, sinks, k[0], v[0], size, Dh ** -0.5, sliding=1024, ns=ns)
    line = f"sliding L={L} size={size}: {err(new(), stock())}  ns=3: {err(new(3), stock())}"
    if bench:
        line += f"   stock {tm(stock):.2f} ms  band {tm(new):.2f} ms"
    print(line)
# global with k8v8 cache
for S, L in [(3000, 1000), (9000, 1024), (12000, 37), (40000, 1024)] + ([(131072, 1024)] if bench else []):
    q, r, proj, sinks = inputs(L)
    c = QSinkCache(8)
    for a in range(0, S, 4096):
        n = min(4096, S - a)
        c.append((mx.random.normal((8, n, Dh)) * 2).astype(mx.bfloat16), mx.random.normal((8, n, Dh)).astype(mx.bfloat16))
    mx.eval(c.state)
    old = lambda: PA._blocked_attention(q, c.keys, c.values, S, KV, r, proj, sinks, RE, Dh ** -0.5).transpose(0, 2, 1, 3).reshape(1, L, -1)
    new = lambda ns=None: BA.band_attention(q, r, proj, sinks, c.kq, c.vq, S, Dh ** -0.5, ks=c.ks, vs=c.vs, ns=ns)
    line = f"global S={S} L={L}: {err(new(), old())}  ns=1: {err(new(1), old())}"
    if bench:
        line += f"   old {tm(old, 2):.1f} ms  band {tm(new, 3):.1f} ms"
    print(line)
print("PASS" if not failures else f"FAIL: {failures} comparison(s) above {TOL}")
sys.exit(1 if failures else 0)
