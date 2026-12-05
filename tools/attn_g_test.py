"""ink_attn_split_g vs ink_attn_split: exactness and speed on random bf16 caches."""
import time
import mlx.core as mx
from fastink import kern as K

mx.random.seed(0)
for glob, cap, pos in ((False, 1024, 700), (False, 1024, 5000), (True, 8192, 6000)):
    q = mx.random.normal((24 * 128,)) * 2
    r = mx.random.normal((24 * 16,))
    proj = mx.random.normal((9000,))
    rel = (mx.random.normal((16, 1024)) * 0.1).astype(mx.bfloat16)
    kc = mx.random.normal((8, cap, 128)).astype(mx.bfloat16)
    vc = mx.random.normal((8, cap, 128)).astype(mx.bfloat16)
    pv = mx.array([pos], mx.int32)
    n = pos + 1 if glob else min(pos + 1, 1024)
    for kps in (128, 256):
        a = K.attention_split(q, r, proj, rel, kc, vc, pv, glob, cap, n, keys_per_split=kps)
        b = K.attention_split_g(q, r, proj, rel, kc, vc, pv, glob, cap, n, keys_per_split=kps)
        mx.eval(a, b)
        diff = mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item()
        ts = {}
        for name, f in (("old", K.attention_split), ("gqa", K.attention_split_g)):
            best = 1e9
            for _ in range(5):
                t0 = time.perf_counter()
                mx.eval([f(q, r, proj, rel, kc, vc, pv, glob, cap, n, keys_per_split=kps) for _ in range(40)])
                best = min(best, (time.perf_counter() - t0) / 40)
            ts[name] = best * 1e6
        print(f"{'global' if glob else 'sliding'} n={n} kps={kps}: max|diff| {diff:g} | old {ts['old']:.1f} us, gqa {ts['gqa']:.1f} us")
