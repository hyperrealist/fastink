import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mlx.core as mx
from fastink import kern as K
def tm(f, n=10):
    mx.eval(f()); ts = []
    for _ in range(n):
        t = time.perf_counter(); mx.eval(f()); ts.append(time.perf_counter() - t)
    return 1000 * sorted(ts)[n // 2]
for n in (32768, 131072):
    cap = n
    q = mx.random.normal((24 * 128,)) * 0.5; r = mx.random.normal((24 * 16,)) * 0.3
    proj = mx.random.normal((9000,)); rel = (mx.random.normal((16, 1024)) * 0.2).astype(mx.bfloat16)
    keys = (mx.random.normal((8, n, 128)) * 0.5).astype(mx.bfloat16); vals = mx.random.normal((8, n, 128)).astype(mx.bfloat16)
    pos = mx.array([n - 1], mx.int32)
    res = {"bf16": [lambda kps: K.attention_split(q, r, proj, rel, keys, vals, pos, True, cap, n, keys_per_split=kps)]}
    for vb in (8, 4):
        kq, ks, vq, vs = K.quantize_kv(keys, vals, vb); mx.eval(kq, ks, vq, vs)
        res[f"q{vb}"] = [lambda kps, kq=kq, ks=ks, vq=vq, vs=vs, vb=vb: K.attention_split_q(q, r, proj, rel, kq, vq, ks, vs, pos, cap, n, vb, keys_per_split=kps)]
        res[f"qg{vb}"] = [lambda kps, kq=kq, ks=ks, vq=vq, vs=vs, vb=vb: K.attention_split_qg(q, r, proj, rel, kq, vq, ks, vs, pos, cap, n, vb, keys_per_split=kps)]
    ref = res["bf16"][0](256).astype(mx.float32)
    print(f"n={n}")
    for name, (f,) in res.items():
        out = f(256).astype(mx.float32)
        err = mx.abs(out - ref).max().item()
        best = min((tm(lambda: [f(kps) for _ in range(8)]), kps) for kps in (256, 512, 1024, 2048))
        print(f"  {name:5s} 8 visits: {best[0]:6.2f} ms (kps {best[1]})  max|d| vs bf16 {err:.4f}")
