"""Decode global attention (quantized KV, GQA-fused split kernel) vs context length:
sweeps keys_per_split / max_splits / nsg. Times 8 chained calls (one token's global visits).
usage: PYTHONPATH=. python tools/attn_ctx_sweep.py [N1,N2,...] [vb]"""
import sys, time, itertools
import mlx.core as mx
from fastink import kern as K

Ns = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "8192,16384,32768,65536,131072,196608").split(",")]
VB = int(sys.argv[2]) if len(sys.argv) > 2 else 8
KPS = (128, 256, 512, 1024, 2048)


def tm(f, reps=15):
    mx.eval(f())
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); mx.eval(f()); ts.append(time.perf_counter() - t)
    return 1000 * sorted(ts)[reps // 2] / 8


for n in Ns:
    cap = -(-n // 16384) * 16384
    keys = (mx.random.normal((8, cap, 128)) * 0.5).astype(mx.bfloat16)
    vals = mx.random.normal((8, cap, 128)).astype(mx.bfloat16)
    kq, ks, vq, vs = K.quantize_kv(keys, vals, VB)
    del keys, vals
    mx.eval(kq, ks, vq, vs)
    q = mx.random.normal((24 * 128,)) * 0.5; r = mx.random.normal((24 * 16,)) * 0.3
    proj = mx.random.normal((9000,)); rel = (mx.random.normal((16, 1024)) * 0.2).astype(mx.bfloat16)
    pos = mx.array([n - 1], mx.int32)
    floor = 8 * n * (128 + 128 * VB // 8 + 4 + 16) / 380e9 * 1e3  # KV bytes at ~380 GB/s

    def run(kps, ms, nsg):
        def f():
            outs = []
            x = q
            for _ in range(8):
                o = K.attention_split_qg(x, r, proj, rel, kq, vq, ks, vs, pos, cap, n, VB, nsg=nsg,
                                         keys_per_split=kps, max_splits=ms)
                outs.append(o)
                x = q + o[:1].astype(mx.float32) * 0  # serialize like consecutive visits
            return outs
        return tm(f)

    base = run(512, 128, 4)
    res = []
    for kps, ms, nsg in itertools.product(KPS, (64, 128, 256), (2, 4)):
        ns = max(1, min(ms, -(-n // kps)))
        if ms > 128 and -(-n // kps) <= 128:
            continue  # cap not binding: same config as ms=128
        try:
            res.append((run(kps, ms, nsg), kps, ms, nsg, ns))
        except Exception as e:  # noqa: BLE001
            print("  fail", kps, ms, nsg, e)
    res.sort()
    print(f"n {n:6d}: current (kps 512, max 128, nsg 4) {base:.3f} ms/visit | bw floor {floor:.3f} | best:", flush=True)
    for t, kps, ms, nsg, ns in res[:5]:
        print(f"     {t:.3f} ms  kps {kps:4d} max_splits {ms:3d} nsg {nsg} -> {ns} splits", flush=True)
    del kq, ks, vq, vs
    mx.clear_cache()
