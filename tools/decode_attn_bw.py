"""Decode global attention (k8v8) memory bandwidth: the kernel in use (ink_attn_split_qg8) against
the previous one (ink_attn_split_qg, still used for k8v4) and a plain read of the same bytes.
Same split shapes as engine.py. Each kernel's output is compared with the previous kernel's.
GB/s counts K + V + their scales once per visit: n * 2208 bytes.

usage: PYTHONPATH=. python tools/decode_attn_bw.py [N1,N2,...]   (~1 min; no model needed)"""
import sys
import time

import mlx.core as mx

from fastink import kern as K
from fastink.prefill_attn import kv_cap

Ns = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "4096,16384,32768,65536,98304,131072").split(",")]


def shape(n):  # as engine.py
    return (256, 4) if n <= 12288 else (max(128, -(-n // 128)), 2)


def old(q, r, proj, rel, kq, vq, ks, vs, pos, cap, n):
    kps, nsg = shape(n)
    ns = max(1, min(128, -(-n // kps)))
    k1 = K.kernel("ink_attn_split_qg", ["q", "r", "rel_proj", "kc", "vc", "ks", "vs", "posv"], ["part"],
                  K.ATTN_SPLIT_QG_SRC)
    part = k1(inputs=[q, r, rel, kq, vq, ks, vs, pos], template=[("CAP", cap), ("NSG", nsg), ("VB", 8)],
              grid=(ns * nsg * 32, 8, 1), threadgroup=(nsg * 32, 1, 1),
              output_shapes=[(24 * ns * 132,)], output_dtypes=[mx.float32])[0]
    k2 = K.kernel("ink_attn_comb", ["part", "proj"], ["out"], K.ATTN_COMBINE_SRC)
    return k2(inputs=[part, proj], template=[("NS", ns), ("SINK_OFF", 6528), ("GATE_OFF", 3456)],
              grid=(24 * 128, 1, 1), threadgroup=(128, 1, 1), output_shapes=[(24 * 128,)],
              output_dtypes=[mx.bfloat16])[0]


def new(q, r, proj, rel, kq, vq, ks, vs, pos, cap, n):
    kps, nsg = shape(n)
    return K.attention_split_qg(q, r, proj, rel, kq, vq, ks, vs, pos, cap, n, 8, nsg=nsg, keys_per_split=kps)


READ_SRC = r"""
    uint tid = thread_position_in_grid.x, nt = threads_per_grid.x;
    int kvh = threadgroup_position_in_grid.y;
    int n = posv[0] + 1;
    const device uint4* kb = (const device uint4*)(kc + (size_t)kvh * CAP * 128);
    const device uint4* vb = (const device uint4*)(vc + (size_t)kvh * CAP * 128);
    uint4 a = 0;
    for (uint i = tid; i < (uint)n * 8; i += nt) { a ^= kb[i]; a ^= vb[i]; }
    const device uint4* sb = (const device uint4*)(ks + (size_t)kvh * CAP);
    for (uint i = tid; i < (uint)n / 4; i += nt) a ^= sb[i];
    const device uint4* wb = (const device uint4*)(vs + (size_t)kvh * CAP * 4);
    for (uint i = tid; i < (uint)n; i += nt) a ^= wb[i];
    if ((a.x ^ a.y ^ a.z ^ a.w) == 0x12345678u) out[0] = 1.f;
"""


def read(q, r, proj, rel, kq, vq, ks, vs, pos, cap, n):
    k = K.kernel("ink_read_kv", ["kc", "vc", "ks", "vs", "posv"], ["out"], READ_SRC)
    return k(inputs=[kq, vq, ks, vs, pos], template=[("CAP", cap)], grid=(256 * 64, 8, 1), threadgroup=(256, 1, 1),
             output_shapes=[(4,)], output_dtypes=[mx.float32])[0]


def tm(f, reps=15, chain=8):
    mx.eval(f())
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        mx.eval([f() for _ in range(chain)])
        ts.append(time.perf_counter() - t)
    return 1000 * sorted(ts)[reps // 2] / chain


print("ms per visit (GB/s); max|d| = largest difference from the previous kernel's output")
for n in Ns:
    cap = kv_cap(n + 1)
    keys = (mx.random.normal((8, cap, 128)) * 0.5).astype(mx.bfloat16)
    vals = mx.random.normal((8, cap, 128)).astype(mx.bfloat16)
    kq, ks, vq, vs = K.quantize_kv(keys, vals, 8)
    del keys, vals
    mx.eval(kq, ks, vq, vs)
    q = mx.random.normal((24 * 128,)) * 0.5
    r = mx.random.normal((24 * 16,)) * 0.3
    proj = mx.random.normal((9000,))
    rel = (mx.random.normal((16, 1024)) * 0.2).astype(mx.bfloat16)
    args = (q, r, proj, rel, kq, vq, ks, vs, mx.array([n - 1], mx.int32), cap, n)
    mb = n * 2208 / 1e6
    ref = old(*args).astype(mx.float32)
    d = mx.abs(new(*args).astype(mx.float32) - ref).max().item()
    t = {name: tm(lambda f=f: f(*args)) for name, f in (("old", old), ("new", new), ("read", read))}
    print(f"n={n:6d} {mb:5.0f} MB  old {t['old']:.3f} ms ({mb / t['old']:3.0f})  "
          f"new {t['new']:.3f} ms ({mb / t['new']:3.0f})  plain read {t['read']:.3f} ms ({mb / t['read']:3.0f})  "
          f"new/old {t['new'] / t['old']:.2f}  max|d| {d:.1e}", flush=True)
    del kq, ks, vq, vs
