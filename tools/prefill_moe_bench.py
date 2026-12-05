"""Prefill experts micro-bench: one layer's gather_qmm calls (real weights, realistic routing)
vs dense ceilings. usage: PYTHONPATH=. python tools/prefill_moe_bench.py [T]"""
import sys, time
import mlx.core as mx
from mlx_vlm.utils import load

T = int(sys.argv[1]) if len(sys.argv) > 1 else 1024


def bench(f, reps=10):
    mx.eval(f())
    best = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        outs = [f() for _ in range(reps)]
        mx.eval(outs)
        best = min(best, (time.perf_counter() - t0) / reps)
    return best * 1e3


model, _ = load("models/mlx4")
lm = model.language_model
lm.set_dtype(mx.float16, predicate=lambda d: d == mx.bfloat16)
layer = lm.model.layers[1]
moe = layer.mlp
sm = moe.switch_mlp
print("modes", sm.gate_proj.mode, sm.down_proj.mode, "gs", sm.gate_proj.group_size, "w", sm.gate_proj.weight.shape, sm.gate_proj.weight.dtype)
D, I, E, K = 2304, 1152, 128, 8
x = (mx.random.normal((1, T, D)) * 0.5).astype(mx.float16)
inds, w = __import__("mlx_vlm.models.inkling2.language", fromlist=["_route"])._route(
    x, moe.gate_weight, moe.e_score_correction_bias, moe.top_k, moe.route_scale)
mx.eval(inds)
cnt = mx.bincount(inds.reshape(-1), length=E) if hasattr(mx, "bincount") else None
flat = inds.reshape(-1)
order = mx.argsort(flat)
xs = x.reshape(T, 1, D)[order // K]
idx = flat[order]
mx.eval(xs, idx)
fl = 2 * T * K * D * I
for name, p, inp in (("up", sm.up_proj, xs), ("gate", sm.gate_proj, xs)):
    ms = bench(lambda: p(inp, idx, sorted_indices=True))
    print(f"{name:5s} gather_qmm {ms:6.2f} ms  {fl / ms / 1e9:5.2f} TFLOP/s")
h = mx.random.normal((T * K, 1, I)).astype(mx.float16) * 0.1
ms = bench(lambda: sm.down_proj(h, idx, sorted_indices=True))
print(f"down  gather_qmm {ms:6.2f} ms  {fl / ms / 1e9:5.2f} TFLOP/s")
ms = bench(lambda: sm(x.reshape(1, T, D), inds))
print(f"SwitchGLU total  {ms:6.2f} ms  {3 * fl / ms / 1e9:5.2f} TFLOP/s")
# ceilings: dense fp16 matmul and dense quantized matmul of the same FLOPs
a = mx.random.normal((T * K, D)).astype(mx.float16)
b = mx.random.normal((I, D)).astype(mx.float16)
ms = bench(lambda: a @ b.T)
print(f"dense fp16 matmul {T*K}x{D}x{I} {ms:6.2f} ms  {fl / ms / 1e9:5.2f} TFLOP/s")
wq, sq, bq = mx.quantize(b, group_size=64, bits=4)
ms = bench(lambda: mx.quantized_matmul(a, wq, sq, bq, transpose=True, group_size=64, bits=4))
print(f"dense affine q4 qmm           {ms:6.2f} ms  {fl / ms / 1e9:5.2f} TFLOP/s")
# where does gather_qmm lose: nvfp4 dequant vs gather/sorting overhead
bE = mx.random.normal((E, I, D)).astype(mx.float16) * 0.02
for mode, gs, bits in (("affine", 64, 4), ("affine", 32, 4), ("mxfp4", 32, 4), ("nvfp4", 16, 4)):
    q = mx.quantize(bE, group_size=gs, bits=bits, mode=mode)
    wq, sq = q[0], q[1]
    bq = q[2] if mode == "affine" else None
    ms = bench(lambda: mx.gather_qmm(xs, wq, sq, bq, rhs_indices=idx, transpose=True, group_size=gs, bits=bits,
                                     mode=mode, sorted_indices=True))
    q1 = mx.quantize(b, group_size=gs, bits=bits, mode=mode)
    ms2 = bench(lambda: mx.quantized_matmul(a, q1[0], q1[1], q1[2] if mode == "affine" else None, transpose=True,
                                            group_size=gs, bits=bits, mode=mode))
    print(f"{mode:6s} gs{gs:2d}: gather_qmm {ms:5.2f} ms ({fl / ms / 1e9:4.2f} TF/s) | dense qmm {ms2:5.2f} ms ({fl / ms2 / 1e9:4.2f} TF/s)")
bins = mx.zeros((E,), mx.int32).at[idx].add(1)
print("routes per expert: min", bins.min().item(), "max", bins.max().item(), "mean", T * K / E)
# blocked layout: each expert's routes padded to a multiple of BM, one rhs index per block
import numpy as np
cnt = np.bincount(np.array(idx), minlength=E)
for BM in (16, 32, 64, 128):
    nb = (cnt + BM - 1) // BM
    starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    src = np.zeros((nb.sum() * BM,), np.int32); valid = np.zeros_like(src)
    bexp = np.repeat(np.arange(E), nb).astype(np.int32)
    o = 0
    for e in range(E):
        src[o:o + cnt[e]] = starts[e] + np.arange(cnt[e]); valid[o:o + cnt[e]] = 1; o += nb[e] * BM
    xb = xs.reshape(T * K, D)[mx.array(src)].reshape(-1, BM, D)
    be = mx.array(bexp)
    mx.eval(xb)
    p = sm.up_proj
    ms = bench(lambda: p(xb[:, None] if False else xb, be))
    ref = p(xs, idx, sorted_indices=True).reshape(T * K, I)
    got = ms and p(xb, be).reshape(-1, I)[mx.array(np.nonzero(valid)[0])]
    d = mx.max(mx.abs(ref - got)).item()
    print(f"blocked BM{BM:3d}: {nb.sum():4d} blocks, pad {100 * (nb.sum() * BM / (T * K) - 1):4.0f}%  {ms:5.2f} ms "
          f"({fl / ms / 1e9:4.2f} useful TF/s)  max|diff| vs gather {d:g}")
