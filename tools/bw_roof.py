"""Attainable read bandwidth for the expert-call pattern: chained launches each streaming a
fresh 24 MB then 12 MB buffer (like gate/up then down), with a trivial sum kernel."""
import time
import mlx.core as mx

SRC = r"""
    uint tid = thread_position_in_grid.x, nthr = threads_per_grid.x;
    const device uint4* p = (const device uint4*)w;
    uint4 a = uint4(0);
    for (uint i = tid; i < N; i += nthr) a ^= p[i];
    if ((a.x ^ a.y ^ a.z ^ a.w) == 0x12345678u) out[0] = float(dep[0]);
    else if (tid == 0) out[0] = dep[0];
"""
k = mx.fast.metal_kernel(name="roof", input_names=["w", "dep"], output_names=["out"], source=SRC)
for mb_a, mb_b in ((24, 12), (48, 24), (96, 48)):
    nbuf = max(8, 1800 // (mb_a + mb_b))
    bufs = [(mx.random.randint(0, 2**31, (mb_a << 18,), dtype=mx.uint32),
             mx.random.randint(0, 2**31, (mb_b << 18,), dtype=mx.uint32)) for _ in range(nbuf)]
    mx.eval(bufs)
    for tg, ntg in ((256, 1024), (256, 4096), (1024, 1024)):
        best = 1e9
        for _ in range(5):
            dep = mx.zeros((1,))
            t0 = time.perf_counter()
            for a, b in bufs:
                for w in (a, b):
                    dep = k(inputs=[w, dep], template=[("N", w.size // 4)], grid=(tg * ntg, 1, 1),
                            threadgroup=(tg, 1, 1), output_shapes=[(1,)], output_dtypes=[mx.float32])[0]
            mx.eval(dep)
            best = min(best, time.perf_counter() - t0)
        tot = nbuf * (mb_a + mb_b) * 2**20
        print(f"{mb_a}+{mb_b} MB per pair, tg {tg} x {ntg}: {tot / best / 1e9:.0f} GB/s "
              f"({1e6 * best / (2 * nbuf):.1f} us/launch)")
    del bufs
