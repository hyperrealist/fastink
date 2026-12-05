"""GPU cost of a chain of dependent (empty-ish) kernel launches, vs threadgroup count."""
import time
import mlx.core as mx
SRC = r"""
    uint tid = thread_position_in_grid.x;
    if (tid == 0) out[0] = dep[0] + 1.f;
"""
k = mx.fast.metal_kernel(name="tiny", input_names=["dep"], output_names=["out"], source=SRC)
for ntg in (1, 32, 256, 1024):
    for n in (437,):
        best = 1e9
        for _ in range(10):
            dep = mx.zeros((1,))
            t0 = time.perf_counter()
            for _ in range(n):
                dep = k(inputs=[dep], grid=(256 * ntg, 1, 1), threadgroup=(256, 1, 1),
                        output_shapes=[(1,)], output_dtypes=[mx.float32])[0]
            tb = time.perf_counter()
            mx.eval(dep)
            best = min(best, time.perf_counter() - t0)
        print(f"{n} chained launches x {ntg} threadgroups: {1e3 * best:.2f} ms total "
              f"({1e6 * best / n:.1f} us/launch; graph build {1e3 * (tb - t0):.2f} ms)")
# independent launches (no data dependency -> no barriers needed)
for ntg in (1, 256):
    best = 1e9
    for _ in range(10):
        deps = [mx.zeros((1,)) for _ in range(437)]
        mx.eval(deps)
        t0 = time.perf_counter()
        outs = [k(inputs=[d], grid=(256 * ntg, 1, 1), threadgroup=(256, 1, 1),
                  output_shapes=[(1,)], output_dtypes=[mx.float32])[0] for d in deps]
        mx.eval(outs)
        best = min(best, time.perf_counter() - t0)
    print(f"437 independent launches x {ntg} TGs: {1e3 * best:.2f} ms ({1e6 * best / 437:.1f} us/launch)")
