"""Per-kernel decode profile, GPU time only.

Records every custom kernel call of one real engine step (kernel source, inputs, launch shape),
then replays the calls in order on the GPU as a dependent chain, like the real step. Each replayed
kernel gets an extra input, the previous call's output, so the GPU runs them one after another.
The inputs are the recorded arrays, so routing (which experts are read) stays real even when other
calls are left out.

Timing: a spinner kernel is committed first and keeps the GPU busy while the CPU encodes the replay
into a second command buffer; elapsed minus spinner = GPU time. (Timing a chain with mx.eval alone
includes CPU encoding, ~5 us per kernel, and MLX's default command-buffer splits, ~150 us each.)

Per group, "cost" = full replay - replay without that group (what removing it would save,
launches included), "alone" = replay of only that group. Costs under ~0.4 ms are noise (they can
be negative); "alone" is the stable number for small groups. KV contents don't affect timing, so
depth is faked by setting eng.pos (no prefill needed).

usage: PYTHONPATH=. python tools/profile_decode.py [depth,depth,...]   (~1 min per depth)
"""
import collections
import os
import sys
import time

os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")  # same as the server
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100000")
import mlx.core as mx  # noqa: E402
from mlx_vlm.utils import load  # noqa: E402

from fastink import kern as K  # noqa: E402
from fastink.engine import Engine  # noqa: E402

SPIN_ITERS = 1_500_000  # ~45 ms on M1 Max: longer than encoding a step's ~600 kernels
_spin_k = mx.fast.metal_kernel(name="prof_spin", input_names=["x"], output_names=["out"], source=r"""
    float a = x[0], b = 1.0001f;
    for (int i = 0; i < ITERS; ++i) { a = fma(a, b, 1e-7f); }
    out[0] = a * 1e-30f;
""")


def spin():
    return _spin_k(inputs=[mx.zeros((1,))], template=[("ITERS", SPIN_ITERS)], grid=(1, 1, 1),
                   threadgroup=(1, 1, 1), output_shapes=[(1,)], output_dtypes=[mx.float32])[0]


def gpu_ms(build, reps=5):
    """Median GPU ms of the work build(dep) creates; dep: (1,) float32 the work must wait for."""
    mx.eval(build(mx.zeros((1,))))
    def once(with_work):
        t = time.perf_counter()
        s = spin()
        mx.async_eval(s)
        mx.eval(build(s * 0) if with_work else s * 0)
        return time.perf_counter() - t
    base = sorted(once(False) for _ in range(reps))[reps // 2]
    return 1e3 * (sorted(once(True) for _ in range(reps))[reps // 2] - base)


_dep_kernels = {}


def dep_kernel(name, inputs, outputs, source):
    """The kernel with one more input, dep_in, read only by a thread that doesn't exist."""
    if name not in _dep_kernels:
        src = "if (thread_position_in_grid.x == 0xffffffffu && dep_in[0] == 0) return;\n" + source
        _dep_kernels[name] = mx.fast.metal_kernel(name=name + "_prof", input_names=list(inputs) + ["dep_in"],
                                                  output_names=outputs, source=src, header=K.HEADER)
    return _dep_kernels[name]


def record(eng, depth):
    eng.pos = depth
    tok = mx.array([1000], mx.int32)
    calls = []
    orig = K.kernel

    def rec_kernel(name, inputs, outputs, source):
        f = orig(name, inputs, outputs, source)

        def g(**kw):
            calls.append((name, inputs, outputs, source, kw))
            return f(**kw)
        return g
    K.kernel = rec_kernel
    try:
        mx.eval(eng.step(tok))
    finally:
        K.kernel = orig
    mx.eval([c[4]["inputs"] for c in calls])
    return calls


def group_of(name, kw):
    t = dict(kw.get("template", []))
    if name in ("ink_qmv_h", "ink_qmv"):
        return {1: "o_proj", 2: "lm_head"}.get(t.get("EPI", 0), "qkv_proj")
    if name.startswith(("ink_gu", "ink_dn")):
        return name.replace("_h16", "")
    if name.startswith("ink_attn"):
        return "attention (global)" if t.get("CAP", 0) > 1024 or "qg" in name else name.replace("ink_", "")
    return name.replace("ink_", "")


def weight_bytes(name, kw):
    ins = kw["inputs"]
    if name.startswith(("ink_gu", "ink_dn")):  # only the 8 selected experts are read
        return sum(a.nbytes for a in ins if a.ndim >= 2 and a.shape[0] == 128) * 8 // 128
    if name in ("ink_qmv_h", "ink_qmv"):
        return sum(a.nbytes for a in ins[1:4])
    return None


def replay(calls, keep):
    def build(dep):
        for name, inputs, outputs, source, kw in calls:
            if keep(name, kw):
                k = dep_kernel(name, inputs, outputs, source)
                kw2 = dict(kw)
                kw2["inputs"] = list(kw["inputs"]) + [dep]
                dep = k(**kw2)[0]
        return dep
    return build


def step_gpu_ms(eng, depth):
    tok = mx.array([1000], mx.int32)

    def build(dep):
        eng.pos = depth
        return eng.next_token(tok + (dep * 0).astype(mx.int32))
    return gpu_ms(build)


def profile(eng, depth):
    eng.reset(need=depth + 64)
    calls = record(eng, depth)
    real = step_gpu_ms(eng, depth)
    full = gpu_ms(replay(calls, lambda n, kw: True))
    groups = collections.defaultdict(list)
    for name, _, _, _, kw in calls:
        groups[group_of(name, kw)].append((name, kw))
    print(f"\n=== depth {depth}: real step {real:.2f} ms GPU ({1e3 / real:.1f} tok/s); replay of its "
          f"{len(calls)} kernels {full:.2f} ms; empty launches ~1.7 us each")
    print(f"{'group':26s} {'calls':>5s} {'cost ms':>8s} {'alone ms':>9s} {'us/call':>8s} {'MB':>7s} {'GB/s':>6s}")
    rows = []
    for g, members in groups.items():
        without = gpu_ms(replay(calls, lambda n, kw, g=g: group_of(n, kw) != g))
        alone = gpu_ms(replay(calls, lambda n, kw, g=g: group_of(n, kw) == g))
        by = [weight_bytes(n, kw) for n, kw in members]
        mb = sum(by) / 1e6 if all(b is not None for b in by) else None
        rows.append((full - without, g, len(members), alone, mb))
    for cost, g, n, alone, mb in sorted(rows, reverse=True):
        bw = f"{mb / alone:6.0f}" if mb else "     -"
        mbs = f"{mb:7.1f}" if mb else "      -"
        print(f"{g:26s} {n:5d} {cost:8.2f} {alone:9.2f} {1e3 * alone / n:8.1f} {mbs} {bw}")
    print(f"{'sum of costs':26s} {'':5s} {sum(r[0] for r in rows):8.2f}")


if __name__ == "__main__":
    depths = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "1000,32000").split(",")]
    model, _ = load("models/mlx4")
    eng = Engine(model.language_model, max_ctx=max(depths) + 128)
    for d in depths:
        profile(eng, d)
