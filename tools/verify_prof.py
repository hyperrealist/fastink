"""Speculative-decoding verify pass: what Engine.verify(T) costs next to Engine.step, at the end of a
prefilled Claude Code-like prompt and at deeper synthetic positions (eng.pos moved forward over a grown
cache: attention reads that many keys; their values are stale but the cost is the same).

  1. per T: GPU ms (tools.profile_decode.gpu_ms), CPU graph-build ms, synced wall ms (build + eval);
  2. with `groups`: GPU ms per kernel group, each group's recorded calls replayed alone as a dependent
     chain (profile_decode's method, extended to every mx.fast.metal_kernel call).

usage: PYTHONPATH=. python tools/verify_prof.py [Ts=1,2,3,4,5,6,8] [extra positions=16384,65536] [groups]
       (env PROMPT=edit_tool; TEFF=1,4 adds T=8 passes masked to those rows, as the dynamic-K loop runs them)"""
import os, sys, time, collections
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100000")
import mlx.core as mx
from fastink import kern as K, kern_t as KT
from tools.profile_decode import gpu_ms
from tools.cc_prompts import prefilled_engine

TS = [int(t) for t in (sys.argv[1] if len(sys.argv) > 1 else "1,2,3,4,5,6,8").split(",")]
extra = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 and sys.argv[2] else []
GROUPS = "groups" in sys.argv[3:]
TEFF = [int(t) for t in os.environ.get("TEFF", "").split(",") if t]
lm, tok, eng, ids = prefilled_engine(os.environ.get("PROMPT", "edit_tool"), max_ctx=max([8192] + [p + 64 for p in extra]))
feed = [ids[-1]]  # realistic rows: the greedy continuation
for i in range(8):
    feed.append(int(mx.argmax(eng.step(mx.array([feed[-1]], mx.int32))).item()))
print(f"prompt {len(ids)} tokens", flush=True)

# every metal_kernel built from here on records its calls (the kernel caches are emptied to rebuild them)
_mk = mx.fast.metal_kernel
CALLS = None


class Rec:
    def __init__(self, **spec):
        self.spec, self.k = spec, _mk(**spec)

    def __call__(self, **kw):
        if CALLS is not None:
            CALLS.append((self.spec, kw))
        return self.k(**kw)


mx.fast.metal_kernel = lambda **spec: Rec(**spec)
K._cache.clear(); KT._tcache.clear()
_dep = {}


def dep_k(spec):
    """The kernel with one more input, dep_in, read only by a thread that doesn't exist."""
    if spec["name"] not in _dep:
        s = dict(spec, name=spec["name"] + "_dep", input_names=list(spec["input_names"]) + ["dep_in"],
                 source="if (thread_position_in_grid.x == 0xffffffffu && dep_in[0] == 0) return;\n" + spec["source"])
        _dep[spec["name"]] = _mk(**s)
    return _dep[spec["name"]]


def group(spec, kw):
    n = spec["name"].replace("t_ink_", "t_").replace("ink_", "")
    t = dict(kw.get("template", []))
    if "qmv" in n and "EPI" in t:
        return {0: "qkv_proj", 1: "o_proj", 2: "lm_head"}[t["EPI"]] + (" (T)" if "mma" in n else "")
    if "attn" in n and "comb" not in n:
        return n + (" glob" if ("qg" in n or t.get("GLOBAL") or t.get("CAP", 0) > 1040) else "")
    return n


def profile(fs):
    """fs: [(label, f)]; f() builds the graph. Prints GPU ms per group, each replayed alone."""
    R = {}
    for label, f in fs:
        global CALLS
        CALLS = []
        mx.eval(f())
        calls, CALLS = CALLS, None
        mx.eval([c[1]["inputs"] for c in calls])

        def replay(keep):
            def build(dep):
                for spec, kw in calls:
                    if keep(spec, kw):
                        dep = dep_k(spec)(**dict(kw, inputs=list(kw["inputs"]) + [dep]))[0]
                return dep
            return build
        n = collections.Counter(group(s, k) for s, k in calls)
        R[label] = (gpu_ms(replay(lambda s, k: True)),
                    {g: (gpu_ms(replay(lambda s, k, g=g: group(s, k) == g), reps=7), n[g]) for g in n})
    gs = sorted({g for _, r in R.values() for g in r}, key=lambda g: -max(r.get(g, (0,))[0] for _, r in R.values()))
    print(f"{'kernel group (GPU ms alone)':30s}" + "".join(f"{l:>14s}" for l, _ in fs))
    for g in gs:
        print(f"{g:30s}" + "".join(f"{R[l][1][g][0]:8.2f} ({R[l][1][g][1]:2d})" if g in R[l][1] else f"{'-':>14s}"
                                    for l, _ in fs))
    print(f"{'all, replayed':30s}" + "".join(f"{R[l][0]:14.2f}" for l, _ in fs), flush=True)


def measure(pos):
    def at(fn):
        def f():
            eng.pos, eng.nb = pos, 0
            return fn()
        return f
    one = mx.array(feed[:1], mx.int32)
    def ver(T, te, x):
        return eng.verify(x) if te is None else eng.verify(x, ctl=mx.array([pos, 0, te], mx.int32))
    runs = [(f"T={T}", T, None) for T in TS] + [(f"T=8e{te}", 8, te) for te in TEFF]
    fs = [("step", at(lambda: eng.step(one)))] + \
         [(l, at(lambda T=T, te=te: ver(T, te, mx.array(feed[:T], mx.int32)))) for l, T, te in runs]
    shape = {l: (T, te) for l, T, te in runs}

    def med(f, n=7):
        return sorted(f() for _ in range(n))[n // 2]

    def cpu(f):
        def g():
            t = time.perf_counter(); out = f(); dt = 1e3 * (time.perf_counter() - t); mx.eval(out); return dt
        return g

    def wall(f):
        def g():
            t = time.perf_counter(); mx.eval(f()); return 1e3 * (time.perf_counter() - t)
        return g
    print(f"\n=== pos {pos}", flush=True)
    base = None
    for label, f in fs:
        inp = one if label == "step" else mx.array(feed[:shape[label][0]], mx.int32)

        def build(dep, label=label, inp=inp):
            eng.pos, eng.nb = pos, 0
            x = inp + (dep * 0).astype(mx.int32)
            return eng.step(x) if label == "step" else ver(*shape[label], x)
        g, c, w = gpu_ms(build), med(cpu(f)), med(wall(f))
        base = base or (g, w)
        print(f"  {label:6s} gpu {g:6.2f} ({g / base[0]:4.2f}x)  cpu build {c:5.2f}  synced wall {w:6.2f} "
              f"({w / base[1]:4.2f}x) ms", flush=True)
    if GROUPS:
        profile(fs)
    eng.pos = pos


measure(eng.pos)
for p in extra:
    eng.grow(p + 16)
    measure(p)
