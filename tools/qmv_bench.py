"""qmv (affine 4-bit matvec) decode calls in realistic conditions: record one step's qmv calls
(qkv / o_proj / lm_head) and replay each kind as a dependent chain, for each lane layout.
usage: PYTHONPATH=. python tools/qmv_bench.py"""
import os, sys, collections
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100000")
import mlx.core as mx
from mlx_vlm.utils import load
from fastink import kern as K
from fastink.engine import Engine

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from profile_decode import gpu_ms  # noqa: E402  (GPU-only timing: spinner minus its own time)

model, _ = load("models/mlx4")
eng = Engine(model.language_model, max_ctx=4096)
calls = []
orig = K.qmv
K.qmv = lambda *a, **kw: (calls.append((a, kw)), orig(*a, **kw))[1]
eng.reset(need=2048); eng.pos = 1000
mx.eval(eng.step(mx.array([1000], mx.int32)))
K.qmv = orig
kinds = collections.defaultdict(list)
for a, kw in calls:
    kinds[{0: "qkv", 1: "o_proj", 2: "lm_head"}[kw.get("epi", 0)]].append((a, kw))


def nbytes(a):
    return sum(t.nbytes for t in a[1:4])


def chain(cs, extra):
    """GPU ms of the calls as a dependent chain. Each call's x gets + 0 * (previous output): two
    tiny extra kernels per call (~3 us), the same for every variant. o_proj mutates its conv state
    in place: harmless for timing."""
    def build(dep):
        for a, kw in cs:
            a = list(a)
            a[0] = a[0] + (dep[:1] * 0).astype(a[0].dtype)
            dep = orig(*a, **{**kw, **extra})
        return dep
    return gpu_ms(build)


VARS = {"cur": {}}
for nsg in (1, 2, 4):
    for R in (1, 2, 4):
        VARS[f"h16 nsg{nsg} R{R}"] = {"lpr": 16, "nsg": nsg, "R": R}
        VARS[f"h32 nsg{nsg} R{R}"] = {"lpr": 32, "nsg": nsg, "R": R}
for kind, cs in kinds.items():
    if kind == "lm_head":
        cs = cs * 8
    by = sum(nbytes(a) for a, _ in cs)
    a0, kw0 = cs[0]
    print(f"== {kind}: {len(cs)} calls, DIN {a0[1].shape[1] * 8}, N {a0[1].shape[0]}, {by / 1e6:.0f} MB")
    for name, ex in VARS.items():
        if kind != "o_proj":
            ref = orig(*a0, **kw0); new = orig(*a0, **{**kw0, **ex}); mx.eval(ref, new)
            d = mx.max(mx.abs(ref - new)).item()
        else:
            d = float("nan")
        ms = chain(cs, ex)
        print(f"  {name:16s} {ms:6.2f} ms  {by / ms / 1e6:5.0f} GB/s  max|diff| {d:g}", flush=True)
