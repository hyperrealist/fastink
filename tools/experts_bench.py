"""Experts (MoE) decode kernels in realistic conditions: record the 48 expert calls of one
engine step (real weights, real routing), replay them as a dependent chain (each call's output
is the next call's residual), so nothing overlaps and weights don't sit in the system cache.

usage: PYTHONPATH=. python tools/experts_bench.py
"""
import os, sys, time
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100000")
import mlx.core as mx
from mlx_vlm.utils import load
from fastink import kern as K
from fastink.engine import Engine


def record(eng):
    calls = []
    orig = K.experts

    def rec(*a, **kw):
        calls.append((a, kw))
        return orig(*a, **kw)
    K.experts = rec
    eng.reset(need=2048)
    eng.pos = 1000
    mx.eval(eng.step(mx.array([1000], mx.int32)))
    K.experts = orig
    return calls


def expert_bytes(a):
    sw = a[3]
    tot = sum(getattr(p, k).nbytes for p in (sw.gate_proj, sw.up_proj, sw.down_proj)
              for k in ("weight", "scales"))
    return tot * 8 // 128


def run_chain(calls, fn, reps=6):
    """fn(args, kwargs) -> out. Returns ms per step (48 calls), best of reps."""
    best = 1e9
    for _ in range(reps):
        resid = calls[0][0][6]
        t0 = time.perf_counter()
        for a, kw in calls:
            a = list(a)
            a[6] = resid
            resid = fn(a, kw)
        mx.eval(resid)
        best = min(best, time.perf_counter() - t0)
    return best * 1e3


def check(calls, fn):
    """max |diff| vs the reference kernel over all calls (independent, recorded inputs)."""
    worst = 0.0
    for a, kw in calls:
        a = list(a)
        c1, c2 = mx.array(a[4] * 1), mx.array(a[4] * 1)  # cst is updated in place: separate copies
        mx.eval(c1, c2)
        ref = K.experts(*(a[:4] + [c1] + a[5:]), **kw)
        mx.eval(ref)
        new = fn(a[:4] + [c2] + a[5:], kw)
        mx.eval(new)
        worst = max(worst, mx.max(mx.abs(c1 - c2)).item())
        worst = max(worst, mx.max(mx.abs(ref - new)).item())
    return worst


VARIANTS = {}


def variant(name):
    def deco(f):
        VARIANTS[name] = f
        return f
    return deco


@variant("current")
def _cur(a, kw):
    return K.experts(*a, **kw)


@variant("old")
def _old(a, kw):
    return K.experts(*a, **kw, h16=False)


for nsg in (4, 8, 16):
    for R in (1, 2, 4):
        if nsg * R <= 32:
            VARIANTS[f"gu nsg{nsg} R{R}"] = (lambda nsg, R: lambda a, kw: K.experts(*a, **kw, nsg=nsg, R=R))(nsg, R)
for nsg, R, S in ((2, 4, 1), (4, 4, 1), (6, 4, 3), (9, 4, 3), (9, 3, 3), (8, 4, 4), (12, 4, 6)):
    VARIANTS[f"dn nsg{nsg} R{R} S{S}"] = (lambda c: lambda a, kw: K.experts(*a, **kw, dn_cfg=c))((nsg, R, S))

from tools.experts_var import experts_v
for gu, nsgs, Rs in (("h16", (4, 8), (1, 2, 4)), ("q8", (4, 8), (1, 2))):
    for nsg in nsgs:
        for R in Rs:
            for unr in (1, 3, 9):
                VARIANTS[f"{gu} nsg{nsg} R{R} u{unr}"] = (lambda gu, nsg, R, unr: lambda a, kw: experts_v(
                    *a, gu=gu, nsg=nsg, R=R, unr=unr))(gu, nsg, R, unr)

for dn in ("base", "tg", "w32"):
    for n2, R2 in ((2, 4), (4, 4), (8, 4), (8, 2), (2, 2), (4, 8), (2, 8)):
        VARIANTS[f"dn-{dn} nsg{n2} R{R2}"] = (lambda dn, c: lambda a, kw: experts_v(*a, dn=dn, dn_cfg=c))(dn, (n2, R2))

for n, R in ((4, 1), (4, 2), (8, 1), (8, 2)):
    VARIANTS[f"mx nsg{n} R{R}"] = (lambda n, R: lambda a, kw: experts_v(*a, gu="h16", nsg=n, R=R) if a[7] == "mxfp8"
                                   else K.experts(*a, **kw))(n, R)


if __name__ == "__main__":
    model, _ = load("models/mlx4")
    eng = Engine(model.language_model, max_ctx=4096)
    calls = record(eng)
    by = sum(expert_bytes(a) for a, _ in calls)
    print(f"{len(calls)} expert calls, {by / 1e6:.0f} MB of expert weights per step")
    # empty-kernel floor for the same chain
    names = ("ink_gu_nvfp4", "ink_gu_mxfp8", "ink_dn_nvfp4", "ink_dn_mxfp8")
    for mode in ("nvfp4", "mxfp8"):
        sub = [c for c in calls if c[0][7] == mode]
        b = sum(expert_bytes(a) for a, _ in sub)
        ms = run_chain(sub, VARIANTS[os.environ.get("MODEVAR", "current")])
        print(f"  {mode}: {len(sub)} calls, {b / 1e6:.0f} MB, {ms:.2f} ms -> {b / ms / 1e6:.0f} GB/s, "
              f"{1e3 * ms / len(sub):.0f} us/call")
    sel = [v for v in VARIANTS if any(v == p or v.startswith(p + " ") for p in sys.argv[1:])] or list(VARIANTS)
    for name in sel:
        f = VARIANTS[name]
        d = check(calls, f) if name != "current" else 0.0
        ms = run_chain(calls, f)
        print(f"{name:28s} {ms:6.2f} ms/step  {by / ms / 1e6:5.0f} GB/s  max|diff| {d:g}", flush=True)
