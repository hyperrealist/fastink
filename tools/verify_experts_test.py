"""Verify experts (kern_t.experts_p): per-slot vs per-pair kernels on a real verify pass's layers.

Records the experts_p calls of one Engine.verify(T) per T (real routing), checks that the per-slot
kernels give bit-identical per-pair outputs, and times both, plus the default (V_MIN_T) choice, as a
dependent chain of all 48 layers (GPU ms per verify pass, the experts without the combine).
To re-tune on another GPU, sweep CMAX in kern_t (2 on M1 Max) and these per-slot configs, then set
V_MIN_T to the smallest T where per-slot wins (HARDWARE.md "Verify experts").

usage: PYTHONPATH=. python tools/verify_experts_test.py [T,T,...=2,3,4,5,6,7,8]
  env  PROMPT=edit_tool   tools/cc_prompts.py prompt to prefill
       GU=2,2             per-slot nvfp4 gate/up (simdgroups, R) for this run (default GU_V_CFG)
       DN=2,4,8           per-slot nvfp4 down (simdgroups, R, LPR) (default DN_V_CFG; LPR | I/16)
"""
import os
import sys

os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100000")
import mlx.core as mx  # noqa: E402

from fastink import kern_t as KT  # noqa: E402
from tools.cc_prompts import prefilled_engine  # noqa: E402
from tools.profile_decode import gpu_ms  # noqa: E402


def cfg(name):
    s = os.environ.get(name)
    return tuple(int(x) for x in s.split(",")) if s else None


GU, DN = cfg("GU"), cfg("DN")
lm, tok, eng, ids = prefilled_engine(os.environ.get("PROMPT", "edit_tool"), max_ctx=8192)
print("positive nvfp4 scales:", eng.pos_scales)
feed = [ids[-1]]
for i in range(8):
    feed.append(int(mx.argmax(eng.step(mx.array([feed[-1]], mx.int32))).item()))
P0 = eng.pos
orig = KT.experts_p
REC = []
KT.experts_p = lambda *a, **k: (REC.append((a, k)), orig(*a, **k))[1]


def call(a, k, v):
    kw = dict(k, v=v, combine=False)
    if v is not False and a[9] == "nvfp4":  # per-slot nvfp4 configs only
        kw.update(gu_cfg=GU if KT._use_v("gu", "nvfp4", a[10], v) else None,
                  dn_cfg=DN if KT._use_v("dn", "nvfp4", a[10], v) else None)
    return orig(*a, **kw)


for T in [int(t) for t in (sys.argv[1] if len(sys.argv) > 1 else "2,3,4,5,6,7,8").split(",")]:
    REC.clear()
    eng.pos, eng.nb = P0, 0
    mx.eval(eng.verify(mx.array(feed[:T], mx.int32)))
    eng.pos, eng.nb = P0, 0
    calls = list(REC)
    bad = sum(int(mx.any(call(a, k, False) != call(a, k, True)).item()) for a, k in calls)

    def run(v):
        def build(dep):
            for a, k in calls:
                a = (a[0] + dep.astype(mx.float16),) + a[1:]
                dep = call(a, k, v)[0, :1] * 0
            return dep
        return gpu_ms(build, reps=7)
    print(f"T={T}: layers differing {bad}/{len(calls)}; per-pair {run(False):.2f} ms, per-slot {run(True):.2f}, "
          f"default {run(None):.2f}", flush=True)
