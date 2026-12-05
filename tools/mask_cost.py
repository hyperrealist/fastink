"""What a masked verify row costs (dynamic K, spec.MASKED_ROW): GPU ms of a verify pass built at T=8 with
ctl teff = k active rows, against a real T=k pass and a plain step, at the end of a prompt (env PROMPT,
default edit_tool) and optionally at deeper positions. MASKED_ROW is the median "step/row" over k = 1..7.
usage: PYTHONPATH=. python tools/mask_cost.py [POS1,POS2,...]"""
import os, sys
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100000")
import mlx.core as mx
from tools.profile_decode import gpu_ms
from tools.cc_prompts import prefilled_engine

extra = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else []
lm, tok, eng, ids = prefilled_engine(os.environ.get("PROMPT", "edit_tool"), max_ctx=max([8192] + [p + 64 for p in extra]))
feed = [ids[-1]]
for i in range(8):
    feed.append(int(mx.argmax(eng.step(mx.array([feed[-1]], mx.int32))).item()))
P0 = eng.pos


def meas(pos):
    one = mx.array(feed[:1], mx.int32)

    def b_step(dep):
        eng.pos, eng.nb = pos, 0
        return eng.step(one + (dep * 0).astype(mx.int32))
    st = gpu_ms(b_step)
    print(f"=== pos {pos}: step {st:.2f} ms", flush=True)
    for k in range(1, 9):
        def real(dep, k=k):
            eng.pos, eng.nb = pos, 0
            return eng.verify(mx.array(feed[:k], mx.int32) + (dep * 0).astype(mx.int32))

        def masked(dep, k=k):
            eng.pos, eng.nb = pos, 0
            ctl = mx.array([pos, 0, k], mx.int32) + (dep * 0).astype(mx.int32)
            return eng.verify(mx.array(feed[:8], mx.int32), ctl=ctl)
        r, m = gpu_ms(real), gpu_ms(masked)
        print(f"  k={k}: real T=k {r:6.2f}   T=8 masked to k {m:6.2f}   excess {m - r:5.2f} ms = {(m - r) / st / max(8 - k, 1):.3f} step/row", flush=True)
    eng.pos = pos


meas(P0)
for p in extra:
    eng.grow(p + 16)
    meas(p)
