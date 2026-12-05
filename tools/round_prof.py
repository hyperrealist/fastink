"""GPU ms of each part of a dynamic-K spec round, chained (tools/profile_decode.gpu_ms): draft (K=7, with
confidences), verify T=8 masked to teff 1/4/8, the samplers, the drafter's add_context. The drafter
context is random features (costs only).

usage: PYTHONPATH=. python tools/round_prof.py      env PROMPT=edit_tool (tools/cc_prompts.py)"""
import os
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100000")
import mlx.core as mx
from fastink import kern_t as KT
from fastink.draft import WIN, Drafter
from fastink.server import Worker
from tools.cc_prompts import prefilled_engine
from tools.profile_decode import gpu_ms

lm, tok, eng, ids = prefilled_engine(os.environ.get("PROMPT", "edit_tool"))
P = eng.pos
dr = Drafter(eng)
dr.add_context((mx.random.normal((WIN, 4 * 2304)) * 0.5).astype(mx.float16), P - WIN)
mx.eval(dr.kr, dr.vr, dr.rpos)
anchor = mx.array([ids[-1]], mx.int32)
toks = mx.array(ids[-8:], mx.int32)
lg, taps = eng.verify(toks, taps=True, ctl=mx.array([P, 0, 8], mx.int32))
mx.eval(lg, taps)
print(f"prompt {len(ids)} tokens", flush=True)


def at_pos(f):
    def build(dep):
        eng.pos, eng.nb = P, 0
        return f(dep)
    return build


def as_tok(dep):
    return (dep * 0).astype(mx.int32)


gs = Worker._row_sampler(1.0, 1.0, 0)          # the fused Gumbel-max kernel
top_p = Worker._row_sampler(1.0, 0.95, 0)      # MLX ops
pos, te4 = mx.array(P + 1, mx.int32), mx.array(4, mx.int32)
rows = [("draft K=7 + conf", at_pos(lambda d: dr.draft(anchor + as_tok(d), P, 7, conf=True)[1]))]
for te in (1, 4, 8):
    rows.append((f"verify T=8 teff {te}", at_pos(lambda d, te=te: eng.verify(
        toks + as_tok(d), taps=True, ctl=mx.array([P, 0, te], mx.int32))[0])))
rows += [
    ("sample T=1, gumbel_sample, teff 4", lambda d: gs(lg + d, pos, te4)),
    ("sample T=1, gumbel_sample, 8 rows", lambda d: gs(lg + d, pos)),
    ("sample T=1, mx.random.categorical", lambda d: mx.random.categorical(lg + d, axis=-1)),
    ("sample T=1, top_p 0.95 (MLX ops)", lambda d: top_p(lg + d)),
    ("add_context 8 rows", lambda d: (dr.add_context(taps + d.astype(taps.dtype) * 0, P), dr.kr[-1])[1]),
]
for name, f in rows:
    print(f"{name:36s} {gpu_ms(f, reps=7):7.2f} ms", flush=True)
