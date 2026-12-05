"""Calibrate dynamic K's acceptance tables (spec.ACC_T1, spec.ACC_GREEDY) for this model and drafter.

Follows a temperature-1 trajectory per prompt (tools/cc_prompts.py) with K = 7 rounds. For every draft it
records the drafter's confidence u (draft.top16_walk: -ln(1 - the pick's share of the walk's softmax)) and,
from the verify pass, the target's p(d) at temperature 1 and whether d is its argmax. Both are conditioned
on the drafts before it, so a bin's mean is P(accept | the earlier drafts were accepted). Pools positions
and prompts, bins u at spec.ACC_EDGES, and prints both tables in spec.py's format (made monotone).
usage: PYTHONPATH=. python tools/dynk_calib.py [PROMPTS=all] [ROUNDS=400]   env SEED=0
The shipped tables: all 6 prompts x 400 rounds (2026-12-03, ~15 min)."""
import os, sys, time
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100000")
import numpy as np
import mlx.core as mx
from mlx_vlm.utils import load
from fastink import prefill_attn
from fastink.draft import WIN, Drafter
from fastink.engine import Engine, TAP_VISITS
from fastink.prefix_cache import make_cache
from fastink.spec import ACC_EDGES, ACC_GREEDY, ACC_T1
from tools.cc_prompts import PROMPTS, prompt_ids

NAMES = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] != "all" else list(PROMPTS)
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 400
K = 7
mx.random.seed(int(os.environ.get("SEED", "0")))

model, proc = load("models/mlx4")
lm = model.language_model
tok = proc.tokenizer
mx.set_cache_limit(2 << 30)
eng = Engine(lm, max_ctx=65536)
lm.set_dtype(mx.float16, predicate=lambda d: d == mx.bfloat16)
prefill_attn.install()
Lc = type(lm.model.layers[0])
orig = Lc.__call__


def layer_call(layer, x, *a, **k):  # evaluate per layer: bounds the prefill memory peak
    out = orig(layer, x, *a, **k)
    if x.shape[1] > 1:
        mx.eval(out)
    return out


Lc.__call__ = layer_call
dr = Drafter(eng)
EOS, END_MSG, TOOL_JSON = 200006, 200010, 200049


def prefill(name):
    """Prefill the prompt (mlx-vlm), hand it to the engine and the drafter's context. Returns (ids, P)."""
    ids = prompt_ids(tok, name)
    P0 = len(ids) - 1
    cache = make_cache(lm, 8)
    taps = []
    cap_ids = list(TAP_VISITS) + [len(lm.model.layer_indices)]
    for p in range(0, P0, 1024):
        e = min(p + 1024, P0)
        cap = cap_ids if e > P0 - WIN else None
        out = lm(mx.array([ids[p:e]]), cache=cache, skip_logits=True, capture_layer_ids=cap)
        if cap:
            taps.append((p, mx.concatenate([h[0] for h in out.hidden_states], axis=-1)))
        mx.eval([c.state for c in cache] + [t for _, t in taps])
    eng.load_cache(cache, reserve=ROUNDS * (K + 1) + 64)
    dr.reset()
    dr.add_context(mx.concatenate([t for _, t in taps]), taps[0][0])
    mx.eval(dr.kr, dr.vr, dr.rpos)
    return ids, P0


def one_round(P, nb, anchor):
    """A K = 7 round at temperature 1. Returns (record [3, K]: u, p(d), d == argmax; tokens, m)."""
    eng.pos = P
    d, u = dr.draft(anchor, P, K, conf=True)
    lg, taps = eng.verify(mx.concatenate([anchor, d]), taps=True, ctl=mx.array([P, nb], mx.int32))
    lgk = lg[:K].astype(mx.float32)
    p = mx.exp(mx.take_along_axis(lgk, d.reshape(-1, 1), axis=-1)[:, 0] - mx.logsumexp(lgk, axis=-1))
    gm = (mx.argmax(lgk, axis=-1) == d).astype(mx.float32)
    g = mx.random.categorical(lg, axis=-1).astype(mx.int32)
    n = mx.cumprod((d == g[:K]).astype(mx.int32)).sum()
    dr.add_context(taps, P)
    rec = mx.stack([u, p, gm])
    mx.eval(rec, g, n, dr.kr, dr.vr, dr.rpos)
    n = n.item()
    return np.array(rec.tolist()), d[:n].tolist() + [g[n].item()], n + 1


recs = []
for name in NAMES:
    t0, got, trajs = time.time(), 0, 0
    while got < ROUNDS:
        ids, P = prefill(name)
        anchor, nb, out = mx.array([ids[-1]], mx.int32), 0, []
        trajs += 1
        while got < ROUNDS:
            rec, toks, m = one_round(P, nb, anchor)
            recs.append(rec)
            got += 1
            out += toks
            P, nb, anchor = P + m, m, mx.array([toks[-1]], mx.int32)
            if EOS in out or (TOOL_JSON in out and END_MSG in out[out.index(TOOL_JSON):]):
                break
    print(f"{name}: {got} rounds over {trajs} trajectories, {time.time() - t0:.0f} s", flush=True)

R = np.stack(recs)                                    # [rounds, 3, K]
u, p, gm = (R[:, i].ravel() for i in range(3))
b = np.searchsorted(np.array(ACC_EDGES), u, side="right")   # TEFF_SRC: count of edges <= u
nb_ = len(ACC_EDGES) + 1


def table(x):
    m = [float(x[b == i].mean()) if (b == i).any() else float("nan") for i in range(nb_)]
    for i in range(1, nb_):                           # monotone, as the kernel's product assumes
        m[i] = max(m[i], m[i - 1]) if m[i] == m[i] else m[i - 1]
    return m


cnt = [int((b == i).sum()) for i in range(nb_)]
print(f"\n{len(u)} drafts; per bin (u from): " + " ".join(f"{e}:{c}" for e, c in zip((0,) + ACC_EDGES, cnt)))
for nm, x, cur in (("ACC_T1", p, ACC_T1), ("ACC_GREEDY", gm, ACC_GREEDY)):
    print(f"{nm} = (" + ", ".join(f"{v:.3f}" for v in table(x)) + ")")
    print(f"  shipped:  (" + ", ".join(f"{v:.3f}" for v in cur) + ")")
