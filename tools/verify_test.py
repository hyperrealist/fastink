"""Gate 3b: Engine.verify(T) vs T sequential Engine.step() calls on the real model.
Prefill a prompt (mlx-vlm), record N greedy steps' logits, restore the engine state, then replay the
same tokens as verify rounds of random T with a random number of rows committed per round
(simulated rejections), and compare every row with the step logits. Ends with plain steps after the
verify rounds (conv-state compaction).
With env MASK=1 every pass is built at T = TMAX with ctl teff = the round's T (dynamic K: rows past
teff are masked); the active rows are compared and the masked ones must stay finite.
usage: PYTHONPATH=. python tools/verify_test.py [prompt=edit_tool] [N=64] [seed=0]   (env TS=2,3,... MASK=1)"""
import os, sys, random
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100000")
import mlx.core as mx
from tools.cc_prompts import prefilled_engine

name = sys.argv[1] if len(sys.argv) > 1 else "edit_tool"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 64
random.seed(int(sys.argv[3]) if len(sys.argv) > 3 else 0)
TS = [int(t) for t in os.environ.get("TS", "2,3,4,5,6,7,8").split(",")]
MASK = os.environ.get("MASK") == "1"
from fastink.kern_t import TMAX
lm, tok, eng, ids = prefilled_engine(name, reserve=N + 64)
print(f"{name}: prompt {len(ids)} tokens, pos {eng.pos}", flush=True)


def copy(a):
    # a real copy: astype to the same dtype returns the same buffer, and the kernels write states in place
    return (a.astype(mx.int32) + 0).astype(a.dtype) if a.dtype in (mx.uint8, mx.int8, mx.int32) else \
        (a.astype(mx.float32) + 0.0).astype(a.dtype)


ARR = ("kc", "vc", "ks", "vs", "kst", "vst", "ast", "mst")
snap = [{k: copy(V[k]) for k in ARR if k in V} for V in eng.vis]
mx.eval(snap)
pos0 = eng.pos


def restore():
    for V, s in zip(eng.vis, snap):
        for k, a in s.items():
            V[k] = copy(a)
    mx.eval([[V[k] for k in s] for V, s in zip(eng.vis, snap)])
    eng.pos, eng.nb = pos0, 0


# reference: greedy steps
feed = [ids[-1]]
ref = []
for i in range(N):
    lg = eng.step(mx.array([feed[-1]], mx.int32))
    mx.eval(lg)
    ref.append(lg)
    feed.append(int(mx.argmax(lg).item()))
print("reference text:", repr(tok.decode(feed[1:])[:200]), flush=True)


def cmp(a, b):
    d = mx.abs(a - b)
    return d.max().item(), d.mean().item(), int(mx.argmax(a).item()) == int(mx.argmax(b).item())


stats = []
restore()
i = 0
rounds = 0
while i < N - 1:
    T = min(random.choice(TS), N - i)
    if MASK:
        toks = feed[i:i + T] + [feed[(i + T + j) % len(feed)] for j in range(TMAX - T)]
        lg = eng.verify(mx.array(toks, mx.int32), ctl=mx.array([eng.pos, eng.nb, T], mx.int32))
        fin = mx.isfinite(lg).all().item()
        if not fin:
            print(f"  round {rounds}: NON-FINITE logits (masked rows {T}..{TMAX - 1})", flush=True)
            stats.append((T, -1, float("inf"), float("inf"), False))
    else:
        lg = eng.verify(mx.array(feed[i:i + T], mx.int32))
    mx.eval(lg)
    n = random.randint(1, T)
    for t in range(T):
        mxd, mean, top = cmp(lg[t], ref[i + t])
        stats.append((T, t, mxd, mean, top))
        if not top or rounds < 3:
            print(f"  round {rounds} pos {pos0 + i} T={T} row {t}: max {mxd:.3f} mean {mean:.4f} top1 {'ok' if top else 'MISMATCH'}"
                  f"  (commit {n})" if t == 0 else f"  round {rounds} pos {pos0 + i} T={T} row {t}: max {mxd:.3f} mean {mean:.4f} top1 {'ok' if top else 'MISMATCH'}", flush=True)
    eng.commit(n)
    i += n
    rounds += 1
# plain steps after verify (compaction path)
for j in range(min(3, N - i)):
    lg = eng.step(mx.array([feed[i]], mx.int32))
    mx.eval(lg)
    mxd, mean, top = cmp(lg, ref[i])
    print(f"  step after verify pos {pos0 + i}: max {mxd:.3f} mean {mean:.4f} top1 {'ok' if top else 'MISMATCH'}")
    i += 1

import numpy as np
a = np.array([(s[2], s[3], s[4]) for s in stats])
print(f"\n{len(stats)} verify rows in {rounds} rounds: top1 agreement {a[:, 2].mean():.3f}, "
      f"max|d| median {np.median(a[:, 0]):.3f} p90 {np.percentile(a[:, 0], 90):.3f} max {a[:, 0].max():.3f}, "
      f"mean|d| median {np.median(a[:, 1]):.4f}")
for T in sorted(set(s[0] for s in stats)):
    b = np.array([(s[2], s[4]) for s in stats if s[0] == T])
    print(f"  T={T}: rows {len(b)}  max|d| median {np.median(b[:, 0]):.3f}  top1 {b[:, 1].mean():.3f}")
