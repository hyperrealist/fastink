"""Speculative decoding loop (fastink/spec.py) vs plain pipelined decode on one prompt (greedy, or TEMP).

Prefills the prompt with mlx-vlm (fp16, capturing the drafter taps of the last 2048 tokens), runs N
plain greedy steps as the reference, then for each K: SpecLoop from the same state, checking the output
against the reference (it may differ after a near-tie: verify's logits carry the same noise steps have).
With the fallback off (FBS=0) and a fixed K, "plain" is the round's wall time over a plain step: the
`spec.COST` entry for that K on this Mac at this context.

usage: PYTHONPATH=. python tools/spec_bench.py [prompt=code_write | long:CHARS] [N=256]
  env  KS=1,2,3,4,5,6,7  K values; negative = adaptive K with that kmax
       FBS=0           fallback to plain steps off (0) / on (1); a comma list runs both
       PAUSE=12        seconds idle before each measured run (the GPU slows under sustained load), with
                       the server's keep-alive tick every 0.5 s (unticked, the first command after ~2 s idle
                       waits 0.25-0.45 s for the GPU to power up: HARDWARE.md "GPU power-down")
       HEAT=0          seconds of heavy matmuls before each measured run instead of the pause
       DYN=1           adaptive K: dynamic per-round K (1) or windowed (0); a comma list runs both
       LOOKUP=0        1: what prompt lookup would have done at each round (spec.lookup_shadow)
       COSTSCALE=1     scale spec.COST and COST0 by this (a comma list runs each): only the fallback's
                       thresholds and the first rounds' lambda see the scale
       TEMP=0          sampling temperature (> 0: no reference check). The sample at each position is
                       argmax(logits / TEMP + Gumbel noise keyed by (SEED, position)): exact sampling, and
                       the same text whatever the K policy (but for verify-vs-step near-ties), so runs with
                       the same SEED (a comma list runs each) compare speed on the same tokens.
       WIRED=1         wire memory up to the working-set limit, as the server does. Above ~50k tokens set
                       WIRED=0: the bench keeps a second copy of the KV cache to restore between runs,
                       and wired it runs out of GPU memory (long:150000, 61k tokens: OOM wired; unwired
                       plain 51.4, dynamic K T=1 62.3 tok/s, 2026-12-04).
  long:CHARS: a user message with the first CHARS characters of fastink/*.py (60000 ~ 23.5k tokens)."""
import glob, os, sys, time
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100000")
import mlx.core as mx
from mlx_vlm.utils import load
if os.environ.get("WIRED", "1") == "1":  # as the server
    mx.set_wired_limit(int(mx.device_info()["max_recommended_working_set_size"]))
from fastink import kern_t as KT, prefill_attn
from fastink.draft import WIN, Drafter
from fastink.engine import Engine, TAP_VISITS
from fastink.prefix_cache import make_cache
from fastink import spec as S
from fastink.spec import SpecLoop, lookup_shadow
from tools.cc_prompts import prompt_ids

name = sys.argv[1] if len(sys.argv) > 1 else "code_write"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 256
KS = [int(k) for k in os.environ.get("KS", "1,2,3,4,5,6,7").split(",")]
FBS = [int(x) for x in os.environ.get("FBS", "0").split(",")]
PAUSE = float(os.environ.get("PAUSE", "12"))
HEAT = float(os.environ.get("HEAT", "0"))
DYNS = [int(x) for x in os.environ.get("DYN", "1").split(",")]
TEMP = float(os.environ.get("TEMP", "0"))
SEEDS = [int(x) for x in os.environ.get("SEED", "0").split(",")]
LOOKUP = os.environ.get("LOOKUP", "0") != "0"
SCALES = [float(x) for x in os.environ.get("COSTSCALE", "1").split(",")]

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
if name.startswith("long:"):
    src = "".join(f"\n### {f}\n" + open(f).read() for f in sorted(glob.glob("fastink/*.py")))
    msgs = [{"role": "user", "content": "Here is a code base:\n" + src[:int(name[5:])] +
             "\n\nWrite a short Python function that lists every class defined above with its methods. Code only."}]
    ids = tok.encode(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False), add_special_tokens=False)
else:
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
tstart, ptaps = taps[0][0], mx.concatenate([t for _, t in taps])
eng.load_cache(cache, reserve=N + 64)
del cache, taps
print(f"{name}: prompt {len(ids)} tokens", flush=True)


def copy(a):
    return (a.astype(mx.int32) + 0).astype(a.dtype) if a.dtype in (mx.uint8, mx.int8, mx.int32) else \
        (a.astype(mx.float32) + 0.0).astype(a.dtype)


ARR = ("kc", "vc", "ks", "vs", "kst", "vst", "ast", "mst")
snap = [{k: copy(V[k]) for k in ARR if k in V} for V in eng.vis]
mx.eval(snap)


def restore():
    for V, s in zip(eng.vis, snap):
        for k, a in s.items():
            V[k] = copy(a)
    mx.eval([[V[k] for k in s] for V, s in zip(eng.vis, snap)])
    eng.pos, eng.nb = P0, 0


_hm = mx.random.normal((4096, 4096)).astype(mx.bfloat16)
_tick = mx.zeros((1,))


def rest():
    if not HEAT:   # idle as the server's worker: a tiny kernel every KEEPALIVE_EVERY = 0.5 s
        end = time.time() + PAUSE
        while (left := end - time.time()) > 0:
            time.sleep(min(0.5, left))
            mx.eval(_tick + 1)
        return
    t0 = time.time()
    while time.time() - t0 < HEAT:
        y = _hm
        for _ in range(20):
            y = (_hm @ y) * 0.01
        mx.eval(y)


ref = [ids[-1]]
gaps = []
for i in range(N):
    lg = eng.step(mx.array([ref[-1]], mx.int32))
    ref.append(int(mx.argmax(lg).item()))
    t2 = mx.topk(lg, 2).tolist()
    gaps.append(abs(t2[0] - t2[1]))


def plain(n):  # as the server: one step queued ahead
    restore()
    nxt = eng.next_token(mx.array([ids[-1]], mx.int32))
    mx.async_eval(nxt)
    got = []
    t0 = time.time()
    for i in range(n):
        t2 = eng.next_token(nxt)
        mx.async_eval(t2)
        got.append(nxt.item())
        nxt = t2
    el = time.time() - t0
    mx.eval(nxt)
    return got, el


plain(16)
rest()
got, el = plain(N)
ms_step = 1000 * el / N
print(f"plain: {N / el:.1f} tok/s ({ms_step:.2f} ms/step); matches reference: {got == ref[1:N + 1]}", flush=True)

dr = Drafter(eng)


def keyed_sampler(seed):   # the server's temperature sampler (kern_t.gumbel_sample), seeded by SEED
    sd, isc = mx.array([seed], mx.uint32), mx.array([1 / TEMP], mx.float32)

    def sample(lg, pos, te=None):
        return KT.gumbel_sample(lg, pos, sd, isc, te)
    sample.wants_pos = True
    return sample


def spec(K, n, ad, fb, dyn, seed=0):
    restore()
    dr.reset()
    dr.add_context(ptaps, tstart)
    mx.eval(dr.kr, dr.vr, dr.rpos)
    sample = keyed_sampler(seed) if TEMP > 0 else None
    sp = SpecLoop(eng, dr, kmax=K, adaptive=ad, fallback=fb, dynamic=bool(dyn), sample=sample)
    out = []
    t0 = time.time()
    for toks in sp.run(ids[-1], P0):
        if not out:
            sp.t_first = time.time() - t0
        out += toks
        if len(out) >= n:
            break
    el = time.time() - t0
    sp.close()
    return out, el, sp


seeded = {}
COST1, COST01 = dict(S.COST), S.COST0
for K, fb, seed, dyn, sc in [(k, f, s, d, c) for k in KS for f in FBS for s in SEEDS for d in (DYNS if k < 0 else [0])
                             for c in SCALES]:
    S.COST, S.COST0 = {k: v * sc for k, v in COST1.items()}, COST01 * sc
    ad, K = K < 0, abs(K)
    spec(K, 24, ad, fb, dyn)  # compiles this K's kernels
    rest()
    out, el, sp = spec(K, N, ad, fb, dyn, seed)
    r = max(sp.rounds, 1)
    if TEMP > 0:   # vs the first run with this seed: the sampler makes the text independent of the K policy
        ref_s = seeded.setdefault(seed, out)
        match = next((i for i, (a, b) in enumerate(zip(out[:N], ref_s[:N])) if a != b), None)
    else:
        match = next((i for i, (a, b) in enumerate(zip(out[:N], ref[1:])) if a != b), None)
    cost = f"{1000 * el / r:.1f} ms/round = {1000 * el / r / ms_step:.2f} plain; " if not fb and not ad else ""
    print(f"K={K}{(' dynamic' if dyn else ' adaptive') if ad else ''} fallback={fb}{f' T={TEMP:g} seed {seed}' if TEMP > 0 else ''}{f' COST x{sc:g}' if sc != 1 else ''}: {len(out) / el:.1f} tok/s; {sp.note()}; {cost}"
          f"CPU build {1000 * sp.t_build / r:.1f} ms/round; first round {1000 * sp.t_first:.0f} ms; first mismatch {match}"
          + (f" (top-2 gap {gaps[match]:.4f})" if match is not None and TEMP == 0 else ""), flush=True)
    if ad:
        print("  K:accepted per observation:", " ".join(f"{k}:{n}" for k, n in sp.hist))
    if dyn and ad:
        print("  round time by drafts verified (k rounds ms plain-steps model; steps: the run's, else the plain run's):", "  ".join(
            f"{k} {c} {ms:.1f} {x or ms / ms_step:.2f} {mod:.2f}" for k, c, ms, x, mod in sp.times())
            + f"  | plain step {ms_step:.2f} ms before this run", flush=True)
    if LOOKUP:
        ls = lookup_shadow(list(ids) + out, sp.rlog, K)
        print(f"  lookup: {ls}", flush=True)
