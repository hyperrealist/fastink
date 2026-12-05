"""In-process decode A/B at depth: one prefill, then alternating timed greedy-decode blocks from the
same state with the decode kernels of HEAD's fastink/kern.py (new) vs a reference copy of it (old,
e.g. `git show HEAD~1:fastink/kern.py > /tmp/kern_old.py`), then teacher-forced on old's tokens:
new vs old next to the rounding-noise floor (old with another global-attention split shape): KL,
top-20 logit differences, top-1 flips and their margins.
usage: PYTHONPATH=. python tools/decode_ab.py N_TOKENS OLD_KERN_PY [GEN] [ROUNDS]"""
import glob, os, sys, time, importlib.util
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")  # as the server
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100000")
import mlx.core as mx
from mlx_vlm.utils import load
from fastink import prefill_attn, kern as K
import fastink.engine as E

N = int(sys.argv[1]); GEN = int(sys.argv[3]) if len(sys.argv) > 3 else 128
ROUNDS = int(sys.argv[4]) if len(sys.argv) > 4 else 4
spec = importlib.util.spec_from_file_location("kern_old", sys.argv[2])
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
_old_kernel = old.kernel
# MLX caches compiled kernels by name: the reference's kernels need their own names
old.kernel = lambda name, *a: _old_kernel("old_" + name, *a)


class Variant:
    """A kern module with some functions replaced (the engine calls kernels as E.K.<name>)."""
    def __init__(self, base, **over):
        self.base, self.over = base, over

    def __getattr__(self, k):
        return self.over[k] if k in self.over else getattr(self.base, k)


model, proc = load("models/mlx4"); lm = model.language_model; tok = proc.tokenizer
mx.set_cache_limit(2 << 30)
eng = E.Engine(lm, max_ctx=N + 8192)  # before the fp16 switch: the engine keeps the bf16 weights
lm.set_dtype(mx.float16, predicate=lambda d: d == mx.bfloat16)
prefill_attn.install()
Lc = type(lm.model.layers[0]); orig = Lc.__call__
def layer_call(layer, x, *a, **k):
    out = orig(layer, x, *a, **k)
    if x.shape[1] > 1: mx.eval(out)
    return out
Lc.__call__ = layer_call
files = sorted(glob.glob(".venv/lib/python3.12/site-packages/mlx_vlm/**/*.py", recursive=True))
corpus = tok.encode("\n\n".join(open(f).read() for f in files), add_special_tokens=False)
text = tok.decode(corpus[:N - 60]) + "\n\nDescribe in detail what the code above does."
ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                         add_generation_prompt=True, reasoning_effort="low"))
from fastink.prefix_cache import make_cache
cache = make_cache(lm, 8); t = time.time()
for p in range(0, len(ids) - 1, 1024):
    lm(mx.array([ids[p:min(p + 1024, len(ids) - 1)]]), cache=cache, skip_logits=True)
    mx.eval([c.state for c in cache])
print(f"prompt {len(ids)} tokens, prefill {time.time() - t:.0f}s", flush=True)
last = mx.array([ids[-1]], mx.int32)
res = {"old": [], "new": []}; outs = {}
for i in range(ROUNDS * 2 + 1):
    name = ("old", "new")[i % 2]
    E.K = old if name == "old" else K
    eng.load_cache(cache, reserve=GEN + 64)
    ny = eng.next_token(last); mx.async_eval(ny); toks = []
    t = time.perf_counter()
    for _ in range(GEN):
        cur = ny; ny = eng.next_token(cur); mx.async_eval(ny); toks.append(cur.item())
    dt = time.perf_counter() - t
    if i > 0:  # first block: warm-up / kernel compile
        res[name].append(GEN / dt)
    outs.setdefault(name, toks)
same = sum(a == b for a, b in zip(outs["old"], outs["new"]))
for k, v in res.items():
    print(f"{k}: {sorted(v)[len(v) // 2]:.1f} tok/s median  {['%.1f' % x for x in v]}", flush=True)
print(f"greedy tokens identical old/new: {same}/{GEN} (first divergence at {next((j for j, (a, b) in enumerate(zip(outs['old'], outs['new'])) if a != b), GEN)})")

# teacher-forced on old's tokens: KL(old || x), the largest difference among old's top-20 logits,
# and where the top-1 differs, how close old's own top two were. "old/shape" is the old kernel with
# another split shape: the same arithmetic summed in another order, i.e. the rounding-noise floor.
def tf_logits(mod):
    E.K = mod
    eng.load_cache(cache, reserve=GEN + 64)
    out = []
    for tk in [ids[-1]] + outs["old"][:-1]:
        lo = eng.step(mx.array([tk], mx.int32)).astype(mx.float32)
        mx.eval(lo)
        out.append(lo)
    return out


def old_shape(*a, nsg=4, keys_per_split=256, max_splits=128):
    return old.attention_split_qg(*a, nsg=4 if nsg == 2 else 2, keys_per_split=2 * keys_per_split)


ref = tf_logits(old)
for name, mod in (("new", K), ("old/shape", Variant(old, attention_split_qg=old_shape))):
    kl, dtop, flips = [], [], []
    for j, (a, b) in enumerate(zip(ref, tf_logits(mod))):
        la, lb = a - mx.logsumexp(a), b - mx.logsumexp(b)
        kl.append(mx.sum(mx.exp(la) * (la - lb)).item())
        top = mx.argsort(a)[-20:]
        dtop.append(mx.abs(a[top] - b[top]).max().item())
        if mx.argmax(a).item() != mx.argmax(b).item():
            t2 = mx.sort(a)[-2:]
            flips.append((j, (t2[1] - t2[0]).item()))
    kl.sort(); dtop.sort()
    print(f"teacher-forced {name:9s} vs old: KL median {kl[len(kl) // 2]:.1e} max {kl[-1]:.1e}; "
          f"top-20 logit |d| median {dtop[len(dtop) // 2]:.3f} max {dtop[-1]:.3f}; top-1 differs at {len(flips)}/{GEN}"
          + "".join(f"; step {j} (old top-2 margin {m:.3f})" for j, m in flips), flush=True)
E.K = K
