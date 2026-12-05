"""Long-context KV-format check: one prefill, then for each format decode greedily,
time it, and compare against the bf16 run (teacher-forced top-1 agreement).
usage: kv_bench.py N_TOKENS [GEN] [formats]"""
import glob, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mlx.core as mx
from mlx_vlm.utils import load
from fastink import prefill_attn
import fastink.engine as E

N = int(sys.argv[1]); GEN = int(sys.argv[2]) if len(sys.argv) > 2 else 200
fmts = (sys.argv[3] if len(sys.argv) > 3 else "bf16,k8v8,k8v4").split(",")
model, proc = load("models/mlx4"); lm = model.language_model; tok = proc.tokenizer
mx.set_cache_limit(2 << 30)
prefill_attn.install()
Lc = type(lm.model.layers[0]); orig = Lc.__call__
def layer_call(layer, x, *a, **k):
    out = orig(layer, x, *a, **k)
    if x.shape[1] > 1: mx.eval(out)
    return out
Lc.__call__ = layer_call
files = sorted(glob.glob(".venv/lib/python3.12/site-packages/mlx_vlm/**/*.py", recursive=True))
corpus = tok.encode("\n\n".join(open(f).read() for f in files), add_special_tokens=False)
needle = "\n# NOTE: the internal build codename for this release is 'violet-otter-4127'.\n"
q = "\n\nWhat is the internal build codename mentioned in a NOTE comment in the code above? Answer with just the codename."
budget = N - len(tok.encode(needle + q)) - 40
half = budget // 2
text = tok.decode(corpus[:half]) + needle + tok.decode(corpus[half:budget])
ids = tok.encode(tok.apply_chat_template([{"role": "user", "content": text + q}], tokenize=False,
                                         add_generation_prompt=True, reasoning_effort="low"))
print("prompt tokens", len(ids), flush=True)
cache = lm.make_cache(); t = time.time()
for p in range(0, len(ids) - 1, 1024):
    lm(mx.array([ids[p:min(p + 1024, len(ids) - 1)]]), cache=cache, skip_logits=True)
    mx.eval([c.state for c in cache])
print(f"prefill {time.time() - t:.0f}s", flush=True)
last = mx.array([ids[-1]], mx.int32)
ref = None
for f in fmts:
    os.environ["INK_KV"] = f
    eng = E.Engine(lm, max_ctx=N + 4096)
    mx.clear_cache(); mx.reset_peak_memory()
    eng.load_cache(cache, reserve=GEN + 64)
    kvb = sum(v[k].nbytes for v in eng.vis if v["glob"] for k in ("kc", "vc", "ks", "vs") if k in v)
    toks, agree = [], 0
    y = last
    # free-running greedy (for speed + text), then teacher-forced agreement vs bf16
    y = last; ny = eng.next_token(y); mx.async_eval(ny)
    t = time.perf_counter()
    for i in range(GEN):
        cur = ny; ny = eng.next_token(cur); mx.async_eval(ny); toks.append(cur.item())
    dt = time.perf_counter() - t
    if ref is None:
        ref = toks
    else:
        eng.load_cache(cache, reserve=GEN + 64)
        prev = last
        for i in range(GEN):
            agree += int(eng.next_token(prev).item() == ref[i])
            prev = mx.array([ref[i]], mx.int32)
    txt = tok.decode(toks)
    print(f"[{f}] decode {GEN/dt:.1f} tok/s | global KV {kvb/2**30:.2f} GiB | peak {mx.get_peak_memory()/1e9:.1f} GB"
          + (f" | top1 agree vs bf16 {agree}/{GEN}" if agree or ref is not toks else "")
          + f" | needle {'FOUND' if '4127' in txt else 'missing'}", flush=True)
    print("   ", repr(txt[-160:]), flush=True)
    del eng; mx.clear_cache()
