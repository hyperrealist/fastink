"""Quantized-prefill cache vs bf16 prefill cache: logits, decode agreement, peak memory, prefix reuse.
usage: qprefill_test.py N [GEN]"""
import os, sys, time
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100000")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mlx.core as mx
from mlx_vlm.utils import load
from fastink import prefill_attn, engine as E

N = int(sys.argv[1]); GEN = int(sys.argv[2]) if len(sys.argv) > 2 else 64
model, proc = load("models/mlx4"); lm = model.language_model; tok = proc.tokenizer
mx.set_cache_limit(2 << 30); prefill_attn.install()
Lc = type(lm.model.layers[0]); orig = Lc.__call__
def layer_call(layer, x, *a, **k):
    out = orig(layer, x, *a, **k)
    if x.shape[1] > 1: mx.eval(out)
    return out
Lc.__call__ = layer_call
src = open(E.__file__.replace("engine.py", "kern.py")).read()
ids = tok.encode(src)
while len(ids) < N + 512: ids = ids + ids
eng = E.Engine(lm, max_ctx=max(131072, N + 4096))

def prefill(cache, ids, start=0):
    pos = start
    while pos < len(ids):
        ch = ids[pos:pos + 1024]; last = pos + len(ch) == len(ids)
        out = lm(mx.array([ch]), cache=cache, skip_logits=True, return_hidden=last)
        if last:
            h = out.hidden_states[0][:, -1:]
            lg = lm._logits_from_norm(lm.model.norm(h))[0, -1, :eng.vocab].astype(mx.float32); mx.eval(lg)
        else:
            mx.eval([c.state for c in cache])
        pos += len(ch)
    return lg

def run(vb_cache, ids, cache=None, start=0):
    eng.vis = None; mx.clear_cache(); mx.reset_peak_memory()
    if cache is None:
        cache = prefill_attn.make_cache(lm, vb_cache)
    t = time.time(); lg = prefill(cache, ids, start); tp = time.time() - t
    pk_pf = mx.get_peak_memory() / 1e9
    eng.load_cache(cache, reserve=GEN + 8)
    toks = [mx.argmax(lg).item()]; t = time.time()
    for _ in range(GEN - 1):
        toks.append(mx.argmax(eng.step(mx.array([toks[-1]], mx.int32))).item())
    td = time.time() - t
    return cache, lg, toks, tp, pk_pf, mx.get_peak_memory() / 1e9, (GEN - 1) / td

p = ids[:N]
c0, lg0, t0, tp, pp, pk, tps = run(16, p)
del c0; eng.vis = None; mx.clear_cache()
print(f"bf16 prefill cache : prefill {tp:6.1f}s peak(prefill) {pp:.2f} GB peak(all) {pk:.2f} GB decode {tps:.1f} tok/s")
c1, lg1, t1, tp, pp, pk, tps = run(eng.vb, p)
agree = sum(a == b for a, b in zip(t0, t1))
print(f"quant prefill cache: prefill {tp:6.1f}s peak(prefill) {pp:.2f} GB peak(all) {pk:.2f} GB decode {tps:.1f} tok/s"
      f" | max|dlogit| {mx.abs(lg0 - lg1).max().item():.3f} top1 {mx.argmax(lg0).item()}/{mx.argmax(lg1).item()}"
      f" | greedy prefix agree {next((i for i, (a, b) in enumerate(zip(t0, t1)) if a != b), GEN)}/{GEN}, same {agree}/{GEN}")
if os.environ.get("SKIP_REUSE"): sys.exit()
# prefix reuse: extend the same quantized cache (engine has written decode rows past offset)
ext = ids[:N + 512]
_, lg2, t2, tp, *_ = run(eng.vb, ext, cache=c1, start=N)
_, lg3, t3, *_ = run(eng.vb, ext)
print(f"prefix reuse: extend 512 in {tp:.1f}s | reuse vs fresh max|dlogit| {mx.abs(lg2 - lg3).max().item():.4f}"
      f" same tokens {sum(a == b for a, b in zip(t2, t3))}/{GEN}")
