"""How prefill waits for each decoder layer: time and peak memory per chunk, at a given depth.
MLX allocates a layer's buffers when the CPU encodes it and frees them when the GPU finishes, so
how far the CPU runs ahead of the GPU sets the peak. Modes (server.py layer_call):
  sync   wait for every layer (the server's mode for chunks >= INK_PREFILL_LOOKAHEAD_BELOW)
  la1    commit each layer, wait for the one before it (the server's mode for shorter chunks)
  la2..  wait for the layer k back
  async  never wait (the server before 2026-12-02): can run the GPU out of memory past ~200 tokens
Peak is MLX peak memory above active memory before the chunk. Server-like setup: fp16 prefill,
fused attention, wired memory, unbounded command buffers, vision tower freed.
usage: PYTHONPATH=. python tools/prefill_lookahead.py DEPTH T1,T2,.. MODE1,MODE2,..
  modes alternate per repetition (REPS=5) and the context grows as it runs, so compare within a row.
  ALT=1: alternate the chunk sizes instead, in the first mode (e.g. 1024,2048 sync).
example: PYTHONPATH=. python tools/prefill_lookahead.py 16384 8,128,212,384 sync,la1,la2"""
import os
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "100000")
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100000")
import sys, glob, time, statistics
import mlx.core as mx
from mlx_vlm.utils import load
from mlx_vlm.models.inkling2 import language as L2
from fastink import prefill_attn
from fastink.prefix_cache import make_cache

D = int(sys.argv[1]); Ts = [int(x) for x in sys.argv[2].split(",")]; modes = sys.argv[3].split(",")
REPS = int(os.environ.get("REPS", 5))
model, proc = load("models/mlx4")
mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
mx.set_cache_limit(2 << 30)
lm = model.language_model; tok = proc.tokenizer; del model; import gc; gc.collect()
lm.set_dtype(mx.float16, predicate=lambda d: d == mx.bfloat16)
prefill_attn.install()
MODE = ["sync"]; pend = []
orig = L2.DecoderLayer.__call__

def layer_call(layer, x, *a, **k):
    out = orig(layer, x, *a, **k)
    n = x.shape[1]
    if n == 1:
        return out
    m = MODE[0]
    if m == "sync":
        mx.eval(out)
    elif m == "async":
        mx.async_eval(out)
    else:
        mx.async_eval(out); pend.append(out)
        if len(pend) > int(m[2:]):
            mx.eval(pend.pop(0))
    return out
L2.DecoderLayer.__call__ = layer_call

files = sorted(glob.glob(".venv/lib/python3.12/site-packages/mlx_vlm/**/*.py", recursive=True))
ids = tok.encode("\n\n".join(open(f).read() for f in files), add_special_tokens=False)
cache = make_cache(lm, 8); pos = 0
for c in cache:
    if isinstance(c[0], prefill_attn.QSinkCache):
        c[0].reserve(D + 4096)

def run(n, last=True):
    global pos
    out = lm(mx.array([ids[pos:pos + n]]), cache=cache, skip_logits=True, return_hidden=last)
    if last:
        h = out.hidden_states[0][:, -1:]
        mx.eval(lm._logits_from_norm(lm.model.norm(h))[0, -1])
    else:
        mx.eval([c.state for c in cache])
    pend.clear()
    pos += n

while pos < D:
    run(min(1024, D - pos), last=False)
mx.clear_cache()
print(f"depth {pos}, active {mx.get_active_memory()/2**30:.2f} GiB", flush=True)
if os.environ.get("ALT"):
    res = {t: ([], []) for t in Ts}
    for r in range(REPS + 1):
        for t in Ts:
            MODE[0] = modes[0]
            mx.clear_cache(); base = mx.get_active_memory(); mx.reset_peak_memory()
            t0 = time.perf_counter(); run(t); dt = time.perf_counter() - t0
            if r:
                res[t][0].append(dt); res[t][1].append((mx.get_peak_memory() - base) / 2**30)
        print(f"  rep {r} depth {pos}", flush=True)
    for t, v in res.items():
        print(f"T {t:5d} {modes[0]}: {statistics.median(v[0])*1e3:6.0f} ms = {statistics.median(v[0])/t*1e6:6.0f} us/token, peak +{max(v[1]):.2f} GiB", flush=True)
    sys.exit()
for t in Ts:
    res = {m: ([], []) for m in modes}
    for r in range(REPS + 1):
        for m in modes:
            MODE[0] = m
            mx.clear_cache(); base = mx.get_active_memory(); mx.reset_peak_memory()
            t0 = time.perf_counter(); run(t); dt = time.perf_counter() - t0
            if r:
                res[m][0].append(dt); res[m][1].append((mx.get_peak_memory() - base) / 2**30)
    print(f"T {t:5d}: " + "  ".join(f"{m} {statistics.median(v[0])*1e3:5.0f} ms {max(v[1]):5.2f} GiB" for m, v in res.items()), flush=True)
