import sys, time
import mlx.core as mx
sys.path.insert(0, ".")
from mlx_vlm.utils import load
from fastink.engine import Engine
model, proc = load("models/mlx4")
lm = model.language_model
tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
text = tok.apply_chat_template([{"role": "user", "content": "Explain in detail how a transformer language model generates text, step by step."}], tokenize=False, add_generation_prompt=True)
ids = mx.array([tok.encode(text)])
cache = lm.make_cache()
out = lm(ids, cache=cache); y = mx.argmax(out.logits[0, -1]).astype(mx.int32).reshape(1); mx.eval(y)
eng = Engine(lm, max_ctx=4096)
eng.load_cache(cache)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 128
# graph-build timing
t0 = time.perf_counter(); lg = eng.step(y); t1 = time.perf_counter(); mx.eval(lg); t2 = time.perf_counter()
print(f"build {1e3*(t1-t0):.2f} ms  gpu-wait {1e3*(t2-t1):.2f} ms")
toks = []
ny = eng.next_token(y); mx.async_eval(ny)
t0 = time.perf_counter()
for i in range(N):
    cur = ny
    ny = eng.next_token(cur); mx.async_eval(ny)
    toks.append(cur.item())
dt = time.perf_counter() - t0
print(f"engine: {N/dt:.2f} tok/s")
print(repr(tok.decode(toks)[:400]))
