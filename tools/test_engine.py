"""Engine decode vs mlx-vlm decode on the real model, teacher-forced on mlx-vlm's tokens:
prints logit differences for a few steps and the top-1 agreement over N steps.
usage: python tools/test_engine.py [N=32]      (loads the ~16 GB model)"""
import os, sys, time
import mlx.core as mx
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mlx_vlm.utils import load
from fastink.engine import Engine
model, proc = load("models/mlx4")
lm = model.language_model
tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
text = tok.apply_chat_template([{"role": "user", "content": "Explain in detail how a transformer language model generates text, step by step."}], tokenize=False, add_generation_prompt=True)
ids = mx.array([tok.encode(text)])
cache = lm.make_cache()
out = lm(ids, cache=cache); y = mx.argmax(out.logits[0, -1]); mx.eval(y)
eng = Engine(lm, max_ctx=4096)
eng.load_cache(cache)
print("loaded, pos", eng.pos)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 32
ref_t, eng_t = [], []
yr = y.reshape(1, 1); ye = y.astype(mx.int32).reshape(1)
for i in range(N):
    lr = lm(yr, cache=cache).logits[0, -1].astype(mx.float32)
    le = eng.step(ye)
    mx.eval(lr, le)
    if i < 3 or i == N - 1:
        d = mx.abs(lr - le)
        print(i, "maxdiff", d.max().item(), "mean", d.mean().item(), "ref top", mx.argmax(lr).item(), "eng top", mx.argmax(le).item())
    # teacher-force both on reference token
    yr = mx.argmax(lr).reshape(1, 1); ye = yr.astype(mx.int32).reshape(1)
    ref_t.append(yr.item()); eng_t.append(mx.argmax(le).item())
print("top1 agreement (teacher forced):", sum(a == b for a, b in zip(ref_t, eng_t)), "/", N)
print(repr(tok.decode(ref_t)))
