import sys, time, argparse
import mlx.core as mx
from mlx_vlm.utils import load

from fastq4 import paths

PROMPT = "Explain in detail how a transformer language model generates text, step by step."

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=paths.model("mlx4"))
    ap.add_argument("--patch", default="")
    ap.add_argument("-n", type=int, default=128)
    a = ap.parse_args()
    model, proc = load(a.model)
    lm = model.language_model
    tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
    text = tok.apply_chat_template([{"role": "user", "content": PROMPT}], tokenize=False, add_generation_prompt=True)
    ids = mx.array([tok.encode(text)])
    def run(n):
        cache = lm.make_cache()
        out = lm(ids, cache=cache); y = mx.argmax(out.logits[:, -1], -1)[:, None]; mx.eval(y)
        toks = [y.item()]
        t0 = time.perf_counter()
        nxt = lm(y, cache=cache); ny = mx.argmax(nxt.logits[:, -1], -1)[:, None]; mx.async_eval(ny)
        for i in range(n - 1):
            y = ny
            nxt = lm(y, cache=cache); ny = mx.argmax(nxt.logits[:, -1], -1)[:, None]; mx.async_eval(ny)
            toks.append(y.item())
        dt = time.perf_counter() - t0
        return toks, (n - 1) / dt
    ref = None
    if a.patch:
        ref, tps0 = run(a.n); print(f"reference: {tps0:.2f} tok/s")
        for p in a.patch.split(","):
            __import__(f"fastink.{p}", fromlist=["apply"]).apply()
    run(8)
    toks, tps = run(a.n)
    print(f"{'patched' if a.patch else 'reference'}: {tps:.2f} tok/s  prompt={ids.shape[1]} tokens")
    if ref:
        same = next((i for i, (p, q) in enumerate(zip(ref, toks)) if p != q), len(toks))
        print(f"greedy agreement: first {same}/{len(toks)} tokens identical")
    print(repr(tok.decode(toks)[:300]))

if __name__ == "__main__":
    main()
