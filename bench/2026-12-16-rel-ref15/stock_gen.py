"""rel-ref15 validation arm: stock mlx-vlm 0.8.3 generate on a depth-D prefix of e2a's prompt (no fastq4).

The way every stock reference arm since Dec 9 ran (mtp0, idxtie): load(..., trust_remote_code=True), then
stream_generate(model, proc, "", input_ids=mx.array([ids]), temperature=0.0, max_tokens=G). Per step: the token and
h16 of r.logprobs (hashed after the loop, as mtp0: no host copy per token), top-5 ids and logprobs.
usage: stock_gen.py --depth D --gen G --out OUT.jsonl     (the tokens file for ref_driver.py is OUT's done row)
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

import mlx.core as mx
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--depth", type=int, required=True)
ap.add_argument("--gen", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="models/qwen4-ext-il")
A = ap.parse_args()
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository root
os.chdir(REPO)
PROMPT_SHA_512 = "b6a472c9fdfe8311a4fa22436633b193ae0f158eb3d0429930d42debaedac179"
D_FULL = 522240


def out(kind, **row):
    row = {"kind": kind, "t": round(time.time(), 3), **row}
    with open(A.out, "a") as f:
        f.write(json.dumps(row, default=str) + "\n")
    print(json.dumps(row, default=str)[:400], flush=True)


def h16(a):
    if a.dtype == mx.bfloat16:
        a = a.view(mx.uint16)
    return hashlib.sha256(np.array(a).tobytes()).hexdigest()[:16]


def swapouts():
    s = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    return int(s.split("Swapouts:")[1].split(".")[0])


import mlx_vlm  # noqa: E402
from mlx_vlm import load  # noqa: E402
from mlx_vlm.generate.dispatch import stream_generate  # noqa: E402

out("start", depth=A.depth, gen=A.gen, model=A.model, mlx=mx.__version__, mlx_vlm=mlx_vlm.__version__,
    swapouts=swapouts(), env={k: v for k, v in os.environ.items() if k.startswith(("MLX_", "Q4_"))},
    git=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
t0 = time.perf_counter()
model, proc = load(A.model, trust_remote_code=True)
out("loaded", s=round(time.perf_counter() - t0, 1), active=mx.get_active_memory(), peak=mx.get_peak_memory(),
    swapouts=swapouts())

tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
paths = sorted(glob.glob(os.path.join(os.path.dirname(mlx_vlm.__file__), "**", "*.py"), recursive=True))
text, n = [], 0
for f in paths:
    text.append(open(f, errors="replace").read())
    n += len(text[-1])
    if n > 4 * (D_FULL + 5000) + 400_000:
        break
corpus = tok.encode("\n\n".join(text), add_special_tokens=False)
full = [int(x) for x in corpus[5000:5000 + D_FULL]]
del corpus, text
full_sha = hashlib.sha256(np.asarray(full, np.int64).tobytes()).hexdigest()
ids = full[:A.depth]
del full
out("prompt", depth=len(ids), full_equal_e2a=full_sha == PROMPT_SHA_512,
    sha=hashlib.sha256(np.asarray(ids, np.int64).tobytes()).hexdigest(), first=ids[:8])
if full_sha != PROMPT_SHA_512:
    out("abort", reason="prompt differs from e2a's construction")
    sys.stdout.flush()
    os._exit(2)

toks, lps, ts = [], [], []
mx.reset_peak_memory()
tq = time.perf_counter()
for r in stream_generate(model, proc, "", input_ids=mx.array([ids]), temperature=0.0, max_tokens=A.gen):
    ts.append(time.perf_counter())
    toks.append(int(r.token))
    lps.append(r.logprobs)
peak = mx.get_peak_memory()
rows = []
for p, lp in enumerate(lps):
    top = mx.argsort(-lp.astype(mx.float32))[:5]
    tv = [float(x) for x in np.array(lp[top].astype(mx.float32))]
    rows.append({"p": p, "h16": h16(lp), "dtype": str(lp.dtype), "shape": list(lp.shape), "tok": toks[p],
                 "top_ids": [int(x) for x in np.array(top)], "top_lp": tv, "margin": round(tv[0] - tv[1], 6)})
for r in rows:
    out("step", **r)
out("done", n=len(toks), toks=toks, tok_sha256=hashlib.sha256(np.asarray(toks, np.int64).tobytes()).hexdigest(),
    ttft_s=round(ts[0] - tq, 3) if ts else None, peak_gb=round(peak / 1e9, 3), swapouts=swapouts())
sys.stdout.flush()
os._exit(0)
