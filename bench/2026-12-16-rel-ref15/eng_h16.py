"""rel-ref15 stage B: the release engine on a depth-D prefix of e2a's prompt, recording each step's logprob hash.

The release server's path in-process, as rel-e2's e2b_srv.py: fastink.server_q4.Worker(MODEL, 524,288, the server's
options, --elastic), one fresh greedy request of G tokens. Two changes, both for the record and neither in the
arithmetic:
- Worker.spec_on = False, so the request decodes on the plain path (the MTP path's tokens are equal by the exactness
  gates, but its logprobs come from verify rows and the session's hook is on the plain sampler);
- the session's lp_hook hashes every sampler call's logprobs (h16 of the bf16 vector, top-5, top-2 margin) with its
  cache offset, one step late (Amendment 3); this forces a host copy per step, so the run's timings are not release
  timings.
Rows: start, loaded, prompt, pre, step (p = offset - N: h16, tok (the yielded token), argmax, top_ids, top_lp,
margin), done (tokens, sha, the elastic events, MLX peak, swap-outs).
usage (run_b.sh-style launcher, via q4_run.py): eng_h16.py --depth D --gen G --out OUT.jsonl
"""
import argparse
import gc
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--depth", type=int, required=True)
ap.add_argument("--gen", type=int, required=True)
ap.add_argument("--out", required=True)
A = ap.parse_args()
OUT = A.out
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # the repository root
MODEL = "models/qwen4-ext-il"
sys.path.insert(0, REPO)
D_FULL = 522240
MAX_CTX = 524288
PROMPT_SHA_512 = "b6a472c9fdfe8311a4fa22436633b193ae0f158eb3d0429930d42debaedac179"


def out(kind, **row):
    row = {"kind": kind, "t": round(time.time(), 3), **row}
    with open(OUT, "a") as f:
        f.write(json.dumps(row, default=str) + "\n")
    print(json.dumps(row, default=str)[:600], flush=True)


def vm_swapouts():
    s = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    return int(s.split("Swapouts:")[1].split(".")[0])


def sha(b):
    return hashlib.sha256(b).hexdigest()


import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from fastink import server_q4  # noqa: E402
from fastq4 import elastic, memstat  # noqa: E402


def h16(a):
    if a.dtype == mx.bfloat16:
        a = a.view(mx.uint16)
    return hashlib.sha256(np.array(a).tobytes()).hexdigest()[:16]


SRC = ("fastink/server_q4.py", "fastq4/elastic.py", "fastq4/session.py", "fastq4/poolload.py", "fastq4/offload2.py",
       "fastq4/offload2_io.c", "fastq4/stack.py", "fastq4/kvprealloc.py")
out("start", depth=A.depth, gen=A.gen, MAX_CTX=MAX_CTX, mlx=mx.__version__, swapouts=vm_swapouts(), sys=memstat.system(),
    git=subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    src={p: sha(open(os.path.join(REPO, p), "rb").read())[:16] for p in SRC},
    env={k: v for k, v in os.environ.items() if k.startswith(("MLX_", "Q4_"))},
    planner={k: getattr(elastic, k) for k in ("RESERVE", "PF_TRANSIENT", "PF_SLOPE", "DEC_TRANSIENT", "FIRST_PREFILL",
                                              "O_FIXED", "O_INSTALL", "KV_ROW", "REC", "HEAD_BYTES", "K_MAX")})
opts = {"share": None, "slots": 2, "cache_bytes": 512 * 2**20, "effort": "none", "effort_cap": "medium",
        "keepalive": 600, "elastic": True, "predictor": server_q4.NO_PREDICTOR}   # Amendment 3: the public default
t0 = time.perf_counter()
W = server_q4.Worker(MODEL, MAX_CTX, opts)
W.spec_on = False
gc.collect()
out("loaded", s=round(time.perf_counter() - t0, 1), active=mx.get_active_memory(), peak=mx.get_peak_memory(),
    swapouts=vm_swapouts(), sys=memstat.system(), proc=memstat.proc(), info=W.load_info)


class Rec:
    rows = []

    def event(self, kind, **f):
        self.rows.append({"kind": kind, **f})


W.rec = Rec()

import mlx_vlm  # noqa: E402

proc = W.slots[0].proc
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
fsha = sha(np.asarray(full, np.int64).tobytes())
ids = full[:A.depth]
del full
N = len(ids)
out("prompt", depth=N, full_equal_e2a=fsha == PROMPT_SHA_512, sha=sha(np.asarray(ids, np.int64).tobytes()), first=ids[:8])
if fsha != PROMPT_SHA_512 or N != A.depth:
    out("abort", reason="prompt differs from e2a's construction")
    sys.stdout.flush()
    os._exit(2)

STEPS = []
PEND = []   # Amendment 3: (lp, off) still lazy, in call order


def rec(lp, off):
    v = lp.reshape(-1)          # the sampler gets (1, V); same bytes as stock's squeezed (V,)
    top = mx.argsort(-v.astype(mx.float32))[:5]
    tv = [float(x) for x in np.array(v[top].astype(mx.float32))]
    STEPS.append({"p": int(off) - N, "h16": h16(v), "dtype": str(v.dtype), "shape": list(lp.shape),
                  "argmax": int(mx.argmax(v).item()),
                  "top_ids": [int(x) for x in np.array(top)], "top_lp": tv, "margin": round(tv[0] - tv[1], 6)})


def hook(lp, off):
    # Amendment 3: the sampler runs while step k's graph is built, before token k-1 is yielded and the gated n-gram
    # row for it is published, so evaluating lp here stalls the GPU gate (it timed out, raw/bc). Step k-1's row has
    # been published by the time step k is built: hash that one now and keep step k lazy.
    if PEND:
        rec(*PEND.pop())
    PEND.append((lp, off))


for s in W.slots:
    s.lp_hook = hook

toks, ts = [], []


def emit(t):
    ts.append(time.perf_counter())
    toks.append(int(t))
    return True


gc.collect()
out("pre", swapouts=vm_swapouts(), sys=memstat.system(), proc=memstat.proc(), active=mx.get_active_memory())
err, res = None, None
tq = time.perf_counter()
try:
    res = W.submit(ids, {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "max_tokens": A.gen, "seed": None}, emit)
except Exception as ex:  # noqa: BLE001 - recorded
    err = repr(ex)[:1500]
t_end = time.perf_counter()
for lp, off in PEND:             # the last built step(s): hash only those whose token was yielded
    if 0 <= int(off) - N < len(toks):
        rec(lp, off)
PEND.clear()
for r in STEPS:
    if 0 <= r["p"] < len(toks):
        r["tok"] = toks[r["p"]]
    out("step", **r)
ev = [r for r in W.rec.rows if r["kind"] == "elastic"]
out("done", err=err, res=res, n=len(toks), toks=toks, tok_sha256=sha(np.asarray(toks, np.int64).tobytes()),
    hook_calls=len(STEPS), hook_ps=[STEPS[0]["p"], STEPS[-1]["p"]] if STEPS else None,
    argmax_equal_tok=sum(r.get("tok") == r["argmax"] for r in STEPS),
    ttft_wall_s=round(ts[0] - tq, 3) if ts else None, total_s=round(t_end - tq, 3), elastic=ev,
    stats=dict(elastic.STATS), off_C=None if W.off is None else int(W.off.C), head=W.slots[0].g is not None,
    mlx_peak=mx.get_peak_memory(), active=mx.get_active_memory(), swapouts=vm_swapouts(), sys=memstat.system(),
    proc=memstat.proc())
sys.stdout.flush()
os._exit(0 if err is None else 1)
