"""Long-context demonstration and benchmark on fastink's release path (rel-v001 README section 2.3).

The server's Worker in-process (fastink.server_q4.Worker, the options serve_q4.sh gives: --elastic, two slots,
--predictor none, max context 524,288), one fresh request, greedy. The prompt is one user turn rendered by the
server's own chat dialect (OpenAI, reasoning effort "none"):

  <document> mlx-vlm's own .py files (sorted, concatenated, cut to fit) with one passphrase sentence inserted at 37 %
  </document> + a question: the passphrase on the first line, then a ~300-word overview of the code.

mlx-vlm 0.8.3 is pinned in requirements-qwen4.txt, so anyone with that environment and the model builds the same
prompt (its SHA-256 is recorded). Rows (OUT.jsonl): start, loaded, prompt, done (the reply, retrieval check, TTFT,
prefill tok/s, decode tok/s, ITL, MLX peak, process footprint and SSD bytes, swap-outs, the elastic events, the
expert pool's counters).

usage (repository root):
  .venv-qwen4/bin/python scripts/q4_run.py bench/2026-12-17-rel-v001/longctx.py --tokens 131072 --gen 1024 --out OUT.jsonl
"""
import argparse
import gc
import glob
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--tokens", type=int, required=True, help="prompt tokens after templating (upper bound)")
ap.add_argument("--gen", type=int, default=1024, help="max reply tokens")
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="models/qwen4-ext-il")
ap.add_argument("--max-ctx", type=int, default=524288)
ap.add_argument("--predictor", default="none", choices=("none", "rt8_lmap"))
ap.add_argument("--seed", type=int, default=17, help="passphrase draw")
A = ap.parse_args()
if A.tokens + A.gen > A.max_ctx:
    sys.exit(f"--tokens + --gen ({A.tokens + A.gen}) exceeds --max-ctx {A.max_ctx}")

REPO = os.path.dirname(os.path.abspath(__file__))
while not os.path.isdir(os.path.join(REPO, "fastq4")):
    REPO = os.path.dirname(REPO)
    if REPO == "/":
        sys.exit("run from inside the fastink repository")
os.chdir(REPO)
sys.path.insert(0, REPO)
OUT = os.path.abspath(A.out)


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
import mlx_vlm  # noqa: E402
import numpy as np  # noqa: E402

from fastink import server_q4  # noqa: E402
from fastink.server import canonicalize_messages  # noqa: E402
from fastq4 import elastic, memstat  # noqa: E402

try:
    import importlib.metadata as md
    versions = {p: md.version(p) for p in ("mlx", "mlx-metal", "mlx-vlm", "transformers", "numpy")}
except Exception:  # noqa: BLE001
    versions = {}
git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
SRC = ("fastink/server_q4.py", "fastq4/elastic.py", "fastq4/session.py", "fastq4/poolload.py", "fastq4/offload2.py",
       "fastq4/offload2_io.c", "fastq4/stack.py", "fastq4/generate.py")
out("start", args=vars(A), git=git, src={p: sha(open(p, "rb").read())[:16] for p in SRC}, versions=versions,
    macos=platform.mac_ver()[0], device=mx.device_info(), swapouts=vm_swapouts(), sys=memstat.system(),
    env={k: v for k, v in os.environ.items() if k.startswith(("MLX_", "Q4_"))})

opts = {"share": None, "slots": 2, "cache_bytes": 512 * 2**20, "effort": "none", "effort_cap": "medium",
        "keepalive": 600, "elastic": True,
        "predictor": server_q4.NO_PREDICTOR if A.predictor == "none" else server_q4.predictor_assets(None)}
t0 = time.perf_counter()
W = server_q4.Worker(A.model, A.max_ctx, opts)
gc.collect()
out("loaded", s=round(time.perf_counter() - t0, 1), active=mx.get_active_memory(), peak=mx.get_peak_memory(),
    swapouts=vm_swapouts(), sys=memstat.system(), proc=memstat.proc(), info=W.load_info)


class Rec:
    rows = []

    def event(self, kind, **f):
        self.rows.append({"kind": kind, **f})


W.rec = Rec()

# ---- the prompt -----------------------------------------------------------------------------------------------------
tok = W.tok
paths = sorted(glob.glob(os.path.join(os.path.dirname(mlx_vlm.__file__), "**", "*.py"), recursive=True))
corpus_text = "\n\n".join(open(f, errors="replace").read() for f in paths)
corpus = tok.encode(corpus_text, add_special_tokens=False)
del corpus_text
rng = random.Random(A.seed)
ADJ = ["amber", "brisk", "cobalt", "dusky", "frosted", "gilded", "hollow", "ivory", "jagged", "lunar", "misty",
       "noble", "opal", "quiet", "russet", "silver", "tawny", "velvet", "woven", "zealous"]
ANIMAL = ["badger", "condor", "dormouse", "egret", "ferret", "gecko", "heron", "ibex", "jackal", "kestrel", "lemur",
          "marmot", "narwhal", "ocelot", "pangolin", "quokka", "raven", "stoat", "tapir", "wombat"]
PASS = f"{rng.choice(ADJ)}-{rng.choice(ANIMAL)}-{rng.randint(1000, 9999)}"
NEEDLE = f'\n# NOTE FOR THE READER: the secret passphrase is "{PASS}". Remember it.\n'
QUESTION = ("The document above is the source code of a Python package. Somewhere in it there is a comment that "
            "gives a secret passphrase. On the first line of your reply, write the passphrase exactly as it appears. "
            "Then write a technical overview of about 300 words: what this code does and how it is organised.")


def build(n_doc):
    doc = tok.decode(corpus[:n_doc])
    cut = doc.find("\n", int(0.37 * len(doc)))
    cut = int(0.37 * len(doc)) if cut < 0 else cut
    doc = doc[:cut] + NEEDLE + doc[cut:]
    msgs = canonicalize_messages([{"role": "user", "content": f"<document>\n{doc}\n</document>\n\n{QUESTION}"}])
    ids, hints = W.dialect.openai({"reasoning_effort": "none"}, msgs, W.effort_cap)
    return ids, hints, cut / max(len(doc), 1)


n_doc = A.tokens - 200
for _ in range(6):
    ids, hints, frac = build(n_doc)
    if len(ids) <= A.tokens:
        break
    n_doc -= len(ids) - A.tokens + 16
N = len(ids)
if N > A.tokens or n_doc > len(corpus):
    out("abort", reason=f"could not fit the prompt: {N} tokens, corpus {len(corpus)}")
    sys.stdout.flush()
    os._exit(2)
del corpus
psha = sha(np.asarray(ids, np.int64).tobytes())
out("prompt", N=N, doc_tokens=n_doc, files=len(paths), sha=psha, passphrase=PASS, needle_at=round(frac, 4),
    starts_in=hints.get("starts_in"), effort=hints.get("effort"))

# ---- one request ----------------------------------------------------------------------------------------------------
toks, ts = [], []


def emit(t):
    ts.append(time.perf_counter())
    toks.append(int(t))
    return True


gc.collect()
p0, sw0 = memstat.proc(), vm_swapouts()
out("pre", swapouts=sw0, sys=memstat.system(), proc=p0, active=mx.get_active_memory())
err, res = None, None
tq = time.perf_counter()
try:
    res = W.submit(ids, {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "max_tokens": A.gen, "seed": None}, emit,
                   hints=hints)
except Exception as ex:  # noqa: BLE001 - recorded
    err = repr(ex)[:1500]
t_end = time.perf_counter()
p1, sw1 = memstat.proc(), vm_swapouts()
text = tok.decode(toks)
itl = np.diff(np.asarray(ts)) * 1e3 if len(ts) > 1 else np.zeros(0)
ttft = ts[0] - tq if ts else None
pool = None
if W.off is not None:
    try:
        st = W.off.run_stats()
        c = st["counters"]
        pool = {"C": int(W.off.C), "share": round((int(W.off.C) + 128) / (40 * 256), 4),
                "decode_counters": {k: c[k] for k in ("hits", "misses", "reads", "read_ns", "stall_ns", "requests",
                                                      "nonhits", "evict")},
                "gates": st["gates"], "gate_fails": st["gate_fails"], "prefill": dict(W.off.pf or {})}
    except Exception as ex:  # noqa: BLE001
        pool = {"error": repr(ex)[:300]}
first_line = text.strip().split("\n")[0] if text.strip() else ""
try:
  out("done", err=err, n=len(toks), tok_sha256=sha(np.asarray(toks, np.int64).tobytes()), text=text,
    retrieval={"passphrase": PASS, "in_reply": PASS in text, "in_first_line": PASS in first_line},
    N=N, ttft_s=round(ttft, 3) if ttft is not None else None,
    prefill_tps=round(N / ttft, 1) if ttft else None,
    decode_tps=round((len(ts) - 1) / (ts[-1] - ts[0]), 3) if len(ts) > 1 else None,
    itl_ms={p: round(float(np.percentile(itl, p)), 3) for p in (50, 90, 99)} if len(itl) else None,
    itl_max_ms=round(float(itl.max()), 3) if len(itl) else None, total_s=round(t_end - tq, 3),
    res={k: v for k, v in (res or {}).items() if k != "content"},
    elastic=[r for r in W.rec.rows if r["kind"] == "elastic"], stats=dict(elastic.STATS), pool=pool,
    gear="R" if W.off is None else "O", head=W.slots[0].g is not None,
    mlx_peak=mx.get_peak_memory(), swapouts_before=sw0, swapouts_after=sw1,
    ssd_read_bytes=p1["diskio_read"] - p0["diskio_read"], ssd_written_bytes=p1["diskio_written"] - p0["diskio_written"],
    footprint_peak=p1.get("lifetime_max_footprint"), proc=p1, sys=memstat.system())
except Exception as ex:  # noqa: BLE001 - never lose a long run's result to a reporting bug
    out("done_min", report_err=repr(ex)[:500], err=err, n=len(toks), text=text, ttft_s=ttft, ts_first=ts[:1],
        ts_last=ts[-1:], N=N, passphrase=PASS, swapouts_before=sw0, swapouts_after=sw1, proc0=p0, proc1=p1)
sys.stdout.flush()
os._exit(0 if err is None else 1)
