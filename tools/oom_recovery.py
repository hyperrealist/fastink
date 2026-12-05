"""A real GPU out-of-memory error in the server, and what comes after it.

Starts the server with a prefill chunk too large for the GPU (default 16384 tokens: a 14k-token
chunk peaks past the M1 Max 32 GB working set), then sends:
  R1  system ~2k tokens + user ~2k (one chunk: fits)
  R2  R1 + its reply + user ~14k   (must fail with an HTTP error, not hang or crash the server)
  R3  R1 + its reply + a short question (must resume from the checkpoint R2 took before failing)
  R4  an unrelated short request
Then a fresh server answers R1, R3, R4 with no failure in between; all three answers must be
token-identical. Also checks the server logged the rollback and freed the failed chunk's memory.

usage: PYTHONPATH=. python tools/oom_recovery.py [CHUNK] [PORT]   (~2 min; exit status 1 on failure)
On a Mac with much more memory, R2 may not fail: pass a larger CHUNK (and see HARDWARE.md)."""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from transformers import AutoTokenizer

CHUNK = int(sys.argv[1]) if len(sys.argv) > 1 else 16384
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8097
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models/mlx4")
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"

tok = AutoTokenizer.from_pretrained(MODEL)
import mlx_vlm  # noqa: E402  (its sources are the filler text)

files = sorted(glob.glob(os.path.join(os.path.dirname(mlx_vlm.__file__), "**/*.py"), recursive=True))
ids = tok.encode("\n\n".join(open(f).read() for f in files), add_special_tokens=False)
S = tok.decode(ids[:2000])
U1 = tok.decode(ids[2000:4000]) + "\n\nWhat does this code do? Two sentences."
U2 = tok.decode(ids[4000:18000]) + "\n\nSummarize this code."
U3 = "Name one function from the first file, one line."
BASE = [{"role": "system", "content": S}, {"role": "user", "content": U1}]


def chat(messages, max_tokens):
    body = {"messages": messages, "temperature": 0, "max_tokens": max_tokens, "reasoning_effort": "low"}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            o = json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"error": e.code, "body": e.read().decode()[:300]}
    m = o["choices"][0]["message"]
    return {"text": (m.get("content"), m.get("reasoning_content")), "usage": o["usage"]}


def session(names, log_path, cache_dir):
    cmd = [sys.executable, "-m", "fastink.server", "--model", MODEL, "--port", str(PORT),
           "--prefill-chunk", str(CHUNK), "--cache-dir", cache_dir]
    log = open(log_path, "w")
    srv = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    res = {}
    try:
        while "serving" not in open(log_path).read():
            if srv.poll() is not None:
                sys.exit("server exited:\n" + open(log_path).read()[-2000:])
            time.sleep(2)
        for name in names:
            reply = (res.get("R1", {}).get("text") or ("",))[0] or ""
            if name == "R1":
                r = chat(BASE, 40)
            elif name in ("R2", "R3"):
                msgs = BASE + [{"role": "assistant", "content": reply},
                               {"role": "user", "content": U2 if name == "R2" else U3}]
                r = chat(msgs, 40)
            else:
                r = chat([{"role": "user", "content": "Say hello in five words."}], 20)
            res[name] = r
            print(f"  {name}: " + (f"HTTP {r['error']} {r['body'][:120]}" if "error" in r else
                                   f"prompt {r['usage']['prompt_tokens']}, cached "
                                   f"{r['usage'].get('prompt_tokens_details', {}).get('cached_tokens')}"), flush=True)
    finally:
        srv.terminate()
        srv.wait()
        log.close()
    return res, open(log_path).read()


failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f"  <- {detail}"), flush=True)


tmp = tempfile.mkdtemp(prefix="oom_recovery_")
try:
    print(f"with the failure (prefill chunk {CHUNK}):", flush=True)
    a, log_a = session(["R1", "R2", "R3", "R4"], os.path.join(tmp, "a.log"), os.path.join(tmp, "a"))
    print("reference (no failure):", flush=True)
    b, _ = session(["R1", "R3", "R4"], os.path.join(tmp, "b.log"), os.path.join(tmp, "b"))

    r1_prompt = a["R1"]["usage"]["prompt_tokens"]
    check("R2 failed with an HTTP error", "error" in a["R2"],
          "R2 succeeded: no out-of-memory error at this chunk size; pass a larger CHUNK")
    err = re.search(r"\[error\] request failed .*?now ([\d.]+) GiB active(.*)", log_a)
    check("server logged the failure", err is not None, "no [error] line")
    if err:
        check("conversation kept up to a checkpoint", "conversation kept up to its checkpoint" in err.group(2),
              err.group(2).strip())
        check("failed chunk's memory freed (active < 20 GiB)", float(err.group(1)) < 20, f"{err.group(1)} GiB")
    cached = a["R3"].get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)
    check("R3 resumed from the checkpoint", cached >= r1_prompt, f"cached {cached} < {r1_prompt}")
    for k in ("R1", "R3", "R4"):
        check(f"{k} token-identical to the reference", "text" in a[k] and a[k].get("text") == b[k].get("text"))
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("PASS" if not failures else f"FAIL: {failures} check(s)")
sys.exit(bool(failures))
