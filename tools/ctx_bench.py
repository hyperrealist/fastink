"""Client-side benchmark: TTFT and streaming decode tok/s vs prompt length, measured over HTTP."""
import json, sys, time, glob, urllib.request
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("models/mlx4")
files = sorted(glob.glob(".venv/lib/python3.12/site-packages/mlx_vlm/**/*.py", recursive=True))
corpus = "\n\n".join(open(f).read() for f in files)
ids = tok.encode(corpus, add_special_tokens=False)
print("corpus tokens", len(ids), flush=True)
GEN = int(sys.argv[2]) if len(sys.argv) > 2 else 256
for n in [int(x) for x in sys.argv[1].split(",")]:
    text = tok.decode(ids[:n - 60])
    body = {"messages": [{"role": "user", "content": text + "\n\nDescribe in detail what the code above does."}],
            "stream": True, "stream_options": {"include_usage": True}, "temperature": 0,
            "max_tokens": GEN, "reasoning_effort": "low"}
    req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter(); tf = None; last = None; usage = None; chunks = 0; err = None
    try:
        with urllib.request.urlopen(req, timeout=7200) as r:
            for line in r:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                o = json.loads(line[6:])
                if "error" in o:
                    err = o["error"]; break
                if o.get("usage"):
                    usage = o["usage"]
                for c in o.get("choices", []):
                    d = c["delta"]
                    if d.get("content") or d.get("reasoning_content"):
                        now = time.perf_counter(); chunks += 1
                        tf = tf or now; last = now
    except Exception as e:
        err = repr(e)
    if err or usage is None:
        print(f"n={n}: FAILED {err}", flush=True); break
    ct = usage["completion_tokens"]; tm = usage["timings"]
    dec = (chunks - 1) / (last - tf) if chunks > 1 else 0
    print(f"prompt {usage['prompt_tokens']:>6} | TTFT {tf - t0:7.1f}s ({usage['prompt_tokens']/(tf-t0):5.0f} tok/s prefill) | "
          f"gen {ct} tok, client-seen decode {dec:5.1f} tok/s (server {tm['decode_tok_per_s']}) | "
          f"total {last - t0:6.1f}s | peak GPU mem {tm['peak_gpu_gb']} GB", flush=True)
