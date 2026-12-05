"""Long-context recall over HTTP: three facts planted at 10/50/90% depth of a code corpus.
usage: needle_server.py N[,N...]"""
import json, sys, time, glob, subprocess, urllib.request
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("models/mlx4")
SP = ".venv/lib/python3.12/site-packages/"
files = sorted(glob.glob(SP + "mlx_vlm/**/*.py", recursive=True)) + sorted(glob.glob(SP + "transformers/models/**/*.py", recursive=True))
NEEDLES = [(0.1, "# NOTE: the staging database for this project is named 'heron-lattice-58'."),
           (0.5, "# NOTE: the internal build codename for this release is 'violet-otter-4127'."),
           (0.9, "# NOTE: the on-call escalation channel is called 'amber-kestrel-903'.")]
ANS = ["heron-lattice-58", "violet-otter-4127", "amber-kestrel-903"]
Q = ("\n\nThree NOTE comments in the code above state a staging database name, a build codename, "
     "and an on-call escalation channel. List all three values exactly.")
ids = []
for f in files:
    ids += tok.encode(open(f).read() + "\n\n", add_special_tokens=False)
    if len(ids) > 260000: break
for n in [int(x) for x in sys.argv[1].split(",")]:
    body_ids = ids[:n - 200]
    parts, prev = [], 0
    for frac, s in NEEDLES:
        cut = int(len(body_ids) * frac)
        parts += [tok.decode(body_ids[prev:cut]), "\n" + s + "\n"]; prev = cut
    parts.append(tok.decode(body_ids[prev:]))
    body = {"messages": [{"role": "user", "content": "".join(parts) + Q}], "stream": True,
            "stream_options": {"include_usage": True}, "temperature": 0, "max_tokens": 600, "reasoning_effort": "low"}
    req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter(); tf = None; out = []; usage = None
    with urllib.request.urlopen(req, timeout=7200) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]": continue
            o = json.loads(line[6:])
            if o.get("usage"): usage = o["usage"]
            for c in o.get("choices", []):
                d = c["delta"]; t = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if t: tf = tf or time.perf_counter(); out.append(d.get("content") or "")
    ans = "".join(out); tm = usage["timings"]
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.split("used = ")[1].split()[0]
    print(f"prompt {usage['prompt_tokens']} | TTFT {tf - t0:.0f}s | decode {tm['decode_tok_per_s']} tok/s | peak {tm['peak_gpu_gb']} GB"
          f" | swap used {swap} | recall {sum(a in ans for a in ANS)}/3 {[a in ans for a in ANS]}", flush=True)
    print("   answer:", ans.strip().replace("\n", " ")[:300], flush=True)
