"""Decode tok/s of a running server on the tools/cc_prompts.py conversations, via /v1/chat/completions
(the server's own timing, usage.timings.decode_tok_per_s). Start the server first; send one short request
so its kernels are compiled. Repeats hit the prefix cache, so only decode is measured.
usage: PYTHONPATH=. python tools/server_bench.py PORT TEMPS SEEDS [MAX_TOKENS=512]   e.g. 8093 0,1 0,1"""
import json, sys, urllib.request
from tools.cc_prompts import PROMPTS, SYS, TOOLS
port, temps, seeds = sys.argv[1], [float(x) for x in sys.argv[2].split(",")], [int(x) for x in sys.argv[3].split(",")]
mt = int(sys.argv[4]) if len(sys.argv) > 4 else 512
def msgs(name):
    out = [{"role": "system", "content": SYS}]
    for m in PROMPTS[name]:
        m = dict(m)
        if "tool_calls" in m:
            m["tool_calls"] = [dict(c, function=dict(c["function"], arguments=json.dumps(c["function"]["arguments"]))) for c in m["tool_calls"]]
        out.append(m)
    return out
res = {}
for name in PROMPTS:
    for t in temps:
        for sd in seeds:
            body = {"model": "x", "messages": msgs(name), "tools": TOOLS, "max_tokens": mt, "temperature": t, "seed": sd}
            r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                       data=json.dumps(body).encode(), headers={"content-type": "application/json"}))
            u = json.load(r)["usage"]
            v = u["timings"]["decode_tok_per_s"]
            res.setdefault((name, t), []).append(v)
            print(f"{name:12s} T={t:g} seed {sd}: {v:6.1f} tok/s  ({u['completion_tokens']} tokens)", flush=True)
print("\nmeans:")
for (name, t), v in res.items():
    print(f"  {name:12s} T={t:g}: {sum(v) / len(v):6.1f}  ({' '.join(f'{x:.1f}' for x in v)})")
