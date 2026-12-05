"""Per-turn prefill of a Claude Code-like conversation, against a running server (HARDWARE.md
"Per-turn prefill"). Builds a conversation of BASE tool results of ~4000 tokens each, then appends one
turn per X: an assistant tool call plus a tool result of ~X tokens (mlx-vlm source as filler), and
prints the server's prefill_s for it (max_tokens 1, 3 s apart).

usage: PYTHONPATH=. python tools/turn_bench.py PORT BASE X1,X2,...
  e.g. tools/turn_bench.py 8093 4 60,60,100,100,200,200,500,500,1000   (~18k-token conversation)
Start the server with a fresh --cache-dir so the first request is a full prefill."""
import json, sys, time, urllib.request, glob
from tools.cc_prompts import SYS, TOOLS, SITE
port, nbase, xs = sys.argv[1], int(sys.argv[2]), [int(x) for x in sys.argv[3].split(",")]
files = sorted(glob.glob(SITE + "**/*.py", recursive=True))
src = "\n".join(open(f).read() for f in files)
pos = [0]
def text(ntok):  # ~3.2 chars per token for python source
    n = int(ntok * 3.2); s = src[pos[0]:pos[0] + n]; pos[0] += n; return s
msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": "Look at the code base and find where the KV cache is trimmed."}]
k = [0]
def turn(x):
    k[0] += 1; cid = f"t{k[0]}"
    msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function", "function": {
        "name": "Bash", "arguments": json.dumps({"command": f"sed -n {k[0]*40},{k[0]*40+x//8}p mlx_vlm/x{k[0]}.py", "description": "Show part of the file"})}}]})
    msgs.append({"role": "tool", "tool_call_id": cid, "content": text(x)})
def send():
    body = {"model": "x", "messages": msgs, "tools": TOOLS, "max_tokens": 1, "temperature": 0}
    t0 = time.time()
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                               data=json.dumps(body).encode(), headers={"content-type": "application/json"}))
    u = json.load(r)["usage"]
    return u, time.time() - t0
for _ in range(nbase):
    turn(4000)
u, w = send()
print(f"base: prompt {u['prompt_tokens']} prefill {u['timings']['prefill_s']:.2f}s", flush=True)
for x in xs:
    time.sleep(3)
    turn(x)
    u, w = send()
    new = u['prompt_tokens'] - u.get('prompt_tokens_details', {}).get('cached_tokens', 0)
    print(f"X={x:5d}: prompt {u['prompt_tokens']} cached {u.get('prompt_tokens_details', {}).get('cached_tokens')} new {new} prefill {u['timings']['prefill_s']*1e3:.0f} ms  wall {w*1e3:.0f} ms  ({u['timings']['prefill_s']*1e3/max(new,1):.2f} ms/tok)", flush=True)
