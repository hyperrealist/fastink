"""v0.0.1 smoke client (README section 2.1): HTTP requests to a running server_q4. Standard library only.
usage: python3 client_smoke.py URL OUT.jsonl
"""
import json
import sys
import time
import urllib.request

URL, OUT = sys.argv[1].rstrip("/"), sys.argv[2]


def post(path, body, headers=None):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json", **(headers or {})})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read())
    return d, time.perf_counter() - t


def row(**r):
    with open(OUT, "a") as f:
        f.write(json.dumps(r) + "\n")
    print(json.dumps(r)[:800], flush=True)


Q1 = [{"role": "user", "content": "In two sentences: why does a mixture-of-experts model need less memory bandwidth "
                                  "per token than a dense model of the same size?"}]
Q2 = [{"role": "user", "content": "What is 17 * 23? Answer with the number only."}]
for name, msgs, n in (("openai_q1", Q1, 160), ("openai_q1_again", Q1, 160), ("openai_q2", Q2, 16)):
    # Amendment 1 (before the client first ran): reasoning_effort "none" as the Anthropic path's default (an OpenAI
    # request without it renders the template's default, thinking "high"); reasoning_content recorded too.
    d, s = post("/v1/chat/completions", {"model": "qwen4", "messages": msgs, "temperature": 0, "max_tokens": n,
                                         "reasoning_effort": "none"})
    row(kind=name, wall_s=round(s, 3), text=d["choices"][0]["message"].get("content"),
        reasoning=d["choices"][0]["message"].get("reasoning_content"),
        finish=d["choices"][0].get("finish_reason"), usage=d.get("usage"))
d, s = post("/v1/messages", {"model": "qwen4", "max_tokens": 160, "temperature": 0, "messages": Q1},
            {"anthropic-version": "2023-06-01"})
row(kind="anthropic_q1", wall_s=round(s, 3), text="".join(b.get("text", "") for b in d.get("content", [])),
    stop=d.get("stop_reason"), usage=d.get("usage"))
