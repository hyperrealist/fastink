"""Amendment 2 live test (rt1): slot routing of repeated requests, through a running server_q4. Standard library only.
usage: python3 client_retry.py URL OUT.jsonl
"""
import json
import sys
import time
import urllib.request

URL, OUT = sys.argv[1].rstrip("/"), sys.argv[2]


def chat(msgs, n, effort="none"):
    body = {"model": "qwen4", "messages": msgs, "temperature": 0, "max_tokens": n, "reasoning_effort": effort}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read())
    m = d["choices"][0]["message"]
    return {"wall_s": round(time.perf_counter() - t, 3), "text": m.get("content"),
            "reasoning": m.get("reasoning_content"), "finish": d["choices"][0].get("finish_reason"),
            "usage": d.get("usage")}


def row(name, r):
    r = {"kind": name, **r}
    with open(OUT, "a") as f:
        f.write(json.dumps(r) + "\n")
    print(json.dumps(r)[:600], flush=True)
    return r


Q1 = [{"role": "user", "content": "In two sentences: why does a mixture-of-experts model need less memory bandwidth "
                                  "per token than a dense model of the same size?"}]
t1 = row("T1", chat(Q1, 160))
t2 = row("T2", chat(Q1, 160))
Q3 = Q1 + [{"role": "assistant", "content": t1["text"]}, {"role": "user", "content": "Now in one sentence."}]
t3 = row("T3", chat(Q3, 160))
SIDE = [{"role": "system", "content": "You write a 3-word title for the user's message. Output the title only."},
        {"role": "user", "content": "How do I keep my sourdough starter alive while travelling?"}]
row("T4", chat(SIDE, 16))
t5 = row("T5", chat(Q3, 160))
Q6 = [{"role": "user", "content": "How many prime numbers are there below 60? Check your count."}]
t6 = row("T6", chat(Q6, 400, effort="low"))
t7 = row("T7", chat(Q6, 400, effort="low"))
row("summary", {"T2_eq_T1": t2["text"] == t1["text"], "T5_eq_T3": t5["text"] == t3["text"],
                "T7_eq_T6": (t7["text"], t7["reasoning"]) == (t6["text"], t6["reasoning"])})
