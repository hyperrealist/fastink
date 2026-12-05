"""Simulated coding-agent traffic against the server: checks cache reuse paths and that cached
answers are token-identical to an uncached run.
usage: agent_sim.py run OUT.json      (talks to the running server, records outputs)
       agent_sim.py compare A.json B.json"""
import glob, json, sys, time, urllib.request

URL = "http://127.0.0.1:8080/v1/chat/completions"
SP = ".venv/lib/python3.12/site-packages/mlx_vlm/"


def chat(messages, tools=None, max_tokens=80):
    body = {"messages": messages, "temperature": 0, "max_tokens": max_tokens, "reasoning_effort": "low"}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=7200) as r:
        o = json.loads(r.read())
    dt = time.perf_counter() - t
    m = o["choices"][0]["message"]
    u = o["usage"]
    return m, u, dt


def main_run(out):
    corpus = "".join(open(f).read() for f in sorted(glob.glob(SP + "models/inkling2/*.py")))
    system = ("You are a coding agent working in a Python repository. Follow the conventions below.\n\n"
              "# Repository reference\n" + corpus[:70000])
    tools = [{"type": "function", "function": {"name": n, "description": d, "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}, "text": {"type": "string"}}, "required": ["path"]}}}
        for n, d in [("read_file", "Read a file"), ("write_file", "Write a file"), ("run", "Run a shell command"),
                     ("grep", "Search files")]]
    files = sorted(glob.glob(SP + "models/*.py"))
    results = []

    def step(name, messages, tools=tools, expect=None, max_tokens=80):
        m, u, dt = chat(messages, tools, max_tokens)
        txt = (m.get("content") or "") + json.dumps(m.get("tool_calls") or [])
        cached = u.get("prompt_tokens_details", {}).get("cached_tokens", u.get("cached_tokens"))
        print(f"{name:28s} prompt {u['prompt_tokens']:6d} cached {cached!s:>6} | {dt:6.1f}s", flush=True)
        results.append({"name": name, "prompt": u["prompt_tokens"], "cached": cached, "s": round(dt, 1), "out": txt})
        return m

    def title(first_user):
        step("  side: title", [{"role": "system", "content": "Generate a 5-word title for this conversation."},
                               {"role": "user", "content": first_user}], tools=None, max_tokens=20)

    a = [{"role": "system", "content": system},
         {"role": "user", "content": "Explain how the sliding-window cache works in this repo, then read cache.py."}]
    m = step("A1 new session", a)
    title(a[1]["content"])
    for i in range(2, 5):
        a.append({"role": "assistant", "content": m.get("content") or "Reading the file."})
        a.append({"role": "user", "content": f"Here is the output of the tool:\n```\n{open(files[i]).read()[:6000]}\n```\nContinue."})
        m = step(f"A{i} turn", a)
    b = [{"role": "system", "content": system}, {"role": "user", "content": "Add a docstring to the loader module."}]
    step("B1 new session (same sys)", b)
    title(b[1]["content"])
    a.append({"role": "assistant", "content": m.get("content") or "OK."})
    a.append({"role": "user", "content": "Summarize what you found so far in three bullets."})
    step("A5 back to session A", a)
    step("A5 retry (same prompt)", a)
    a[-1] = {"role": "user", "content": "Summarize what you found so far in two sentences."}
    step("A5 edited last message", a)
    json.dump(results, open(out, "w"), indent=1)


def compare(fa, fb):
    A, B = json.load(open(fa)), json.load(open(fb))
    for x, y in zip(A, B):
        print(f"{x['name']:28s} cached {x['cached']!s:>6} vs {y['cached']!s:>6} | {x['s']:6.1f}s vs {y['s']:6.1f}s | "
              f"{'IDENTICAL' if x['out'] == y['out'] else 'DIFFERENT'}")


if __name__ == "__main__":
    main_run(sys.argv[2]) if sys.argv[1] == "run" else compare(sys.argv[2], sys.argv[3])
