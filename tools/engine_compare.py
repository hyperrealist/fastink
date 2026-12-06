"""Engine-agnostic speed benchmark over the OpenAI chat API, for comparing fastink with other servers
(llama.cpp's llama-server, mlx-vlm's server) on the same requests. Everything is timed on the client
from the streamed reply: time to first token (TTFT), then decode tok/s from the first to the last
streamed chunk. Each server's own report (usage, llama.cpp `timings`) is stored next to it.

usage (from the repo root):
  PYTHONPATH=. .venv/bin/python tools/engine_compare.py --port 8080 --label fastink --out r.jsonl TEST [TEST ...]

tests:
  warm                  one short request, not recorded (loads kernels)
  agent:SEEDS[:EFFORT]  the 6 tools/cc_prompts conversations (system prompt + 4 tools, 0.6-3.2k tokens),
                        temperature 1, up to 1024 tokens, thinking effort EFFORT (default medium),
                        once per seed in 1..SEEDS
  long:N:SALT           one user message of ~N tokens of mlx-vlm source (the slice picked by SALT) and a
                        question; temperature 0, 256 tokens, effort none. TTFT here is prefill time.
  follow:N:SALT         long:N:SALT plus a fixed assistant reply and a new question: the time to first token
                        of the next turn of a conversation, where a server can reuse the cached prefix.
  session:N:SALT        a replayed agent session: system prompt, 4 tools, a task, then Read tool calls whose
                        results are whole mlx-vlm source files (cat -n, picked by SALT), until the prompt is ~N
                        tokens. The server replies after every tool result (temperature 0, 256 tokens, effort
                        none), but the history keeps the scripted assistant turns, so every engine sees the
                        same prompts. Measures what a growing agent conversation waits for at each turn.
  parity                the 6 tools/cc_prompts conversations at temperature 0, 256 tokens, effort none, for
                        comparing replies between engines on the same weights.

Only `temperature` is sent; top_p, top_k, min_p are left at each server's defaults, as Claude Code does.
No reply text is stored: counts and timings, and for temperature-0 requests the reply's token ids by kind
(for the output check)."""
import argparse, glob, json, os, random, time, urllib.request
from transformers import AutoTokenizer
from tools.cc_prompts import PROMPTS, SYS, TOOLS, SITE

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--model", default="local", help="model id sent in requests")
ap.add_argument("--tokenizer", default="models/mlx4")
ap.add_argument("--effort-map", default="", help="rename reasoning_effort values for models with other names, "
                "e.g. none=off,medium=high")
ap.add_argument("tests", nargs="+")
args = ap.parse_args()
EFFORT = dict(kv.split("=", 1) for kv in args.effort_map.split(",") if kv)
URL = f"http://127.0.0.1:{args.port}/v1/chat/completions"
tok = AutoTokenizer.from_pretrained(args.tokenizer)
_corpus = None

# The fixed assistant turn in follow: tests, so every engine prefills the same new tokens.
REPLY = ("The code above is a slice of a Python package for running vision-language models with MLX. It defines "
         "model classes and helper functions: configuration dataclasses that hold the hyperparameters, modules that "
         "build the attention and feed-forward layers, functions that load weights and sanitize their names, and "
         "utilities for tokenizing prompts, preparing image inputs and sampling tokens. Several functions convert "
         "between array layouts, check shapes, and cache intermediate results so repeated calls are cheaper. Error "
         "handling is mostly done with explicit checks that raise ValueError with a short message.")


def conv(name):
    out = [{"role": "system", "content": SYS}]
    for m in PROMPTS[name]:
        m = dict(m)
        if "tool_calls" in m:
            m["tool_calls"] = [dict(c, function=dict(c["function"], arguments=json.dumps(c["function"]["arguments"])))
                               for c in m["tool_calls"]]
        out.append(m)
    return out


def corpus_text(n, salt):
    global _corpus
    if _corpus is None:
        files = sorted(glob.glob(SITE + "**/*.py", recursive=True))
        _corpus = tok.encode("\n\n".join(open(f).read() for f in files), add_special_tokens=False)
    off = (salt * 7919 * 13) % (len(_corpus) - n)
    return tok.decode(_corpus[off:off + n - 40])


def session_files(n, salt):
    """mlx-vlm source files, shuffled by salt, rendered like Claude Code's Read tool (cat -n, at most 6k tokens
    each), until about n tokens."""
    files = sorted(glob.glob(SITE + "**/*.py", recursive=True))
    random.Random(salt).shuffle(files)
    out, total = [], 1500
    for f in files:
        lines = open(f).read().splitlines()
        if len(lines) < 60:
            continue
        txt = "\n".join(f"{i + 1:6d}\t{l}" for i, l in enumerate(lines))
        ids = tok.encode(txt, add_special_tokens=False)
        if len(ids) > 6000:
            txt = tok.decode(ids[:6000]); ids = ids[:6000]
        if total + len(ids) + 300 > n:
            break
        out.append(("/home/dev/mlx-vlm/" + os.path.relpath(f, SITE), txt)); total += len(ids) + 40
    return out


def stream(body):
    """POST a streamed chat completion; return timings and counts measured on the client."""
    body = dict(body, model=args.model, stream=True, stream_options={"include_usage": True})
    if body.get("reasoning_effort") in EFFORT:
        body["reasoning_effort"] = EFFORT[body["reasoning_effort"]]
    req = urllib.request.Request(URL, json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer local"})
    t_start = time.time()
    t0 = time.perf_counter(); first = last = None; chunks = 0; usage = None; timings = None; err = None
    text = {"content": [], "reasoning": [], "tools": []}; finish = None
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            for line in r:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                o = json.loads(line[6:])
                if "error" in o:
                    err = json.dumps(o["error"])[:400]; break
                usage = o.get("usage") or usage
                timings = o.get("timings") or timings
                for c in o.get("choices") or []:
                    d = c.get("delta") or {}
                    finish = c.get("finish_reason") or finish
                    got = False
                    if d.get("content"):
                        text["content"].append(d["content"]); got = True
                    rc = d.get("reasoning_content") or d.get("reasoning")
                    if rc:
                        text["reasoning"].append(rc); got = True
                    for tc in d.get("tool_calls") or []:
                        f = tc.get("function") or {}
                        s = (f.get("name") or "") + (f.get("arguments") or "")
                        if s:
                            text["tools"].append(s); got = True
                    if got:
                        now = time.perf_counter(); chunks += 1
                        first = first or now; last = now
    except Exception as e:
        err = repr(e) + (" " + e.read().decode(errors="replace")[:400] if hasattr(e, "read") else "")
    t_end = time.perf_counter()
    if err or first is None:
        return {"err": err or "no tokens streamed", "wall": t_end - t0}
    ids = {k: tok.encode("".join(v), add_special_tokens=False) for k, v in text.items()}
    retok = {k: len(v) for k, v in ids.items()}
    u = usage or {}
    n_out = u.get("completion_tokens") or sum(retok.values())
    r = {"t_start": t_start, "ttft": first - t0, "decode_s": last - first, "wall": t_end - t0, "chunks": chunks, "finish": finish,
         "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
         "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"), "retok": retok,
         "decode_tps": (n_out - 1) / (last - first) if last > first and n_out > 1 else None,
         "server_usage": {k: v for k, v in u.items() if k not in ("prompt_tokens", "completion_tokens")}}
    if timings:
        r["server_timings"] = timings
    if body.get("temperature") == 0:
        r["ids"] = ids
    return r


def requests_for(test):
    kind, *a = test.split(":")
    if kind == "warm":
        yield None, {"messages": [{"role": "user", "content": "Say hello in five words."}], "max_tokens": 16,
                     "temperature": 0, "reasoning_effort": "none"}
    elif kind == "agent":
        seeds, eff = int(a[0]), (a[1] if len(a) > 1 else "medium")
        for seed in range(1, seeds + 1):
            for name in PROMPTS:
                yield f"agent {name} seed={seed} {eff}", {
                    "messages": conv(name), "tools": TOOLS, "max_tokens": 1024, "temperature": 1.0,
                    "seed": seed, "reasoning_effort": eff}
    elif kind in ("long", "follow"):
        n, salt = int(a[0]), int(a[1])
        ms = [{"role": "user", "content": corpus_text(n, salt) + "\n\nDescribe in detail what the code above does."}]
        if kind == "follow":
            ms += [{"role": "assistant", "content": REPLY},
                   {"role": "user", "content": "Now list every function defined above that takes more than three arguments."}]
        yield test, {"messages": ms, "max_tokens": 256, "temperature": 0, "reasoning_effort": "none"}
    elif kind == "parity":
        for name in PROMPTS:
            yield f"parity {name}", {"messages": conv(name), "tools": TOOLS, "max_tokens": 256, "temperature": 0,
                                     "reasoning_effort": "none"}
    elif kind == "session":
        n, salt = int(a[0]), int(a[1])
        ms = [{"role": "system", "content": SYS},
              {"role": "user", "content": "Batched generation with images fails when the prompts in a batch have "
                                          "different lengths. Read the modules involved and find the cause before "
                                          "changing anything."}]
        for k, (path, txt) in enumerate(session_files(n, salt), 1):
            ms += [{"role": "assistant", "content": "", "tool_calls": [{"id": f"r{k}", "type": "function", "function": {
                      "name": "Read", "arguments": json.dumps({"file_path": path})}}]},
                   {"role": "tool", "tool_call_id": f"r{k}", "content": txt}]
            yield f"session:{n}:{salt} turn {k:02d}", {"messages": list(ms), "tools": TOOLS, "max_tokens": 256,
                                                     "temperature": 0, "reasoning_effort": "none"}
    else:
        raise SystemExit(f"unknown test {test}")


with open(args.out, "a") as fo:
    for test in args.tests:
        for name, body in requests_for(test):
            r = stream(body)
            if name is None:
                print(f"{args.label}: warm-up {'ERR ' + r['err'] if r.get('err') else 'ok'}", flush=True)
                continue
            r.update(label=args.label, test=name, t=time.time(), **({"effort_map": EFFORT} if EFFORT else {}))
            fo.write(json.dumps(r) + "\n"); fo.flush()
            if r.get("err"):
                print(f"{args.label:14s} {name:34s} ERR {r['err']}", flush=True)
            else:
                pt = r["prompt_tokens"] or 0
                print(f"{args.label:14s} {name:34s} prompt {pt:>6} cached {r['cached_tokens']} ttft {r['ttft']:7.2f}s "
                      f"({pt / r['ttft']:5.0f} tok/s) out {r['completion_tokens']} retok {r['retok']} "
                      f"decode {r['decode_tps'] or 0:5.1f} tok/s {r['finish']}", flush=True)
            time.sleep(2)
