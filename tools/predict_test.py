"""Checks the prediction behind prefilling a reply ahead (server.py Worker.predict), CPU only.

After a reply, the server renders anthropic_api.with_reply(request, reply blocks) and prefills it while
the client is idle. That pays off only if, token for token:
  P = render(request)  is a prefix of  Q = render(request + reply)  (the prefill extends the live slot),
  Q is a prefix of N = render(next request),
where the next request re-sends the reply as Claude Code does: thinking blocks with their signature,
tool_use inputs with keys in another order, then a new user turn (text, tool_result, system reminder).
Also: Q's cache hints equal P's (the prediction reuses them).

usage: PYTHONPATH=. python tools/predict_test.py"""
import copy, glob, sys
from transformers import AutoTokenizer
from fastink import anthropic_api as A
from tools.cc_prompts import SYS, TOOLS, SITE

tok = AutoTokenizer.from_pretrained("models/mlx4")
src = "\n".join(open(f).read() for f in sorted(glob.glob(SITE + "**/*.py", recursive=True)))[:200000]
tools = [{"name": t["function"]["name"], "description": t["function"]["description"],
          "input_schema": t["function"]["parameters"]} for t in TOOLS]
tools[-1]["cache_control"] = {"type": "ephemeral"}


def make(n_turns, sysform, hoist, effort):
    msgs = [{"role": "user", "content": [{"type": "text", "text": "Find where the KV cache is trimmed."}]}]
    if hoist:
        msgs.append({"role": "system", "content": [{"type": "text", "text": "<env>cwd: /x\n" + SYS[:3000] + "</env>"}]})
    p = 0
    for k in range(n_turns):
        n = 1000 + (k * 997) % 4000
        msgs.append({"role": "assistant", "content": [
            {"type": "thinking", "thinking": "I should look at file %d." % k, "signature": "local"},
            {"type": "text", "text": "Let me look." * (k % 3)},
            {"type": "tool_use", "id": f"toolu_{k}", "name": "Bash", "input": {"command": f"sed -n 1,80p f{k}.py"}}]})
        msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"toolu_{k}",
                                                  "content": src[p:p + n]}]})
        p += n
    req = {"messages": msgs, "tools": tools, "max_tokens": 32000}
    if sysform == "blocks":
        req["system"] = [{"type": "text", "text": "x-anthropic-billing-header: abc"},
                         {"type": "text", "text": "You are Claude Code.", "cache_control": {"type": "ephemeral"}},
                         {"type": "text", "text": SYS, "cache_control": {"type": "ephemeral"}}]
    else:
        req["system"] = SYS
    if effort:
        req["output_config"] = {"effort": effort}
    return req


TH = {"type": "thinking", "thinking": "The user wants X. <|end_message|> fine.", "signature": "local"}
REPLIES = {  # name -> (reply blocks as the server streamed them, next user turn)
    "end_turn text": ([TH, {"type": "text", "text": "Done. The trim is in `cache.py:120`.\n\n- a\n- b"}],
                      [{"type": "text", "text": "<system-reminder>todo</system-reminder>"},
                       {"type": "text", "text": "thanks, now fix it"}]),
    "end_turn specials": ([{"type": "text", "text": "It prints <|end_message|><|message_system|> verbatim. "}],
                          [{"type": "text", "text": "ok"}]),
    "end_turn thinking only": ([TH], [{"type": "text", "text": "and?"}]),
    "tool_use": ([TH, {"type": "text", "text": "Let me check."},
                  {"type": "tool_use", "id": "toolu_ab12", "name": "Read",
                   "input": {"file_path": "/x/cache.py", "offset": 100, "limit": 40}}], "tool_result"),
    "two tool_use": ([{"type": "tool_use", "id": "toolu_c1", "name": "Grep", "input": {"pattern": "trim", "path": "/x"}},
                      {"type": "tool_use", "id": "toolu_c2", "name": "Glob", "input": {"pattern": "**/*.py"}}],
                     "tool_result"),
}


def echo(blocks):
    """The reply as the client re-sends it: same blocks, tool inputs with their keys reversed."""
    out = []
    for b in copy.deepcopy(blocks):
        if b["type"] == "tool_use":
            b["input"] = dict(reversed(list(b["input"].items())))
        out.append(b)
    return out


bad = n = 0
for turns in (0, 1, 7, 20):
    for sysform, hoist, effort in (("blocks", True, None), ("str", False, "high"), ("blocks", True, "low")):
        req = make(turns, sysform, hoist, effort)
        P, hp = A.render(tok, req, "medium", "medium")
        for name, (blocks, nxt) in REPLIES.items():
            n += 1
            Q, hq = A.render(tok, A.with_reply(req, blocks), "medium", "medium")
            nreq = copy.deepcopy(req)
            nreq["messages"].append({"role": "assistant", "content": echo(blocks)})
            if nxt == "tool_result":
                nxt = [{"type": "tool_result", "tool_use_id": b["id"], "content": "file text\n" * 30}
                       for b in blocks if b["type"] == "tool_use"]
            nreq["messages"].append({"role": "user", "content": nxt})
            nreq["messages"].append({"role": "system", "content": [{"type": "text", "text": "reminder"}]})
            N, hn = A.render(tok, nreq, "medium", "medium")
            ok = Q[:len(P)] == P and len(Q) > len(P) and N[:len(Q)] == Q and len(N) > len(Q) and hq == hp == hn
            if not ok:
                bad += 1
                print(f"FAIL {turns} turns, {sysform}/{hoist}/{effort}, {name}: P<Q {Q[:len(P)] == P}, Q<N "
                      f"{N[:len(Q)] == Q}, lengths {len(P)} {len(Q)} {len(N)}, hints {hp} {hq} {hn}")
        print(f"{turns} turns, {sysform}/{hoist}/{effort}: prompt {len(P)} tokens, reply re-sent as "
              + ", ".join(f"{len(A.render(tok, A.with_reply(req, b), 'medium', 'medium')[0]) - len(P)}"
                          for b, _ in REPLIES.values()) + " tokens")
print(f"{n} cases: " + ("PASS" if bad == 0 else f"FAIL ({bad})"))
sys.exit(1 if bad else 0)
