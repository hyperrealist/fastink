"""Anthropic Messages API <-> Inkling 2 chat template (for Claude Code and other Anthropic clients).

Requests: system (string or text blocks), messages with text / image / tool_use / tool_result /
thinking blocks, tools with input_schema, thinking {type, budget_tokens}, stop_sequences.
`cache_control` breakpoints in the system prompt or tool list become prompt-cache checkpoints.

Control tokens come only from the chat template. Text a client sends never becomes one (see
escape_specials and SECURITY.md).
"""
import array
import json
import re
import sys
import threading
from collections import OrderedDict

SENT = "CC{}"  # private-use sentinel, used only to locate breakpoints in the rendered text
END_MSG = "<|end_message|>"

# Special-token strings in client text (system prompt, messages, tool results, tool definitions,
# tool-call names and arguments) are swapped for placeholders before the chat template runs, and the
# placeholders are encoded back as the literal text, in ordinary tokens. Without this, a file or web
# page containing "<|end_message|><|message_system|>..." would be tokenized as a real message
# boundary followed by a real system message. A placeholder is ESC + chr(PH0 + i), i indexing the
# tokenizer's added tokens: Unicode private-use characters, which the template passes through
# unchanged (its tojson keeps non-ASCII).
ESC = "\U000FFFF0"
PH0 = 0x100000


class _Specials:
    """A tokenizer's added tokens (all 60 of Inkling's are special `<|...|>` tokens)."""

    def __init__(self, tok):
        vocab = tok.get_added_vocab()  # {string: id}
        self.names = sorted(vocab, key=len, reverse=True)
        self.index = {n: i for i, n in enumerate(self.names)}
        self.ids = {n: vocab[n] for n in self.names}
        alt = "|".join(map(re.escape, self.names))
        self.find = re.compile(alt)
        self.split = re.compile("(" + alt + ")")
        self.heads = sorted({n[:2] for n in self.names})  # quick pre-check: "<|" for Inkling
        self.unesc = re.compile(re.escape(ESC) + "(.)", re.S)

    def escape(self, s):
        if not any(h in s for h in self.heads):
            return s
        return self.find.sub(lambda m: ESC + chr(PH0 + self.index[m.group(0)]), s)

    def restore(self, s):
        def back(m):
            i = ord(m.group(1)) - PH0
            return self.names[i] if 0 <= i < len(self.names) else m.group(0)
        return self.unesc.sub(back, s)


_SPECIALS = {}


def _specials(tok):
    sp = _SPECIALS.get(id(tok))
    if sp is None:
        sp = _SPECIALS[id(tok)] = _Specials(tok)
    return sp


def escape_specials(tok, obj):
    """Copy of `obj` (JSON-like: dicts, lists, strings) with every special-token string in its
    strings, dict keys included, replaced by its placeholder."""
    sp = _specials(tok)

    def esc(o):
        if isinstance(o, str):
            return sp.escape(o)
        if isinstance(o, dict):
            return {esc(k): esc(v) for k, v in o.items()}
        if isinstance(o, list):
            return [esc(v) for v in o]
        return o
    return esc(obj)


def encode_text(tok, text):
    """Rendered chat text -> ids. Special-token strings in `text` came from the template and become
    control tokens; placeholders become the strings they stand for, encoded as plain text. Without
    placeholders this is exactly tok.encode(text)."""
    if ESC not in text:
        return tok.encode(text, add_special_tokens=False)
    sp = _specials(tok)
    ids = []
    for k, piece in enumerate(sp.split.split(text)):
        if k % 2:
            ids.append(sp.ids[piece])
        elif piece:
            ids.extend(tok.encode(sp.restore(piece), add_special_tokens=False, split_special_tokens=True))
    return ids


class MessageEncoder:
    """Encodes rendered chat text one message at a time, remembering each message's ids.

    Claude Code re-sends the whole conversation every turn, and encoding all of it took 15 ms at 20k
    tokens and 41 ms at 60k (M1 Max); only the new messages need encoding. END_MSG is a special
    token, which the tokenizer splits on before anything else, so message by message gives the same
    ids. (Every END_MSG left in the text is the template's: client text was escaped first.) The
    first call per tokenizer checks that against a full encode, and falls back to full encodes for
    good if they differ.
    """

    def __init__(self, max_chars=8 << 20):
        self.max_chars, self.chars = max_chars, 0
        self.memo = OrderedDict()  # (id(tok), message text) -> array of ids
        self.exact = {}  # id(tok) -> bool, once checked
        self.lock = threading.Lock()

    def __call__(self, tok, text):
        """-> (ids, {offset just past each END_MSG in text: number of ids before that offset})"""
        with self.lock:
            if self.exact.get(id(tok)) is False:
                return encode_text(tok, text), None
            parts = text.split(END_MSG)
            ids, ends, pos = [], {}, 0
            for k, p in enumerate(parts):
                last = k == len(parts) - 1
                seg = p if last else p + END_MSG
                if seg:
                    key = (id(tok), seg)
                    got = self.memo.get(key)
                    if got is None:
                        got = array.array("I", encode_text(tok, seg))
                        self.memo[key] = got
                        self.chars += len(seg)
                        while self.chars > self.max_chars and len(self.memo) > 1:
                            self.chars -= len(self.memo.popitem(last=False)[0][1])
                    else:
                        self.memo.move_to_end(key)
                    ids.extend(got)
                    pos += len(seg)
                if not last:
                    ends[pos] = len(ids)
            if id(tok) not in self.exact:
                full = encode_text(tok, text)
                self.exact[id(tok)] = full == ids
                if full != ids:
                    print("[render] per-message encoding differs from a full encode: disabled", file=sys.stderr)
                    self.memo.clear()
                    self.chars = 0
                    return full, None
            return ids, ends


encode_messages = MessageEncoder()


def _text_of(content):
    """tool_result content (string or blocks) -> text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for b in content:
        if b.get("type") == "text":
            parts.append(b.get("text", ""))
        elif b.get("type") == "image":
            parts.append("[image omitted: this local model is text-only]")
        else:
            parts.append(json.dumps(b))
    return "\n".join(parts)


def effort_for(req, default):
    th = req.get("thinking") or {}
    if th.get("type") == "disabled":
        return "none"
    eff = (req.get("output_config") or {}).get("effort")
    if eff in ("low", "medium", "high", "max", "xhigh"):
        return eff
    if th.get("type") == "enabled":
        b = int(th.get("budget_tokens") or 0)
        return "low" if b < 4096 else "medium" if b < 16384 else "high"
    if th.get("type") == "adaptive":
        return "medium"
    return default


def to_chat(req, sentinels=False):
    """-> (messages, tools) in the form the chat template expects. With sentinels=True, text
    blocks carrying cache_control get a marker appended (used to find breakpoint positions)."""
    n_sent = [0]

    def mark(text, block):
        if sentinels and isinstance(block, dict) and block.get("cache_control"):
            text = text + SENT.format(n_sent[0])
            n_sent[0] += 1
        return text

    msgs = []
    sysf = req.get("system")
    if isinstance(sysf, str) and sysf:
        msgs.append({"role": "system", "content": sysf})
    elif isinstance(sysf, list):
        for b in sysf:
            if b.get("text", "").startswith("x-anthropic-billing-header"):
                continue  # client metadata, not instructions (and varies by entrypoint)
            if b.get("type") == "text" and b.get("text"):
                # one system message per block: every block boundary is a checkpoint candidate
                msgs.append({"role": "system", "content": mark(b["text"], b)})

    convo = list(req.get("messages", []))
    hoisted = None
    if len(convo) >= 2 and convo[0]["role"] == "user" and convo[1]["role"] == "system":
        # Claude Code sends its environment context (cwd, platform, skills, date: ~3k tokens)
        # as a system message right after the first user message. There it follows the user's
        # prompt, so every new session re-prefills it. Ahead of the prompt it's part of the
        # shared prefix (checkpointed to disk below); it's the same on every turn of a session,
        # so the history still renders identically turn to turn.
        hoisted = convo[1]
        convo = [convo[1], convo[0]] + convo[2:]

    for m in convo:
        role, content = m["role"], m.get("content")
        keep = {"cache_control": True} if m is hoisted else None
        if isinstance(content, str):
            msgs.append({"role": role, "content": mark(content, keep) if role == "system" else content})
            continue
        if role == "system":  # mid-conversation system messages (Claude Code sends these)
            txt = "\n".join(x.get("text", "") for x in content or [] if x.get("type") == "text")
            msgs.append({"role": "system", "content": mark(txt, keep)})
            continue
        if role == "user":
            texts = []
            for b in content or []:
                t = b.get("type")
                if t == "tool_result":
                    txt = _text_of(b.get("content"))
                    if b.get("is_error"):
                        txt = "Error: " + txt
                    msgs.append({"role": "tool", "tool_call_id": b.get("tool_use_id"), "content": txt})
                elif t == "text":
                    texts.append({"type": "text", "text": b.get("text", "")})
                elif t == "image":
                    texts.append({"type": "text", "text": "[image omitted: this local model is text-only]"})
                elif t == "document":
                    src = b.get("source") or {}
                    texts.append({"type": "text", "text": src.get("data", "") if src.get("type") == "text"
                                  else "[document omitted]"})
            if texts:
                msgs.append({"role": "user", "content": texts})
        else:  # assistant
            text, calls = [], []
            for b in content or []:
                t = b.get("type")
                if t == "text" and b.get("text"):
                    text.append(b["text"])
                elif t == "tool_use":
                    calls.append({"id": b.get("id"), "type": "function",
                                  "function": {"name": b.get("name"), "arguments": b.get("input") or {}}})
                # thinking / redacted_thinking: dropped, so history renders identically every turn
            am = {"role": "assistant", "content": "".join(text)}
            if calls:
                am["tool_calls"] = calls
            msgs.append(am)

    tools = []
    for t in req.get("tools") or []:
        if "input_schema" not in t:
            continue  # server-side tools (web search etc.) aren't available locally
        tools.append({"type": "function", "function": {
            "name": t["name"], "description": t.get("description", ""), "parameters": t["input_schema"]}})
    return msgs, tools, n_sent[0]


EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def cap_effort(eff, cap):
    """Lower `eff` to `cap` (None = no cap). Unknown values pass through."""
    if cap is None or eff not in EFFORTS or cap not in EFFORTS:
        return eff
    return eff if EFFORTS.index(eff) <= EFFORTS.index(cap) else cap


def render(tok, req, default_effort, effort_cap=None):
    """-> (ids, hint positions) for a Messages request."""
    msgs, tools, _ = to_chat(req)
    msgs, tools = escape_specials(tok, msgs), escape_specials(tok, tools)
    kw = {"reasoning_effort": cap_effort(effort_for(req, default_effort), effort_cap)}
    if tools:
        kw["tools"] = tools
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    ids, ends = encode_messages(tok, text)
    hints = []
    # breakpoints: render once more with sentinels after each cache_control'd system block,
    # map each to the end of its message in the real text, then to a token position
    smsgs, _, n = to_chat(req, sentinels=True)
    smsgs = escape_specials(tok, smsgs)
    cuts = []
    if n:
        cuts = _sentinel_cuts(tok, smsgs, n, text, kw)
    if tools and any(t.get("cache_control") for t in req.get("tools") or []):
        j = text.find("tool_declare")
        if j >= 0:
            cuts.append(j)
    for c in cuts:
        e = text.find(END_MSG, c)
        if e >= 0:
            end = e + len(END_MSG)
            hints.append(ends[end] if ends and end in ends else
                         len(encode_text(tok, text[:end])))
    return ids, sorted(set(hints))


def with_reply(req, blocks):
    """The request a client sends next in this conversation starts with: `req` plus the reply (its
    content blocks) as an assistant message. Rendered, it ends at the reply's end (thinking dropped by
    to_chat), and the next request's render extends it (tools/predict_test.py)."""
    q = dict(req)
    q["messages"] = list(req.get("messages") or []) + [{"role": "assistant", "content": blocks}]
    return q


def render_chat(tok, msgs, **kw):
    """OpenAI-style messages (and tools=, reasoning_effort=) -> ids, client strings escaped."""
    if kw.get("tools"):
        kw["tools"] = escape_specials(tok, kw["tools"])
    text = tok.apply_chat_template(escape_specials(tok, msgs), tokenize=False, add_generation_prompt=True, **kw)
    return encode_messages(tok, text)[0]


def _sentinel_cuts(tok, smsgs, n, text, kw):
    """Offsets in `text` where the n sentinels in `smsgs` sit. The marked messages are system
    messages near the start, so render only up to the last one (a full render cost 11 ms at 60k
    tokens), and use that only if it is a prefix of the real text; otherwise render it all."""
    last = max(i for i, m in enumerate(smsgs) if isinstance(m.get("content"), str) and SENT.format(n - 1) in m["content"])
    for part in (smsgs[: last + 1], smsgs):
        stext = tok.apply_chat_template(part, tokenize=False, add_generation_prompt=part is smsgs, **kw)
        cuts, shift, ok = [], 0, True
        for i in range(n):
            s = SENT.format(i)
            j = stext.find(s)
            if j < 0:
                continue
            cuts.append(j - shift)
            shift += len(s)
        if cuts:
            end = cuts[-1] + shift
            plain = stext[:end]
            for i in range(n):
                plain = plain.replace(SENT.format(i), "")
            ok = text.startswith(plain)
        if ok or part is smsgs:
            return cuts
    return []


class Stream:
    """Turns parser deltas into Anthropic SSE events."""

    def __init__(self, send_event, msg_id, model, input_tokens):
        self.send = send_event
        self.idx = -1
        self.open = None  # "thinking" | "text"
        self.blocks = []  # final content (non-stream response)
        self.send("message_start", {"type": "message_start", "message": {
            "id": msg_id, "type": "message", "role": "assistant", "model": model, "content": [],
            "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "cache_read_input_tokens": 0,
                      "cache_creation_input_tokens": 0, "output_tokens": 1}}})

    def _close(self):
        if self.open is not None:
            if self.open == "thinking":
                self.send("content_block_delta", {"type": "content_block_delta", "index": self.idx,
                                                  "delta": {"type": "signature_delta", "signature": "local"}})
            self.send("content_block_stop", {"type": "content_block_stop", "index": self.idx})
            self.open = None

    def delta(self, kind, val):
        if kind == "tool":
            self._close()
            self.idx += 1
            try:
                args = json.loads(val["function"]["arguments"])
            except (json.JSONDecodeError, TypeError):
                args = {"_raw": val["function"]["arguments"]}
            tid = "toolu_" + val["id"][len("call_"):]
            self.blocks.append({"type": "tool_use", "id": tid, "name": val["function"]["name"], "input": args})
            self.send("content_block_start", {"type": "content_block_start", "index": self.idx, "content_block": {
                "type": "tool_use", "id": tid, "name": val["function"]["name"], "input": {}}})
            self.send("content_block_delta", {"type": "content_block_delta", "index": self.idx,
                                              "delta": {"type": "input_json_delta", "partial_json": json.dumps(args)}})
            self.send("content_block_stop", {"type": "content_block_stop", "index": self.idx})
            return
        bt = "thinking" if kind == "reasoning" else "text"
        if self.open != bt:
            self._close()
            self.idx += 1
            self.open = bt
            blk = {"type": "thinking", "thinking": "", "signature": "local"} if bt == "thinking" else {"type": "text", "text": ""}
            self.blocks.append(dict(blk))
            start = {"type": "thinking", "thinking": ""} if bt == "thinking" else {"type": "text", "text": ""}
            self.send("content_block_start", {"type": "content_block_start", "index": self.idx, "content_block": start})
        self.blocks[-1][bt] += val
        d = {"type": "thinking_delta", "thinking": val} if bt == "thinking" else {"type": "text_delta", "text": val}
        self.send("content_block_delta", {"type": "content_block_delta", "index": self.idx, "delta": d})

    def finish(self, stop_reason, stop_sequence, usage):
        self._close()
        self.send("message_delta", {"type": "message_delta",
                                    "delta": {"stop_reason": stop_reason, "stop_sequence": stop_sequence},
                                    "usage": usage})
        self.send("message_stop", {"type": "message_stop"})
