"""Qwen4's chat format for the server (release Phase 2): requests to token ids with snapshot marks, replies to
reasoning, text and tool calls. CPU only (no mlx).

Rendering goes through the model folder's own encoder (encoding_qwen4.Qwen4ChatEncoder), so prompts are the training
format; it tokenizes client data with special tokens off, so no client text becomes a control token. The generation
prompt ends `<|im_start|>assistant\\n<think>` (thinking on) or `...<think></think>` (thinking off), so a reply starts
in reasoning or in text. Earlier turns' reasoning is kept when the client sends it back (the encoder's default,
preserve_thinking); a reply re-sent verbatim then matches the cache it was generated into, and the next request
continues the cache (session.py's live path) instead of re-feeding the reply.

Marks (token positions) for session.Session.generate: `system`, the end of the static system turns (the effort line
with the tools, the client's system prompt); `env`, the end of all leading system turns (with Claude Code's environment
message, hoisted there as fastink.anthropic_api.to_chat does: the same on every turn of a session, but it changes with
the directory and the date); `gen`, the start of the generation prompt.
"""
import importlib
import json
import os
import re
import sys
import types
import uuid

# Anthropic / OpenAI effort names -> the encoder's reasoning_effort (xhigh, high, low, off)
EFFORT = {"none": "off", "off": "off", "minimal": "low", "low": "low", "medium": "high", "high": "high",
          "xhigh": "xhigh", "max": "xhigh"}


def load_tokenizer(model_path, tok=None):
    """-> (tokenizer, encoding module). tok: an already loaded Qwen4Tokenizer (mlx-vlm's processor.tokenizer)."""
    model_path = os.path.abspath(model_path)
    name = "_q4chat_" + re.sub(r"\W", "_", model_path)
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [model_path]
        sys.modules[name] = pkg
    em = importlib.import_module(name + ".encoding_qwen4")
    if tok is None or not hasattr(tok, "tokenize_segment"):
        tm = importlib.import_module(name + ".tokenization_qwen4")
        tok = tm.Qwen4Tokenizer.from_pretrained(model_path)
    return tok, em


class Chat:
    def __init__(self, tok, em, preserve_thinking=True):
        self.tok, self.em = tok, em
        self.enc = em.Qwen4ChatEncoder(tok)
        self.preserve_thinking = preserve_thinking
        one = lambda s: tok.tokenize_segment(s, allow_special=True)[0]  # noqa: E731
        self.THINK_O, self.THINK_C = one(em.THINK_O), one(em.THINK_C)
        self.TC_O, self.TC_C = one(em.TOOL_CALL_O), one(em.TOOL_CALL_C)
        self.IM_END, self.IM_START = one(em.IM_END), one(em.IM_START)

    # -- rendering
    def render(self, msgs, tools=None, effort=None, n_static=None):
        """OpenAI-style messages -> (ids, marks, starts_in) where starts_in is "reasoning" or "content".
        n_static: how many of the leading system messages are the static system prompt (from_anthropic's count);
        None: all of them."""
        eff = EFFORT.get(effort, effort) if effort is not None else None
        segs = self.enc.encode(msgs, tools or None, add_generation_prompt=True, reasoning_effort=eff,
                               preserve_thinking=self.preserve_thinking)
        ids, starts = [], []
        for s in segs:
            if s.allow_special and s.text.startswith(self.em.IM_START):
                starts.append((len(ids), s.tag))
            ids.extend(self.tok.tokenize_segment(s.text, allow_special=s.allow_special))
        gen = starts[-1][0]
        env_end = next((pos for pos, tag in starts if not tag.startswith("sys")), gen)
        sys_end = env_end
        if n_static is not None:
            k = 1 + n_static  # the encoder's effort turn comes first (always: effort None means "high")
            if k < len(starts) and all(tag.startswith("sys") for _, tag in starts[:k]):
                sys_end = min(starts[k][0], env_end)
        thinking = ids[-1] == self.THINK_O
        return ids, {"system": sys_end, "env": env_end, "gen": gen}, "reasoning" if thinking else "content"

    def from_anthropic(self, req):
        """Anthropic Messages request -> (messages, tools, n_static) for render. As fastink.anthropic_api.to_chat (Claude Code's
        environment system message hoisted ahead of the first prompt, tool results as tool turns, billing header
        dropped), but thinking blocks come back as reasoning_content."""
        msgs = []
        sysf = req.get("system")
        if isinstance(sysf, str) and sysf:
            msgs.append({"role": "system", "content": sysf})
        elif isinstance(sysf, list):
            for b in sysf:
                if b.get("text", "").startswith("x-anthropic-billing-header"):
                    continue
                if b.get("type") == "text" and b.get("text"):
                    msgs.append({"role": "system", "content": b["text"]})
        n_static = len(msgs)
        convo = list(req.get("messages", []))
        if len(convo) >= 2 and convo[0]["role"] == "user" and convo[1]["role"] == "system":
            convo = [convo[1], convo[0]] + convo[2:]
        for m in convo:
            role, content = m["role"], m.get("content")
            if isinstance(content, str):
                msgs.append({"role": role, "content": content})
                continue
            if role == "system":
                msgs.append({"role": "system", "content": "\n".join(
                    x.get("text", "") for x in content or [] if x.get("type") == "text")})
            elif role == "user":
                texts = []
                for b in content or []:
                    t = b.get("type")
                    if t == "tool_result":
                        txt = _text_of(b.get("content"))
                        msgs.append({"role": "tool", "tool_call_id": b.get("tool_use_id"),
                                     "content": ("Error: " + txt) if b.get("is_error") else txt})
                    elif t == "text":
                        texts.append(b.get("text", ""))
                    elif t == "image":
                        texts.append("[image omitted: this local model is text-only]")
                    elif t == "document":
                        src = b.get("source") or {}
                        texts.append(src.get("data", "") if src.get("type") == "text" else "[document omitted]")
                if texts:
                    msgs.append({"role": "user", "content": "\n\n".join(texts) if len(texts) > 1 else texts[0]})
            else:
                text, calls, think = [], [], []
                for b in content or []:
                    t = b.get("type")
                    if t == "text" and b.get("text"):
                        text.append(b["text"])
                    elif t == "thinking" and b.get("thinking"):
                        think.append(b["thinking"])
                    elif t == "tool_use":
                        calls.append({"id": b.get("id"), "type": "function",
                                      "function": {"name": b.get("name"), "arguments": b.get("input") or {}}})
                am = {"role": "assistant", "content": "".join(text)}
                if think:
                    am["reasoning_content"] = "".join(think)
                if calls:
                    am["tool_calls"] = calls
                msgs.append(am)
        tools = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                                   "parameters": t["input_schema"]}}
                 for t in req.get("tools") or [] if "input_schema" in t]
        return msgs, tools, n_static

    def parser(self, on_delta, starts_in="reasoning", tools=None):
        return Parser(self, on_delta, starts_in, tools)


def _text_of(content):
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


# ---- reply parsing ---------------------------------------------------------------------------------------------------

_CALL_RE = re.compile(r"^\r?\n?<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\s*$", re.DOTALL)
_ARG_RE = re.compile(r"(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>", re.DOTALL)


def _schema_type(schema):
    if not isinstance(schema, dict):
        return None
    t = schema.get("type")
    if isinstance(t, str):
        return t.lower()
    if isinstance(t, list):
        return next((str(x).lower() for x in t if x != "null"), "null")
    for k in ("anyOf", "oneOf"):
        if isinstance(schema.get(k), list):
            ts = [_schema_type(c) for c in schema[k]]
            return next((x for x in ts if x and x != "null"), None)
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    return None


def decode_value(raw, schema=None):
    """A parameter's text -> its value: kept as text for string parameters, else JSON when it parses as the schema's
    type (as the model folder's qwen4_detector does)."""
    kind = _schema_type(schema)
    if kind == "string":
        return raw
    try:
        v = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return raw
    ok = {"integer": lambda x: isinstance(x, int) and not isinstance(x, bool),
          "number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool),
          "boolean": lambda x: isinstance(x, bool), "object": lambda x: isinstance(x, dict),
          "array": lambda x: isinstance(x, list), "null": lambda x: x is None}.get(kind)
    if kind == "integer" and isinstance(v, float) and v.is_integer():
        return int(v)
    return v if ok is None or ok(v) else raw


def parse_call(body, tools=None):
    """The text between <tool_call> and </tool_call> -> (name, arguments) or None."""
    m = _CALL_RE.match(body)
    if m is None:
        return None
    name = m.group("name").strip()
    props = {}
    for t in tools or []:
        fn = t.get("function", {})
        if fn.get("name") == name:
            props = (fn.get("parameters") or {}).get("properties") or {}
    args = {a.group("key"): decode_value(a.group("value"), props.get(a.group("key")))
            for a in _ARG_RE.finditer(m.group("body").replace("\r\n", "\n"))}
    return name, args


class Parser:
    """Streams a reply's tokens into on_delta(kind, value): kind "reasoning" or "content" with text, or "tool" with an
    OpenAI tool call dict ({"id", "type", "function": {"name", "arguments" (JSON text)}}). Text is decoded per segment
    (a token split inside a UTF-8 character waits for the rest). Whitespace-only text between blocks (after
    </think>, between tool calls) is held and sent only if text follows; the reply's outer whitespace is dropped, as
    the encoder strips it when the reply comes back in the history."""

    def __init__(self, chat, on_delta, starts_in="reasoning", tools=None):
        self.c, self.on_delta, self.tools = chat, on_delta, tools
        self.kind = starts_in
        self.seg, self.held = [], ""
        self.started = {"reasoning": False, "content": False}
        self.tool_buf = None
        self.tool_calls, self.text = [], {"reasoning": "", "content": ""}
        self.bad_calls = 0

    def _emit_text(self, s):
        k = self.kind
        if not self.started[k]:
            s = (self.held + s).lstrip()
            self.held = ""
            if not s:
                return
            self.started[k] = True
        else:
            s = self.held + s
            self.held = ""
            if not s.strip():
                self.held = s
                return
            body = s.rstrip()
            self.held = s[len(body):]
            s = body
        self.text[k] += s
        self.on_delta(k, s)

    def _flush(self, final=False):
        if not self.seg:
            return
        s = self.c.tok.decode(self.seg)
        if s.endswith("�") and not final:
            return
        self.seg = []
        self._emit_text(s)

    def feed(self, t):
        c = self.c
        if self.tool_buf is not None:
            if t == c.TC_C:
                self._finish_tool()
            else:
                self.tool_buf.append(t)
            return
        if t == c.THINK_C:
            self._flush(True)
            self.held, self.kind = "", "content"
        elif t == c.THINK_O:
            self._flush(True)
            self.held, self.kind = "", "reasoning"
        elif t == c.TC_O:
            self._flush(True)
            self.held, self.tool_buf = "", []
        elif t == c.IM_END:
            self._flush(True)
        else:
            self.seg.append(t)
            self._flush()

    def _finish_tool(self):
        raw = self.c.tok.decode(self.tool_buf)
        self.tool_buf = None
        r = parse_call(raw, self.tools)
        if r is None:  # not a call the format allows: pass the text on, as the model wrote it
            self.bad_calls += 1
            k, self.kind = self.kind, "content"
            self._emit_text("<tool_call>" + raw + "</tool_call>")
            self.kind = k
            return
        name, args = r
        tc = {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
              "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
        self.tool_calls.append(tc)
        self.on_delta("tool", tc)
        self.kind = "content"

    def close(self):
        self._flush(True)
        if self.tool_buf is not None:  # cut off inside a call (max_tokens): pass the text on
            raw = self.c.tok.decode(self.tool_buf)
            self.tool_buf = None
            self.kind = "content"
            self._emit_text("<tool_call>" + raw)
