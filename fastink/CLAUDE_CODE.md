# Using fastink with Claude Code

fastink serves the Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`), so
Claude Code can run on the local model. Variable names below were checked against the Claude
Code docs (code.claude.com/docs/en/env-vars, llm-gateway, llm-gateway-protocol) for CLI 2.1.3xx.

## 1. Start the server

```sh
./serve.sh            # http://127.0.0.1:8080, 200k context, thinking effort capped at medium
```

Defaults: `--max-ctx 204800`, `--prefill-chunk 1024`, `--cache-gb 5` (conversations kept in
memory), `--cache-dir <repo>/cache` + `--disk-cache-gb 8` (system-prompt checkpoints on disk),
`--anthropic-effort none` (a request without a `thinking` field gets no thinking, as on the
Anthropic API), `--max-effort medium` (cap, below).

## 2. Launch Claude Code

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_AUTH_TOKEN=local \
ANTHROPIC_MODEL=mlx4 \
CLAUDE_CODE_MAX_CONTEXT_TOKENS=200000 \
CLAUDE_CODE_AUTO_MODE_SERVER=0 \
CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1 \
CLAUDE_CODE_ATTRIBUTION_HEADER=0 \
CLAUDE_CODE_DISABLE_TERMINAL_TITLE=1 \
claude
```

For managed sessions, the same values can go in the `env` key of a settings file:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:8080",
    "ANTHROPIC_AUTH_TOKEN": "local",
    "ANTHROPIC_MODEL": "mlx4",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "200000",
    "CLAUDE_CODE_AUTO_MODE_SERVER": "0",
    "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
    "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
    "CLAUDE_CODE_DISABLE_TERMINAL_TITLE": "1"
  }
}
```

| Variable | Why |
|---|---|
| `ANTHROPIC_BASE_URL` | Send requests to fastink. |
| `ANTHROPIC_AUTH_TOKEN` | Any value works; the server doesn't check it. The docs say a base URL alone doesn't replace a claude.ai login, so a credential is required. With an auth token (not `ANTHROPIC_API_KEY`), background requests use the main model too. |
| `ANTHROPIC_MODEL` | Any name: the server serves one model and ignores the field. |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | Claude Code assumes a 1M window for unrecognised models (since 2.1.323). Match the server's `--max-ctx` so compaction happens in time. |
| `CLAUDE_CODE_AUTO_MODE_SERVER=0` | Auto mode's server-side review can't run through a local gateway. With `0`, Claude Code sends its own classifier requests, which also go to the local model (see below). The docs mark this setting as temporary. |
| `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1` | Drops pre-release beta headers and fields that a local server can't honour. |
| `CLAUDE_CODE_ATTRIBUTION_HEADER=0` | Omits the per-version attribution block at the top of the system prompt. The server strips it anyway; this just keeps requests clean. |
| `CLAUDE_CODE_DISABLE_TERMINAL_TITLE=1` | Skips the session-title side request (~800 tokens prefill plus a short decode, queued behind or ahead of real work). Optional: the terminal title stops updating. |

Optional extras:
- `CLAUDE_CODE_EFFORT_LEVEL=low|medium|high|xhigh|max` sets the effort Claude Code requests.
  The server cap (below) still applies.
- `CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK=1`: if a stream fails mid-way, Claude Code
  otherwise retries non-streaming, which re-runs the whole request on a one-request-at-a-time
  server.

## 3. What to expect

- **The very first request is slow.** Tool declarations, system prompt and environment context
  come to 25–46k tokens depending on your MCP servers and plugins (each tool costs prefill):
  2–5 minutes on an M1 Max. Checkpoints of it are saved to disk, so later sessions (even after a
  server restart) prefill only their first message plus the ~600-token reminder block. The
  environment context ends with today's date, so the first session of each day re-prefills
  that ~3k-token part once.
- **After that, each turn only prefills what's new** (your message, tool results, the previous
  reply). The previous reply is usually prefilled while you read it and type (the server does this
  once it's idle for 0.3 s, `--predict`), so a follow-up prompt starts almost at once.
  Decode, measured like Claude Code's requests (thinking at medium, temperature 1) on a
  prompt about code: 55–60 tok/s at 23k context, 55–70 at 61k, about 45 at 96k (2026-12-04).
  Text the drafter predicts well, such as code being copied or edited, comes out faster.
- **Changing tools or MCP servers invalidates the whole cache.** The rendered prompt starts with
  the tool declarations, so any change there means a full re-prefill. The same goes for a new
  Claude Code version that changes its system prompt.
- **Changing the effort level** keeps the system-prompt checkpoint but re-prefills the
  conversation, because the effort line sits between the two.
- One request runs at a time; others queue.
- **Files and tool output can't fake message boundaries.** Strings like `<|message_system|>` in a
  file, web page or command output reach the model as plain text, never as its control tokens.
  Ordinary prompt injection (instructions written in that text) still works as with any model.
  Details, and what the server exposes and writes to disk: [SECURITY.md](../SECURITY.md).

## 4. Thinking-effort cap

The server lowers any requested effort above the cap (default `medium`). Claude Code asks for
`high` on main requests, which roughly doubles answer length on this model for little gain.

```sh
curl -s localhost:8080/admin/effort                                   # {"effort_cap": "medium", ...}
curl -s localhost:8080/admin/effort -d '{"cap": null}'                # lift the cap
curl -s localhost:8080/admin/effort -d '{"cap": "medium"}'            # restore it
./serve.sh --max-effort ''                                            # start without a cap
```

The change applies from the next request. Each change re-prefills the current conversation once.

## 5. Auto mode

With `CLAUDE_CODE_AUTO_MODE_SERVER=0`, the auto-mode safety classifier runs on the same local
model. Its prompt is about 34k tokens and almost the same for every check, so it gets its own
cached slot and disk checkpoint. Each check is a request with thinking off that answers in ~8
tokens; an action it flags gets a second stage, sent twice (two votes), each writing a few hundred
tokens of reasoning. Measured with Claude Code 2.1.326:
- **Warm** (the classifier prompt checkpointed, in memory or on disk): about 1 s per permission
  decision. A flagged action takes ~25 s more for the second stage.
- **First check after the classifier prompt changed** (first use, or a Claude Code update that
  changes it): the prompt prefills for ~65 s, past Claude Code's 60 s classifier timeout.
  Claude Code then switches that session's classifier to the main model with another prompt
  version, which resumes where the first request stopped: that decision takes ~75 s, the next
  ones 1-5 s, and later sessions start warm. To take that wait up front, run any auto-mode
  command once after updating Claude Code.
- The server starts the reply as text when a request turns thinking off, and gives no thinking
  to requests that don't mention it (`--anthropic-effort none`). Without that, the model thought
  before answering: it overran the classifier's 64-token limit (9 s per decision), and after the
  switch each check took ~28 s (45 s with the second stage).
- **Quality caveat:** the classifier's judgement comes from a 4-bit local model, not
  the model auto mode was designed around. For work where a wrong "allow" would be costly, use
  manual permission prompts instead.
