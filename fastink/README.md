# fastink: custom decode engine + server for Inkling 2 Mini on Apple Silicon

`./serve.sh` starts the server on http://127.0.0.1:8080: OpenAI-compatible under `/v1`, plus the
Anthropic Messages API for Claude Code (setup: [CLAUDE_CODE.md](CLAUDE_CODE.md)). Options
(`--help` for all): `--host`, `--port`, `--max-ctx` (default 204800), `--prefill-chunk` (1024),
`--cache-gb` (5, conversations kept in memory), `--cache-dir` / `--disk-cache-gb` (system-prompt
checkpoints on disk, 8), `--max-effort` (thinking-effort cap, default medium), `--anthropic-effort`
(effort for Anthropic requests that ask for no thinking setting at all: default `none`, as on the Anthropic API), `--wired-gb`
(MLX memory kept unswappable: default the GPU's recommended working set, ~25 GiB on a 32 GB M1 Max,
leaving ~7 GB for macOS and other apps; `0` turns it off), `--spec-k` (speculative decoding with the
DFlash2 drafter in `--drafter`, default `models/dflash2`: at most this many drafted tokens per round,
default 7, `0` turns it off; ~0.75 GB more memory; env `INK_SPEC_DYNAMIC=0` brings back the older windowed choice of K), `--gpu-keepalive` (seconds after a request
during which a tiny GPU kernel every 0.5 s keeps the GPU from powering down, default 600; saves
~0.2 s on the next request, `0` turns it off), `--predict` (after an Anthropic reply, prefill it
while the client is idle, since its next request re-sends it: `end_turn` by default, `all` adds
replies that end in tool calls, `off`), `--telemetry DIR` (record GPU clock, power and temperatures
every second, and for each request its timings and how many reply tokens were thinking, prose, code
or tool calls, into DIR: numbers and labels only, no prompt or reply text; off by default;
`fastink/telemetry.py`, summarized by `tools/telemetry_report.py`).

With no options the server already runs every tuned setting. The `INK_*` environment variables
are switches for A/B runs and debugging, and their defaults are the measured winners
([HARDWARE.md](HARDWARE.md)). The options worth choosing are `--max-effort` (thinking costs time),
`--predict all`, and `--cache-gb` / `--max-ctx` on a Mac with more memory.

- `POST /v1/chat/completions`: streaming and non-streaming, `temperature`, `top_p`,
  `top_k`, `seed`, `max_tokens`, `stop`, `reasoning_effort` (none/minimal/low/medium/high/xhigh/max),
  `tools`, and `tool_calls` responses. Thinking is returned as `reasoning_content`.
  Send it back in assistant messages so multi-turn prompts hit the prefix cache.
- `POST /v1/messages`, `POST /v1/messages/count_tokens` (Anthropic Messages API).
- `GET /v1/models`, `GET /health`, `GET|POST /admin/effort` (read or change the effort cap), `GET|POST /admin/spec` (`{"draft": bool, "fallback": bool}`: speculation and its plain-step fallback, for A/B runs).
- One request runs at a time; other requests queue.
- Prefix cache: several conversations stay in memory, with checkpoints at the system prompt
  and the last message boundary. A prompt that extends a cached one only prefills the new suffix.

## Design
- Prefill uses mlx-vlm's batched forward pass in float16, committing after each decoder layer
  to bound memory. Attention runs in one fused Metal kernel (`band_attn.py`) that reads the
  global layers' 8-bit KV directly.
  The attention-residual mixing, loop controllers and short convolutions also run as fused
  kernels (`prefill_ops.py`, `INK_PF_OPS=0` turns them off).
  The experts (NVFP4 in layers 0–19, MXFP8 in 20–23) run as grouped GEMM kernels with the SwiGLU
  fused in (`prefill_moe.py`, `INK_PF_MOE=0` turns them off).
- Decode uses `engine.py` + `kern.py`, which run about 10 fused Metal kernels per layer visit
  through `mx.fast.metal_kernel`:
  - NVFP4/MXFP8 expert gate/up and down kernels with the combine, conv and residual fused in.
  - A router with top-k selection.
  - Affine 4-bit matvecs with the conv and residual fused in.
  - Attention, plus a split-K variant for contexts above 512 tokens.
  - Attention-residual mixing, the loop controllers and the message bank.
- The whole decode step is encoded into one command buffer
  (`MLX_MAX_MB_PER_BUFFER`/`MLX_MAX_OPS_PER_BUFFER` set high).
- Speculative decoding (`spec.py`, `draft.py`): the DFlash2 drafter proposes up to 7 tokens from the
  target's hidden features; `Engine.verify` checks them in one pass (`kern_t.py`). Rounds stay on the
  GPU and are pipelined. The GPU picks how many drafts each round checks from the drafter's confidence
  and masks the other verify rows. The loop falls back to plain steps when drafts stop landing
  (prose, temperature 1). The drafter's lm_head covers only the 32k most frequent token ids
  (`draft_vocab.npy`, from `tools/draft_vocab.py`; env `INK_DRAFT_VOCAB=0` restores the full vocab).

Hardware-specific choices (what was tuned for the M1 Max 32 GB and how to re-check on another Mac): [HARDWARE.md](HARDWARE.md).
What the kernels assume about the model, and what to do with a different checkpoint: [MODEL.md](MODEL.md).
Security (special-token strings in client text, no authentication, what is written to disk): [SECURITY.md](../SECURITY.md).

## Checks

Run from the repo root with `PYTHONPATH=.`. There is no CI; run these after changing the
matching code.

Without the model (random weights, safe while the Mac is in use; exit status 1 on failure):

| Script | Covers | Time |
|---|---|---|
| `tools/prefix_cache_test.py` | Prefix cache reuse paths (live, rewind, fork, disk root, cancel, eviction) through the server's worker loop and prefill. Logits must equal an uncached prefill bit for bit. Also prefills that fail part-way (simulated GPU out of memory): rollback to the last intact checkpoint, and nothing left alive. | ~15 s |
| `tools/render_test.py` | Needs only the tokenizer files. Anthropic request rendering (per-message encoding cache, cache_control hints) vs a plain full render and encode. Special-token strings in every client field, through both endpoints' renderers: the ids decode to the request's text, and the only control tokens are the template's ([SECURITY.md](../SECURITY.md)). | ~1 min |
| `tools/kv_grow_test.py` | Global KV buffer sizing, atomic `reserve`, and `Engine.grow` (decode past the reserved reply room) keeping every row. | ~1 s |
| `tools/band_attn_test.py` | Fused prefill attention kernel vs stock (sliding) and the MLX-op path (global, up to 40k keys). `bench` adds timings and 128k. | ~5 s |
| `tools/prefill_ops_test.py` | Fused prefill kernels (attention residual, loop controllers, short convolutions) vs stock mlx-vlm at the model's shapes; short convolutions bit for bit. `bench` adds per-call times. | ~5 s |
| `tools/prefill_moe_test.py` | Grouped NVFP4 / MXFP8 expert kernels vs stock `SwitchGLU` at the model's shapes: balanced, skewed and single-expert routing, both NVFP4 global-scale conventions; rows bit-identical whatever else is in the batch; stock fallback for short inputs, other formats and out-of-range MXFP8 scales. `bench` adds times. | ~5 s |

With the model (loads ~16 GB; don't run alongside other heavy work; results printed, not pass/fail):

| Script | Covers |
|---|---|
| `tools/test_engine.py [N]` | Engine decode vs mlx-vlm decode, teacher-forced: logit differences and top-1 agreement. |
| `tools/band_e2e.py [n_tokens] [chunk]` | Fused prefill attention on vs off: final logits KL and per-chunk times. |
| `tools/fp16_prefill.py`, `tools/qprefill_test.py` | fp16 prefill and the 8-bit KV cache vs bf16. |
| `tools/oom_recovery.py [CHUNK]` | Starts its own servers. A real GPU out-of-memory error (a 16k prefill chunk): the request gets an HTTP error, memory is freed, the conversation rolls back to its checkpoint, and the answers after it are token-identical to a server that never failed. Pass/fail, ~2 min. |
| `tools/server_bench.py PORT 0,1 0,1` | Against a running server: decode tok/s on the `tools/cc_prompts.py` conversations at each temperature and seed (HARDWARE.md's speculative decoding table). |
| `tools/agent_sim.py run OUT.json` / `compare A B` | Against a running server: cache reuse over a simulated agent session; cached answers token-identical to uncached ones. |
| `tools/telemetry_report.py DIR [--since DAY] [--csv F]` | No model needed. Summarizes a `--telemetry` recording: time at each GPU temperature, decode and prefill speed by context length and GPU clock, tokens per speculation round by kind of text (thinking, prose, code, each tool), and whether long sessions slow down. |

The other scripts in `tools/` are benchmarks used for tuning; HARDWARE.md says which one
re-checks which setting.
