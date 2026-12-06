# fastink

A decode engine and server for [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
(4-bit MLX) on Apple Silicon. It serves the OpenAI chat API and the Anthropic Messages API, so
Claude Code can run on the local model.

- **Decode** runs in hand-written Metal kernels: about 10 fused kernels per layer visit, with the
  whole step encoded into one command buffer.
- **Speculative decoding** uses the DFlash2 drafter. The GPU picks how many drafts each round
  verifies, and the loop falls back to plain steps when drafts stop landing. The full model checks
  every draft before it is used.
- **A prefix cache** is built for agent traffic. Several conversations stay in memory, system-prompt
  checkpoints are kept on disk, and a prompt that extends a cached one only prefills the new part.

## Speed

fastink against stock llama.cpp and stock mlx-vlm, serving the same model on the same Mac (M1 Max, 32 GB).
Every number below is measured through each engine's own OpenAI-compatible server, one engine at a time.
[How this was measured](#how-this-was-measured) has the details.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/decode-dark.svg">
  <img alt="Bar chart of decode speed in Claude Code-like agent turns, median tokens per second: fastink 96.5, fastink without its drafter 67.2, llama.cpp 22.9, mlx-vlm 22.3, llama.cpp with the DSpark drafter 16.4." src="docs/charts/decode-light.svg">
</picture>

**Decode.** In Claude Code-like agent turns, fastink decodes 96.5 tok/s (median): 4.2× llama.cpp (22.9) and
4.3× mlx-vlm (22.3). Without its drafter it still decodes 67.2 tok/s. llama.cpp's own drafter for this
model, DSpark, made it slower here (16.4 tok/s).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/prefill-dark.svg">
  <img alt="Line chart of prefill speed against prompt length, 1k to 200k tokens. fastink runs from 541 to 566 tokens per second up to 8k, 456 at 60k and 312 at 200k. llama.cpp runs from 202 to 155 up to 16k and swaps at 24k; with --cache-ram 0 it continues to 94 at 60k and 59 at 96k. mlx-vlm runs at about 300 up to 8k and runs out of GPU memory at 16k; with prefill step 512 it reaches 229 at 60k and runs out of memory at 96k." src="docs/charts/prefill-light.svg">
</picture>

**Prefill and long context.** fastink prefills 561 tok/s at 8k and 456 tok/s at 60k. It keeps going without
swapping to 200k, the model's full context, at 312 tok/s. llama.cpp as shipped started swapping at 24k,
once its 8 GB prompt cache filled up (see below). With that cache off (`--cache-ram 0`, dashed) it reached
60k at 94 tok/s, and 96k at 59 tok/s with 1.1 GB of memory left: 27 minutes for one prompt, against 4 for
fastink. mlx-vlm ran out of GPU memory between 10k and 12k tokens with its defaults. With a smaller prefill
step (`--prefill-step-size 512`, dashed) it reached 60k at 229 tok/s, and ran out at 96k.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/session-dark.svg">
  <img alt="Line chart of the total time spent waiting for first tokens over a replayed agent session, against the context at each turn. fastink waits 87 seconds in total by 42k, 118 by 55k and 630 by 197k. llama.cpp with an 8-bit KV cache waits 379 seconds by 42k and 565 by 55k. mlx-vlm waits 77 seconds by 11k, then runs out of GPU memory; with its prefix cache and prefill step 512 it waits 137 seconds by 33k, then refuses the next turn." src="docs/charts/session-light.svg">
</picture>

**Agent sessions.** This replays an agent session in which each turn reads one more source file. fastink and
llama.cpp both keep the conversation cached, so each turn only prefills the new file. The difference is
prefill speed deep into a long context. By 55k fastink had waited 118 s for first tokens in total, and
llama.cpp 565 s. fastink went on to 197k in 53 turns (630 s). llama.cpp finished the session only with an
8-bit KV cache (`-ctk q8_0 -ctv q8_0`, dashed; fastink's cache is 8-bit too). With its default 16-bit
cache, swap grew 1 GB by turn 12 (44k). By default mlx-vlm keeps no cache between requests and
re-prefills the whole conversation each turn; it ran out of GPU memory at turn 4 (17k). With its prefix
cache and a 512-token prefill step it reached 33k (137 s; fastink 65 s), then refused the next turn as over
its memory budget.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/next-turn-dark.svg">
  <img alt="Line chart of seconds to first token for a follow-up turn, against conversation length. fastink takes 0.5 to 0.6 seconds up to 60k, 0.8 at 128k and 1.0 at 200k. llama.cpp takes 1.4 seconds at 4k, 1.7 at 16k, 2.1 at 32k and 3.0 at 60k. mlx-vlm takes 13.5 seconds at 4k; with its prefix cache 1.6 seconds at 4k, then runs out of memory at 16k." src="docs/charts/next-turn-light.svg">
</picture>

**Next turn.** When a conversation continues, fastink starts answering in 0.5–0.6 s up to 60k and in 0.95 s
at 200k. llama.cpp takes 1.4 s at 4k and 3.0 s at 60k. mlx-vlm without its prefix cache re-reads the whole
conversation (13.5 s at 4k). With that cache it takes 1.6 s at 4k, but it ran out of memory at 16k.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/decode-context-dark.svg">
  <img alt="Scatter chart of decode speed for each reply against context length, log scale from 1k to 200k. fastink's dots sit between about 85 and 115 tokens per second up to 50k and fall to about 44 at 200k; without its drafter they fall from 72 to 50 at 60k. llama.cpp and mlx-vlm sit between 18 and 24 tokens per second up to 60k; llama.cpp falls to 13 at 96k." src="docs/charts/decode-context-light.svg">
</picture>

**Decode at depth.** Every engine decodes more slowly as the context grows. At 60k fastink decodes 50 tok/s
without its drafter, against 19 tok/s for llama.cpp and 18 for mlx-vlm. At 96k, llama.cpp is down to
13 tok/s and fastink, with its drafter, decodes 54. fastink still decodes 44 tok/s at 200k.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/energy-dark.svg">
  <img alt="Bar chart of energy per decoded token in agent turns, median joules: fastink 0.37, fastink without its drafter 0.50, mlx-vlm 1.01, llama.cpp 1.16, llama.cpp with the DSpark drafter 1.28." src="docs/charts/energy-light.svg">
</picture>

**Energy.** Faster decode at similar power means less energy per token. fastink uses 0.37 J per token,
against 1.16 J for llama.cpp and 1.01 J for mlx-vlm: about a third. This counts CPU, GPU and DRAM during
decode.

| | fastink | llama.cpp | mlx-vlm |
|---|---|---|---|
| Agent turns, decode tok/s (median) | 96.5 | 22.9 | 22.3 |
| Energy per token, J | 0.37 | 1.16 | 1.01 |
| Prefill tok/s at 8k / 32k / 60k | 561 / 504 / 456 | 176 / 127 / 94 ¹ | 301 / 254 ² / 229 ² |
| Next turn at 32k, s | 0.55 | 2.1 ¹ | — ³ |
| Agent session, total wait to 55k, s | 118 | 565 ⁴ | — ⁵ |
| Longest prompt that ran | 200k | 16k; 96k ¹ | 8k; 60k ² |

¹ With `--cache-ram 0`; as shipped, llama.cpp swapped from 24k. ² With `--prefill-step-size 512`; as shipped,
mlx-vlm ran out of GPU memory by 12k. ³ Out of GPU memory before 32k (with its prefix cache: 1.6 s at 4k).
⁴ With an 8-bit KV cache and `--cache-ram 0`; with the default 16-bit cache it swapped at 44k. ⁵ Out of GPU
memory at 17k; with its prefix cache and prefill step 512, it refused the turn at 39k.

### Speculative decoding

Decode tok/s by conversation, from the agent turns above. Each cell is the mean over 3 seeds at temperature
1 (the server default), with thinking effort medium and replies up to 1024 tokens. The prompts are Claude
Code-like conversations of 0.6–3.2k tokens (`tools/cc_prompts.py`).

| Conversation | Plain decode | With speculation |
|---|---|---|
| bash_tool | 74.2 | 128.2 |
| code_write | 65.6 | 116.9 |
| edit_tool | 66.0 | 91.2 |
| explain | 68.4 | 102.5 |
| prose | 65.8 | 89.2 |
| rewrite_file | 69.9 | 107.3 |

Overall that's 1.40× plain decode (93.0 against 66.2 tok/s, all tokens over all decode time). At temperature 1
the two runs sample different replies, of different lengths, so single rows vary more than the total. These
numbers come from one machine. [fastink/HARDWARE.md](fastink/HARDWARE.md) lists what was tuned to it, and how
to re-check each setting on another Mac.

### How this was measured

- **Machine:** M1 Max, 32 GB, macOS 26.7.3, plugged in, other apps closed. One engine ran at a time, with a
  60 s pause between runs.
- **Model:** Inkling 2 Mini, 4-bit. fastink and mlx-vlm load the same MLX checkpoint
  (`lmstudio-community/Inkling-2-Mini-MLX-4bit` at `af9152e`). llama.cpp loads Unsloth's UD-Q4_K_M GGUF
  (`unsloth/Inkling-2-Mini-GGUF` at `8078d14`, `Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf`), its
  closest 4-bit quant. The two quants are not bit-identical, so replies are compared only within an engine.
- **Versions:** fastink at 4bbd0f5; llama.cpp build 12825 (6d8a8886f, 2026-11-27, Metal); mlx-vlm 0.8.1 on
  MLX 0.32.5.
- **Settings:** each engine as shipped, plus what it needs to load this model. Requests send only
  `temperature` (plus `reasoning_effort`). Sampling settings stay at each server's defaults, as Claude Code
  leaves them.
  - fastink: `./serve.sh` defaults (k8v8 KV cache, DFlash2 drafter, 200k context). The on-disk prefix
    cache was limited to 1 GB to save disk space (`--disk-cache-gb 1`; the default is 8). The runs
    without the drafter use `--spec-k 0`.
  - llama.cpp: `llama-server -np 1 -fa on --jinja -c <ctx>`. llama.cpp reserves the whole KV cache at
    start, so `-c` was set per run: 32768 for prompts up to 32k, 65536 for 48k and 60k, 98304 for 96k.
    By default llama-server also keeps up to 8 GB of past prompts in RAM (`--cache-ram 8192`). With that
    cache on, it started swapping once a few long conversations were cached: at 24k after a run of shorter
    prompts, and at the second 48k prompt on a freshly started server. The dashed llama.cpp lines use
    `--cache-ram 0`, which turns that RAM cache off; the server still reuses the conversation it holds in
    its slot. Prefill and decode speeds were the same either way. The DSpark run uses `--cache-ram 0` too,
    and so does the 8-bit KV run (`-ctk q8_0 -ctv q8_0`, like fastink's k8v8 cache), which is the session
    chart's dashed line. Against the default 16-bit cache it prefilled at the same speed and decoded 8%
    slower at 60k (17.1 against 18.6 tok/s), but its wired memory peaked 1 GB lower and it did not swap.
    Its own `llama-bench` on the same file gives 188 tok/s prefill (`pp2048`) and 23.5 tok/s decode
    (`tg128`) with flash attention on, matching the server (196 and 23.4 tok/s at 2k and 1k), so the server
    adds nothing. With flash attention off, prefill is 10–20% faster (207 tok/s, and 166 against 137 at
    8k deep) but decode at 8k is slower (20.6 against 22.4 tok/s); the server runs used it on.
  - mlx-vlm: `python -m mlx_vlm.server --model models/mlx4`. Two settings help it on this Mac and are shown
    as dashed lines. `--prefill-step-size 512` helps because the default 2048 runs out of GPU memory
    between 10k and 12k tokens; after that the server answers every request with an error until it is
    restarted. `APC_ENABLED=1` turns on its prefix cache, which is off by default. Its own
    `mlx_vlm.generate` command gives the same speed as the server (343 tok/s prefill and 22.5 tok/s decode
    at 1k), so the server's batching is not the cause.
  - Drafters: fastink's DFlash2, and llama.cpp's DSpark drafter (`--spec-type draft-dspark`) as a
    separate bar.
- **Timing:** on the client, from the streamed reply. Time to first token is the wait. Decode tok/s runs
  from the first streamed token to the last.
- **Agent turns:** the 6 Claude Code-like conversations in `tools/cc_prompts.py` (system prompt and 4
  tools, 0.6–3.2k tokens), temperature 1, thinking effort medium, up to 1024 tokens, 3 seeds each.
- **Long prompts:** mlx-vlm's own source code as text, 3 different slices per length, then a question;
  temperature 0, 256 tokens. A follow-up turn adds a fixed reply and a new question. The charts show the
  median and whiskers from the lowest to the highest of the 3.
- **Session:** a replayed agent session. Read tool results are whole source files, and the assistant turns
  are scripted, so every engine sees the same prompts. The server replies after each tool result.
- **Memory:** a watchdog sampled memory every second. It stopped an engine if swap grew 3 GB, free memory
  stayed under 1 GB, or free disk fell under 4 GB. A length where a request failed, or where swap grew
  1 GB, ends that engine's line. In a session, swap counts from the first turn. A full disk stops macOS
  from swapping, so it kills processes instead. mlx-vlm's prefix cache once wrote 15 GB and filled the disk.
  The three runs made while the disk was full were discarded and re-run. From then on the cache was limited
  to 8 GB on disk (`APC_DISK_MAX_GB=8`; the default is 20) and deleted after each run.
- **Energy:** CPU + GPU + DRAM power from macOS's IOReport energy counters, sampled once a second by
  `python -m fastink.telemetry` (no sudo). It is integrated over each reply's decode time and divided by
  the reply's tokens. The display and the rest of the machine are not counted.
- **Thinking:** the long-prompt and session requests send `reasoning_effort: "none"`. fastink then answers
  without thinking. llama.cpp and mlx-vlm think anyway, so their 256 tokens are all reasoning. This changes
  what the replies say, not how fast tokens come, and every engine decodes the same number of tokens.
- **Output check:** at temperature 0 (follow-up, session and short prompts), fastink with and without its
  drafter gave identical replies to 25 of 33 prompts. The other 8 split after 4 to 156 tokens. The
  drafter's tokens are checked by a verify pass that sums in a different order from a single decode step,
  so a near-tie can go the other way ([fastink/HARDWARE.md](fastink/HARDWARE.md)). llama.cpp with and
  without DSpark gave identical replies to all 3 prompts compared.

Raw results, the summary and the scripts: `bench/2026-12-05-engines/`, `tools/engine_compare.py`,
`tools/engine_charts.py`.

## Requirements

- **Mac:** Apple Silicon. fastink was developed and tuned on an M1 Max with 32 GB. The 4-bit model
  is 16 GB, so Macs with less memory are untested. Other chips should run it, but the tuned
  constants may not be their best.
- **macOS:** 14 or newer, since MLX 0.32.5 has no wheels for older versions. fastink was developed
  on macOS 26.
- **Python and libraries:** Python 3.12 and the versions in `requirements.txt`. mlx-vlm must be
  0.8.1 exactly.

## Setup

```sh
uv venv --python 3.12 .venv               # or: python3.12 -m venv .venv
uv pip install -r requirements.txt        # or: .venv/bin/pip install -r requirements.txt

# The model (16 GB) and the drafter (0.9 GB), at the revisions fastink was tested with:
.venv/bin/hf download lmstudio-community/Inkling-2-Mini-MLX-4bit \
    --revision af9152e595415dd13dce300f88fcadbc845fb659 --local-dir models/mlx4
.venv/bin/hf download incoai/Inkling-2-Mini-DFlash2 \
    --revision 4f9088ea66c21f2b99ed657d1941c306b03e84d2 --local-dir models/dflash2

./serve.sh                                # http://127.0.0.1:8080
```

`./serve.sh --spec-k 0` runs without the drafter. That saves ~0.75 GB of memory.

## Docs

- **[fastink/README.md](fastink/README.md):** server options, endpoints, design, and the test
  scripts.
- **[fastink/CLAUDE_CODE.md](fastink/CLAUDE_CODE.md):** using fastink with Claude Code.
- **[fastink/HARDWARE.md](fastink/HARDWARE.md):** every hardware-specific choice, the measurements
  behind it, and what was tried and rejected.
- **[fastink/MODEL.md](fastink/MODEL.md):** what the kernels assume about the checkpoint.
- **[SECURITY.md](SECURITY.md):** nothing is authenticated. The server listens on 127.0.0.1 by
  default.
- **`tools/`:** the tests, plus the benchmarks behind HARDWARE.md. Run them from the repo root with
  `PYTHONPATH=.`. Some of them use mlx-vlm's sources as test text, read from
  `.venv/lib/python3.12/site-packages`, so keep the venv at `.venv`.

## Acknowledgements

- **Inkling 2 Mini:** by Thinking Machines, Apache-2.0. The 4-bit MLX conversion is by the LM
  Studio community. The weights are not included in this repo.
- **DFlash2 drafter:** `incoai/Inkling-2-Mini-DFlash2`, Apache-2.0, from
  [DFlash](https://github.com/z-lab/dflash).
- **[MLX](https://github.com/ml-explore/mlx) and [mlx-vlm](https://github.com/Blaizzy/mlx-vlm):**
  both MIT. fastink loads the model and runs prefill through mlx-vlm, and replaces parts of it with
  its own kernels.
- **Kryzern's Ember:** a CUDA engine. fastink's drafter follows how its DFlash2 drafter works.
- **FR-Spec:** the idea behind the frequency-ranked draft vocabulary.

fastink is not affiliated with Thinking Machines, Anthropic, Apple or LM Studio.

## License

MIT, see [LICENSE](LICENSE). The model weights have their own license (Apache-2.0).
