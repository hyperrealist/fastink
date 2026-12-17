# fastink on Inkling 2 Mini

This is fastink's first engine (December 2026, before v0.0.1): decode kernels, DFlash2 speculative decoding and a
prefix cache for [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini). Paths below are relative to this file;
commands run from the repository root. v0.0.1's Qwen4 engine is described in the [main README](../README.md).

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
  <source media="(prefers-color-scheme: dark)" srcset="charts/decode-dark.svg">
  <img alt="Bar chart of decode speed in Claude Code-like agent turns, median tokens per second: fastink 96.5, fastink without its drafter 67.2, mlx-vlm with the DSpark drafter 36.2, llama.cpp 22.9, mlx-vlm 22.3, llama.cpp with the DSpark drafter 16.4." src="charts/decode-light.svg">
</picture>

**Decode.** In Claude Code-like agent turns, fastink decodes 96.5 tok/s (median): 4.2× llama.cpp (22.9) and
2.7× mlx-vlm with the model's DSpark drafter (36.2; 22.3 without it). Without its own drafter fastink still
decodes 67.2 tok/s. mlx-vlm accepted 52% of DSpark's drafted tokens: 66–86% in 15 of its 18 replies, but
25–28% in two that decoded at 19–20 tok/s, below its slowest reply without the drafter (21.8). Those two hold
29% of its tokens and 42% of its decode time, so over all tokens it averaged 28.1 tok/s (34.1 without them;
fastink 93.0). In llama.cpp the same drafter made decoding slower (16.4 tok/s). The mlx-vlm + DSpark bar was
measured a day after the others, with the same versions; fastink and mlx-vlm without a drafter, re-run in that
session, came within 4% of their bars (100.0 and 22.5 tok/s). At temperature 1 each engine samples its own
replies, and the drafter changes mlx-vlm's (8 of the 18 differ in length with and without it), so the medians
compare different replies.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/prefill-dark.svg">
  <img alt="Line chart of prefill speed against prompt length, 1k to 200k tokens. fastink runs from 541 to 566 tokens per second up to 8k, 456 at 60k and 312 at 200k. llama.cpp runs from 202 to 155 up to 16k and swaps at 24k; with --cache-ram 0 it continues to 94 at 60k and 59 at 96k. mlx-vlm runs at about 300 up to 8k and runs out of GPU memory at 16k; with prefill step 512 it reaches 229 at 60k and runs out of memory at 96k." src="charts/prefill-light.svg">
</picture>

**Prefill and long context.** fastink prefills 561 tok/s at 8k and 456 tok/s at 60k. It keeps going without
swapping to 200k, the model's full context, at 312 tok/s. llama.cpp as shipped started swapping at 24k,
once its 8 GB prompt cache filled up (see below). With that cache off (`--cache-ram 0`, dashed) it reached
60k at 94 tok/s, and 96k at 59 tok/s with 1.1 GB of memory left: 27 minutes for one prompt, against 4 for
fastink. mlx-vlm ran out of GPU memory between 10k and 12k tokens with its defaults. With a smaller prefill
step (`--prefill-step-size 512`, dashed) it reached 60k at 229 tok/s, and ran out at 96k.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/session-dark.svg">
  <img alt="Line chart of the total time spent waiting for first tokens over a replayed agent session, against the context at each turn. fastink waits 87 seconds in total by 42k, 118 by 55k and 630 by 197k. llama.cpp with an 8-bit KV cache waits 379 seconds by 42k and 565 by 55k. mlx-vlm waits 77 seconds by 11k, then runs out of GPU memory; with its prefix cache and prefill step 512 it waits 137 seconds by 33k, then refuses the next turn." src="charts/session-light.svg">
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
  <source media="(prefers-color-scheme: dark)" srcset="charts/next-turn-dark.svg">
  <img alt="Line chart of seconds to first token for a follow-up turn, against conversation length. fastink takes 0.5 to 0.6 seconds up to 60k, 0.8 at 128k and 1.0 at 200k. llama.cpp takes 1.4 seconds at 4k, 1.7 at 16k, 2.1 at 32k and 3.0 at 60k. mlx-vlm takes 13.5 seconds at 4k; with its prefix cache 1.6 seconds at 4k, then runs out of memory at 16k." src="charts/next-turn-light.svg">
</picture>

**Next turn.** When a conversation continues, fastink starts answering in 0.5–0.6 s up to 60k and in 0.95 s
at 200k. llama.cpp takes 1.4 s at 4k and 3.0 s at 60k. mlx-vlm without its prefix cache re-reads the whole
conversation (13.5 s at 4k). With that cache it takes 1.6 s at 4k, but it ran out of memory at 16k.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/decode-context-dark.svg">
  <img alt="Scatter chart of decode speed for each reply against context length, log scale from 1k to 200k. fastink's dots sit between about 85 and 115 tokens per second up to 50k and fall to about 44 at 200k; without its drafter they fall from 72 to 50 at 60k. llama.cpp and mlx-vlm sit between 18 and 24 tokens per second up to 60k; llama.cpp falls to 13 at 96k." src="charts/decode-context-light.svg">
</picture>

**Decode at depth.** Every engine decodes more slowly as the context grows. At 60k fastink decodes 50 tok/s
without its drafter, against 19 tok/s for llama.cpp and 18 for mlx-vlm. At 96k, llama.cpp is down to
13 tok/s and fastink, with its drafter, decodes 54. fastink still decodes 44 tok/s at 200k.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/energy-dark.svg">
  <img alt="Bar chart of energy per decoded token in agent turns, median joules: fastink 0.37, fastink without its drafter 0.50, mlx-vlm with the DSpark drafter 0.83, mlx-vlm 1.01, llama.cpp 1.16, llama.cpp with the DSpark drafter 1.28." src="charts/energy-light.svg">
</picture>

**Energy.** fastink's CPU, GPU and DRAM draw more power while decoding (37 W, against 27 W for llama.cpp and
30–31 W for mlx-vlm with its drafter), but it finishes so much sooner that each token takes less energy. These
figures cover decoding only, not prefill. Over all tokens, that favours fastink against every engine here, because
its lead in prefill energy is smaller; by the median over replies it does not against mlx-vlm or llama.cpp with its
drafter. Counting each turn from request to last token ⁷, fastink used 43% of llama.cpp's CPU + GPU + DRAM energy
per token (median; 45% over all tokens) instead of 33%. Part of that gap is fastink's own shortfall: each of the 6 prompts was sent three times (seeds
1–3), and on the second and third sending llama.cpp served all but 4 tokens of the prompt from its cache in 10 of 12
turns (in the other 2, only the shared prefix), while fastink's prefix cache reused only the 604-token prefix all the
prompts share (592 of it on three of the six). We haven't found why. Had llama.cpp prefilled those turns as well (its
own seed-1 prefill energy put in for them), the median would have been 34% and all tokens 38% (our estimate:
llama.cpp's first request found nothing cached, so that one turn's prefill is scaled by 0.80, the share of it that
llama.cpp with its drafter still spent on the same prompt with the shared prefix cached). Measured on the first
sendings alone, where both engines reused only the shared prefix, fastink used 38% (median) and 47% (all tokens),
against 42% and 47% on the second and third; but on those 6 turns fastink wrote 1394 tokens and llama.cpp 2407, which
raises fastink's per-token share of prefill, so neither split settles how much the cache shortfall costs. Against mlx-vlm, run without its prefix cache (off by default), the whole turn gave 28–30%
(median) and 36–39% (all tokens; decode only 36–38%). Per turn instead of per token, on the same 18 turns, fastink
used 35% of llama.cpp's energy and 36–37% of mlx-vlm's in total, but that rests on how long the replies ran, which
differed: llama.cpp wrote 9138 tokens, fastink 6955, and fastink without its drafter 9980. Compared within a day, as
medians over replies: on Dec 5, fastink used 0.39 J per token against 1.18 J for llama.cpp and 1.04 J for mlx-vlm
(33% and 38% of theirs); on Dec 6, 0.39 J against 0.84 and 0.86 J for mlx-vlm with its drafter in two runs (45–46%).
Over all tokens, on these three counters, DSpark cost mlx-vlm 5–6% more energy: 1.08 and 1.09 J in two runs on
Dec 6, against 1.03 J in one run without it that day (fastink 0.39 J). On the whole machine (the SMC's system power counter, lag-free
estimate ⁷) that cost did not show: the two drafter runs used 1% and 4% less than the run without, about as much as they differ from
each other (3%). On a lag-free estimate from that counter, fastink uses a third or a little more of the energy per
decoded token of either engine (33–37%), compared within a day: on Dec 5, 0.72 J against 2.14 J for llama.cpp and 2.07 J
for mlx-vlm; on Dec 6, 0.69 J against 1.88 and 1.94 J for mlx-vlm with its drafter and 1.96 J without. Over whole turns,
from request to last token, it is 45% of llama.cpp's and 37–39% of mlx-vlm's (an estimate that takes the rest of the
machine to draw in prefill what it drew while decoding). That likely overstates fastink's share: in fastink's prefill
the rest of the machine drew 19–22 W, against 29–30 W in its decode (medians of 11–12 readings, prefills of 4 s or
more), and reading the counter directly over whole turns at each run's lag gives 43% of llama.cpp's and 35–37% of
mlx-vlm's. The whole
machine drew 67 W for fastink, 49 W for llama.cpp and 46 W for mlx-vlm on Dec 5, and 66 W for fastink and 53–55 W for
mlx-vlm with its drafter (44 W without) on Dec 6. That counter lags the others by 1–2 s, so these are lag-free
estimates over all tokens ⁷, and both engines read 3–6% lower on it on Dec 6 than on Dec 5 ⁶. Neither counter is power at the wall.

| | fastink | llama.cpp | mlx-vlm |
|---|---|---|---|
| Agent turns, decode tok/s (median) | 96.5 | 22.9 | 36.2 ⁶ (22.3 without) |
| Energy per decoded token, CPU + GPU + DRAM, median over replies, J ⁷ | 0.39 | 1.18 | 0.84, 0.86 ⁶ (1.04 without) |
| Energy per decoded token, whole machine (lag-free estimate), all tokens, Dec 5, J ⁷ | 0.72 | 2.14 | — (2.07 without) |
| Energy per decoded token, whole machine (lag-free estimate), all tokens, Dec 6, J ⁷ | 0.69 | — | 1.88, 1.94 ⁶ (1.96 without) |
| Prefill tok/s at 8k / 32k / 60k | 561 / 504 / 456 | 176 / 127 / 94 ¹ | 301 / 254 ² / 229 ² |
| Next turn at 32k, s | 0.55 | 2.1 ¹ | — ³ |
| Agent session, total wait to 55k, s | 118 | 565 ⁴ | — ⁵ |
| Longest prompt that ran | 200k | 16k; 96k ¹ | 8k; 60k ² |

¹ With `--cache-ram 0`; as shipped, llama.cpp swapped from 24k. ² With `--prefill-step-size 512`; as shipped,
mlx-vlm ran out of GPU memory by 12k. ³ Out of GPU memory before 32k (with its prefix cache: 1.6 s at 4k).
⁴ With an 8-bit KV cache and `--cache-ram 0`; with the default 16-bit cache it swapped at 44k. ⁵ Out of GPU
memory at 17k; with its prefix cache and prefill step 512, it refused the turn at 39k. ⁶ With the model's
DSpark drafter, measured a day later (Dec 6) with the same versions, in two runs (the charts show the first, 36.2 tok/s); in
brackets, without it (Dec 5, except the Dec 6 whole-machine row, from a run that day). The controls re-run on Dec 6
came within 5% of their Dec 5 speed and CPU + GPU + DRAM energy (medians; fastink 0.387 against 0.393 J). On the
whole machine (lag-free estimate) both read 3–6% lower on Dec 6 (mlx-vlm without the drafter 1.96 against 2.07 J,
fastink 0.69 against 0.72 J). For mlx-vlm, most of that is the rest of the machine (the counter minus CPU, GPU and
DRAM), which drew 2.2 W less. fastink's 3% can't be split that way: its rest of the machine drew 0.2–1.0 W less,
depending on the lag and which readings are used. Why the rest of the machine drew less, we don't know. Heat
may be part of it, but the measures disagree: in that mlx-vlm pair the Dec 6 run met more thermal pressure
(moderate or heavy in 83% of its decode samples, none on Dec 5) yet its die, GPU and CPU sensors read 2–5 °C lower;
of the two drafter runs of Dec 6 (one session, 3% apart on that counter), the second met more pressure (heavy in
half its decode samples; the first moderate in 28%, heavy in none) and read 0.5–1.5 °C higher. In both pairs the run with more thermal
pressure drew less in the rest of the machine (2.2 and 1.3 W), in the mlx-vlm pair with its fans 2000 rpm faster.
That pair can't separate the day from the heat; the drafter pair, one session on one day, shows the rest of the
machine moving by 1.3 W within a day. Each arm's agent turns ran once a day (mlx-vlm with its drafter
twice), heat and time of day were not controlled within a day, and the arms were not repeated in reversed order: fastink's runs in the table met nominal thermal pressure throughout their decode
windows, llama.cpp's (in the evening) moderate pressure in 61% of its decode samples, and mlx-vlm's without the
drafter on Dec 6 moderate or heavy pressure in 83% (heavy in 33%); that run came within 1% of the Dec 5 one
(nominal pressure throughout) in median speed and within 2% in CPU + GPU + DRAM energy (1.02 against 1.04 J). llama.cpp's column is
without the drafter, which made it slower (16.4 tok/s, 1.29 J; 2.44 J for the whole machine, Dec 5). ⁷ The SMC's
counter is one reading a second, and it changes 1–2 s after the CPU, GPU and DRAM counters: the lag at which
their second-to-second changes correlate best is 2 s in all four of fastink's runs, and 1 s or 2 s in llama.cpp's
and mlx-vlm's, depending on the run. Read without the lag, energy moves across each decode window's edges, and
which way depends on whether the engine's CPU, GPU and DRAM draw more inside the window or in the 3 s before it.
fastink's draw more inside (35–36 W against 22 W, medians over replies of each window's mean), so without the lag it read low: 12%
under the lag-free estimate over all tokens on Dec 5 and 10.5% on Dec 6, both counted pro rata at the window edges
(14.5% and 13.4% under the row's figures, which also fix the edges; see below), and on each day 6 of its 18 replies (median window
2.2 s) came out with less whole-machine than CPU + GPU + DRAM energy, which cannot be. mlx-vlm's draw more before
(31–35 W against 22–30 W), so it read 2–5% high; llama.cpp read 3% low (0.5% high with its drafter). Against
mlx-vlm, both errors favoured fastink. So the row sums all decode windows and uses an
estimate that hardly depends on the lag: CPU + GPU + DRAM energy plus the rest of the machine's power, taken as
constant at its median well inside decode windows of at least 8 s (a second more or less of lag moves that median
by up to 1 W). fastink's replies are short, so in the row's runs its median rests on 18 and 20 readings in 4 of its 18
windows (the others' on 165–568); taking every reading inside its windows instead raises its figure by 0.1% and
1.1%. Reading the counter itself at 1 s or at 2 s gives between 7.1% less and 1.3% more than the row,
in every run, and at 1.5 s between 3.2% and 0.1% less (against the pro rata estimate that `summary.json` uses, 5% less
to 2% more, and 1.4% less to 2.0% more); at each run's own lag it reads fastink 4% and 7% under the row and the
others 1.6% under to 0.1% over, so the row's reading is, if anything, against fastink. This way of reading the counter was chosen after seeing the data:
earlier drafts, not published, read it per reply, at 0 s, at fixed shifts and at each run's lag, and most of those
read fastink lower. The rest of the machine drew 29–31 W in fastink's runs and 21–24 W in the others' (16 W for
llama.cpp with its drafter), and we don't know why. The speeds are in
`../bench/2026-12-05-engines/summary.json` (Dec 5, from `../tools/engine_charts.py`) and computed by `summary.py` in
`../bench/2026-12-06-mlxvlm-dspark/` (Dec 6). Every energy and watt figure in this section and the table comes from
`lag.py` there, which also prints the pro rata values that `summary.json` and the charts use. The CPU, GPU and DRAM counters each give the mean over the second before the reading, so the second in which a
reply ends is partly reply and partly the harness's 2 s pause before the next request, when they drew 0.5–0.6 W for
fastink (1.5 W without its drafter) and 0.2–0.7 W for the others. Counted pro rata, the reply's part of that second gets the second's mean and
the rest falls outside the reply; the figures here take the pause's part at the level of the next second, which lies
wholly in the pause (and the same for the second in which a request arrives, in the whole-turn figures; each run's first request
came straight after an unrecorded warm-up request, with no pause, and leaving that edge out moves the whole-turn
ratios by 0.11 point or less over all tokens and the medians not at all). That is an
estimate: if the draw tails off after the last token, it gives the reply slightly too much. It adds 5–9% to
fastink's medians over replies (3% on the whole machine) and 1–4% to the others' (under 1%), because fastink's
replies are short. Against a draw that drops at once at the last token, it gives 0.1–0.3% more to fastink's decode
energy and 0.1–0.7% more to the others' (summed over the turns checked), which favours fastink by 0.2–0.6% against
llama.cpp and mlx-vlm without drafters and moves it by 0.2% or less either way against those with them. That check
needs two readings inside decode before the last token, so it covers every turn of the others but only 10 and 12 of
fastink's 18: on its 8 and 6 shortest replies (under 2 s of decode) the second holding the last token adds 19% and 51%
to their decode energy, 46% of what this edge adds in fastink's runs, and how the draw ends there is not known. The charts and `summary.json` still count that second pro rata, so they show every engine lower and
fastink most (0.37 J against 0.39 J): in them fastink's share of llama.cpp's and mlx-vlm's energy (medians) is 1.5–3.8% smaller than
in the text, and of mlx-vlm with DSpark 0.6% larger, because the charts set Dec 5's fastink against that Dec 6 run
(within a day, pro rata makes the shares 1.5–5.8% smaller). Where prefill ends and decoding starts inside a turn can't be placed to better than a second either: estimated
from the neighbouring seconds, it moves the decode-only figures by −1.5% to +0.9%, and the whole-turn figures not at
all. Both estimates raise fastink's decode-only share of every other engine's energy in medians over replies (by
0.4–3.7%), and over all tokens in 11 of 12 cases (−0.2% to +1.3%). They can be made only on turns with a whole
reading on that side of the boundary (fastink 9–12 of 18, llama.cpp 3–18, mlx-vlm all 18), so the decode-only ratios
given likely lean fastink's way, by about that much where it can be checked and by an unknown amount elsewhere; the
whole-turn ratios don't have this boundary. `lag.py` prints each figure both ways.

### Speculative decoding

Decode tok/s by conversation, from the agent turns above. Each cell is the mean over 3 seeds at temperature
1 (the server default), with thinking effort medium and replies up to 1024 tokens. The prompts are Claude
Code-like conversations of 0.6–3.2k tokens (`../tools/cc_prompts.py`).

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
numbers come from one machine. [fastink/HARDWARE.md](../fastink/HARDWARE.md) lists what was tuned to it, and how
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
  - Drafters: fastink's DFlash2, and the DSpark drafter released with the model, in llama.cpp
    (`--spec-type draft-dspark`) and in mlx-vlm (`--draft-model <dir> --draft-kind dflash
    --draft-block-size 4`), each as a separate bar. For mlx-vlm the release's `mtp.safetensors` was
    converted with mlx-vlm 0.8.3's `python -m mlx_vlm.split_mtp` and kept in bf16. Block 4 was the faster of
    the 2 block sizes tried, one run each, on other prompts (3 long prompts at temperature 0) with mlx-vlm
    0.8.3: 30.2 tok/s, against 23.1 for block 8, the drafter's configured size.
- **Timing:** on the client, from the streamed reply. Time to first token is the wait. Decode tok/s runs
  from the first streamed token to the last.
- **Agent turns:** the 6 Claude Code-like conversations in `../tools/cc_prompts.py` (system prompt and 4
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
- **Energy:** CPU + GPU + DRAM power from macOS's IOReport energy counters, and whole-machine power from the
  SMC's `PSTR` counter, both sampled once a second by `python -m fastink.telemetry` (no sudo). CPU + GPU +
  DRAM is integrated over each reply's decode time and divided by the reply's tokens; the charts and the
  medians use it, and it leaves out the rest of the machine. The second in which a reply ends is part reply, part
  pause: the text and table take the pause's part at the pause's level, the charts and `summary.json` pro rata;
  the first adds 3–9% to fastink's figures and 0.3–4% to the others' (footnote 7), so in the charts fastink's share
  of llama.cpp's and mlx-vlm's energy is 1.5–3.8% smaller than in the text and of mlx-vlm with DSpark 0.6% larger. The whole-machine counter is one reading a
  second and lags the others by 1 or 2 s, depending on the run, so it is given over all decode windows
  together, as CPU + GPU + DRAM energy plus the rest of the machine's power measured well inside long decode
  windows (`rest_of_machine` in `../tools/engine_charts.py`). Reading the counter at each run's measured lag
  (`sys_lag`) instead gives within 1% of that for llama.cpp and mlx-vlm and 1.5–3.8% less for fastink, counted pro
  rata as `summary.json` does; against the text's figures, which fix the edges, 1.6% less to 0.1% more for llama.cpp
  and mlx-vlm and 4–7% less for fastink. `summary.json` has both. Over all tokens the whole machine was 1.7–2.0× CPU + GPU + DRAM. The same engine
  read 3–6% apart on two days, so whole-machine figures are compared within a day. Neither is power at the
  wall.
- **Thinking:** the long-prompt and session requests send `reasoning_effort: "none"`. fastink then answers
  without thinking. llama.cpp and mlx-vlm think anyway, so their 256 tokens are all reasoning. This changes
  what the replies say, not how fast tokens come, and every engine decodes the same number of tokens.
- **Output check:** at temperature 0 (follow-up, session and short prompts), fastink with and without its
  drafter gave identical replies to 25 of 33 prompts. The other 8 split after 4 to 156 tokens. The
  drafter's tokens are checked by a verify pass that sums in a different order from a single decode step,
  so a near-tie can go the other way ([fastink/HARDWARE.md](../fastink/HARDWARE.md)). llama.cpp with and
  without DSpark gave identical replies to all 3 prompts compared.

Raw results, the summary and the scripts: `../bench/2026-12-05-engines/`, `../bench/2026-12-06-mlxvlm-dspark/`
(mlx-vlm with DSpark: `summary.py` computes the Dec 6 numbers and acceptance counts, `lag.py` the
energy and watt figures in the Speed section and table and the checks in footnotes 6 and 7; the block-size runs are in `tune/`), `../tools/engine_compare.py`,
`../tools/engine_charts.py`.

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

- **[fastink/README.md](../fastink/README.md):** server options, endpoints, design, and the test
  scripts.
- **[fastink/CLAUDE_CODE.md](../fastink/CLAUDE_CODE.md):** using fastink with Claude Code.
- **[fastink/HARDWARE.md](../fastink/HARDWARE.md):** every hardware-specific choice, the measurements
  behind it, and what was tried and rejected.
- **[fastink/MODEL.md](../fastink/MODEL.md):** what the kernels assume about the checkpoint.
- **[SECURITY.md](../SECURITY.md):** nothing is authenticated. The server listens on 127.0.0.1 by
  default.
- **`../tools/`:** the tests, plus the benchmarks behind HARDWARE.md. Run them from the repo root with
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

MIT, see [LICENSE](../LICENSE). The model weights have their own license (Apache-2.0).
