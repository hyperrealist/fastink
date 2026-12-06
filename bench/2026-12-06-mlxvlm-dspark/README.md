# mlx-vlm with its own drafter, for the README's decode claim (2026-12-06)

## Why

The public README says fastink decodes agent turns at 96.5 tok/s, "4.3× mlx-vlm (22.3)". That mlx-vlm number is
without a drafter. mlx-vlm can load Inkling 2's own DSpark drafter (`--draft-model`, `--draft-kind dflash`), and
in `bench/2026-12-06-qwen4-inkling` (a2a) it made mlx-vlm 1.38× faster in aggregate and 1.57× in medians
(35.1 against 22.3 tok/s, on mlx-vlm 0.8.3, agent:2 at effort high). So the README compared fastink with its
drafter against mlx-vlm without its own, which is not mlx-vlm at its best (METHOD.md: strongest fair baseline).
llama.cpp's DSpark arm was run and shown; mlx-vlm's was not. This run measures it under the README's own
conditions so the README can be corrected.

## Question and predictions (written 13:46, before the run)

Question: on the README's agent workload, with the README's mlx-vlm version, how fast is mlx-vlm with its
DSpark drafter, and what is fastink's ratio against it?

| Quantity (median decode tok/s over the 18 agent replies, as the README) | Prediction | Range |
|---|---|---|
| mlx-vlm + DSpark (`vlm_ds`) | 35 | 30–40 |
| mlx-vlm plain (`vlm`), the README's 22.3 again | 22.3 | 21–24 |
| fastink (`fink`), the README's 96.5 again | 95 | 88–102 |
| fastink / mlx-vlm + DSpark | 2.7× | 2.3–3.2× |

Refutation: if `vlm_ds` is at or below `vlm`, DSpark doesn't help mlx-vlm on this workload and the README's
comparison stands as it is (with a sentence that mlx-vlm's drafter was tried, like llama.cpp's). If the ratio is
outside 2.3–3.2×, the a2a result doesn't carry over to this workload; the README uses this run's number either
way.

## Plan

- **Arms** (`run.sh`, copied from `bench/2026-12-06-qwen4-inkling/run_ink.sh` with the same checks and
  watchdogs; the diff is only arm names, the Python env, the block size and fastink's flags):
  - `vlm`: mlx-vlm 0.8.1 on MLX 0.32.5 (`.venv`, the README's versions),
    `python -m mlx_vlm.server --model models/mlx4`, as the README.
  - `vlm_ds`: the same plus `--draft-model models/dspark-vlm --draft-kind dflash --draft-block-size 4`.
    The drafter is the model release's `mtp.safetensors`, split with mlx-vlm 0.8.3's `split_mtp` (a2a). A smoke
    start at 13:44 (`bench/tmp/mlxds_smoke`, not a measurement) shows 0.8.1 loads it ("Drafter ready;
    speculative decoding enabled").
  - `fink`: fastink from the perf worktree (its `fastink/` is identical to the README's 4bbd0f5, checked file by
    file), `--disk-cache-gb 1`, otherwise `./serve.sh` defaults, as the README.
- **Block size:** 4, chosen in a2a from 2 settings tried (block 8, the drafter's configured value: 23.1 tok/s;
  block 4: 30.2) on other prompts (long:1024) at mlx-vlm 0.8.3. Not re-tuned here; the README says 2 were tried.
- **Workload:** `tools/engine_compare.py ... warm agent:3`, the README's agent turns: 6 conversations from
  `tools/cc_prompts.py`, 3 seeds, temperature 1, effort medium, up to 1024 tokens. The tool's request path is
  unchanged since the README run (the only change, `--effort-map`, is not used).
- **Order:** `vlm_ds_1`, `fink_1`, `vlm_1`, `vlm_ds_2`, 60 s pause between runs. `vlm_ds` runs first and last,
  so its two runs are an A/A check that also spans the session's order and heat. One pass of `fink` and `vlm`
  only: they are controls against the README's Dec 5 numbers, and the README's time budget is ~25 min. Seeded
  sampling replays the same replies run to run, so a repeat's spread is timing alone (a2a: 0.1–1.1%).
- **Metric:** median decode tok/s over the 18 agent replies, from the client (`tools/engine_charts.py`'s
  definition, which made the README numbers), plus the aggregate (tokens / decode seconds). Energy: SoC J/token
  (`gpu_w + cpu_w + dram_w`, the README's counter) and whole-machine `sys_w` J/token, both integrated over decode
  windows; neither is wall power. Acceptance from the mlx-vlm server log if it reports it.
- **Analysis:** `tools/engine_charts.py` with two new configurations (`mlxvlm_dspark` = `vlm_ds_1`; the
  controls are compared by hand), and `bench/2026-12-06-qwen4-inkling/a2a_summary.py` for aggregate tok/s and
  both energy counters per run.
- **Drop rules:** a run is dropped and re-run once if the memory watchdog stops it, it swaps over 1 GB, a request
  errors, or the server crashes. Every dropped run is listed below.

## What goes into the README (decided before the run)

- The decode chart, the Decode paragraph and the table gain mlx-vlm + DSpark as its own bar and number, as
  llama.cpp's DSpark already is. The headline compares fastink with each engine at its best: llama.cpp plain
  (DSpark made it slower), and mlx-vlm with DSpark if `vlm_ds` > `vlm`.
- The mlx-vlm + DSpark bar uses `vlm_ds_1`. If `vlm_ds_1` and `vlm_ds_2` medians differ by more than 3%, the
  README gives both.
- If the controls (`fink_1`, `vlm_1`) are within 5% of the README's 96.5 and 22.3, the README keeps its Dec 5
  numbers and adds `vlm_ds_1`, with a note that it was measured a day later with the same versions. If either
  control is off by more than 5%, the ratio uses this run's same-session numbers and the README says why.
- The energy chart and table gain mlx-vlm + DSpark's SoC J/token. The whole-machine figure goes in this file.
- How this was measured: the Drafters bullet names mlx-vlm's DSpark, the block size and that 2 were tried.

## Results

Ran 13:46:41–14:14:58 (`data/chain.txt`), M1 Max 32 GB, macOS 26.7.3, on AC power. All 4 runs finished with
18 of 18 replies, no request errors, no swap growth (0.37–0.38 GB throughout) and no watchdog stop
(`data/run.txt`). Computed by `summary.py` (written during `vlm_ds_1`, before any run finished; the plan named
`a2a_summary.py`, which gives the same aggregates and energy to the third decimal) and by
`tools/engine_charts.py` (config `mlxvlm_dspark`). After the review below, `summary.py` uses the chart tool's
quantiles for the middle half (it had used `statistics.quantiles`, which gave 34.7–38.4 for `vlm_ds_1`) and
also prints acceptance and thermal pressure.

`prereg.sha256` (13:46:37) hashes `run.sh`, `chain.sh` and this file as it was then, with "(after the run)" under
Results and Runs not used. To check that nothing above `## Results` changed:
`python3 -c "import hashlib; s=open('README.md').read().split('## Results')[0]; print(hashlib.sha256((s+'## Results\n\n(after the run)\n\n## Runs not used\n\n(after the run)\n').encode()).hexdigest())"`
gives `e02db291…`, the hash in `prereg.sha256`.

| Run | Median tok/s | Middle half | Aggregate tok/s | SoC J/tok, median / all | sys lag | sys J/tok, all, at lag / lag-free | SoC W | rest W | sys W, at lag / lag-free | Peak wired |
|---|---|---|---|---|---|---|---|---|---|---|
| vlm_ds_1 | 36.2 | 34.9–38.4 | 28.1 | 0.83 / 1.08 | 1 s | 1.95 / 1.93 | 30.4 | 23.9 | 54.7 / 54.3 | 24.4 GB |
| fink_1 | 100.0 | 91.1–130.6 | 95.7 | 0.36 / 0.37 | 2 s | 0.64 / 0.67 | 35.3 | 28.8 | 61.7 / 64.1 | 22.5 GB |
| vlm_1 | 22.5 | 22.1–23.5 | 22.3 | 1.00 / 1.02 | 1 s | 1.94 / 1.94 | 22.6 | 20.6 | 43.3 / 43.3 | 24.9 GB |
| vlm_ds_2 | 36.4 | 34.6–38.5 | 28.1 | 0.80 / 1.06 | 1 s | 1.87 / 1.87 | 29.9 | 22.5 | 52.6 / 52.5 | 24.2 GB |
| README fastink (Dec 5) | 96.5 | 90.1–124.0 | 93.0 | 0.37 / 0.38 | 2 s | 0.69 / 0.70 | 35.0 | 29.8 | 63.9 / 64.9 | 25.2 GB |
| README mlx-vlm (Dec 5) | 22.3 | 22.0–23.3 | 22.1 | 1.01 / 1.03 | 2 s | 2.04 / 2.06 | 22.9 | 22.8 | 45.2 / 45.7 | 26.2 GB |

SoC = `gpu_w + cpu_w + dram_w` (the README's counter); sys = SMC `PSTR` (whole machine), one reading per 1 Hz
sample; neither is wall power. "all" = energy over all decode windows / all decoded tokens. sys is given over all
tokens only, because it lags the SoC counters by 1–2 s (`lag.py`), as two estimates (third review below): read at
the run's lag (where its 1 s changes correlate best with the SoC's), and lag-free = SoC energy + "rest" × decode
time, where rest is the median of sys (at that lag) minus SoC over samples at least 3 s inside decode windows of
at least 8 s (our estimate; fastink's rest comes from 18–20 samples, the others' from 165–228). Until the third
review this table gave sys read 0, 1 and 2 s earlier; `lag.py` still prints those.

- **Acceptance** (mlx-vlm's own counts, `server_timings.draft_n_accepted` / `draft_n` in each reply of the `cmp_`
  files): 4286 of 8261 drafted tokens (52%) in both `vlm_ds` runs; per reply 66–86% in 15 of 18, 50% in
  `code_write` seed 3, 28% and 25% in `prose` seeds 1 and 3.
- **Thermal pressure** (macOS's level in the 1 Hz telemetry, samples inside decode windows, nominal / moderate /
  heavy): `vlm_ds_1` 179/70/0, `fink_1` 76/0/0, `vlm_1` 57/165/108, `vlm_ds_2` 102/21/127; the README's Dec 5
  fastink and mlx-vlm runs were nominal throughout (73/0/0, 330/0/0). The median GPU clock in decode windows was
  1293–1296 MHz in all four mlx-vlm runs, on both days. `vlm_ds_2` (heavy in half its samples) is 0.5% from
  `vlm_ds_1` (no heavy samples), and `vlm_1` is 0.9% from Dec 5's nominal run, so no effect on speed shows. The
  plan's drop rules don't cover heat; no run was dropped for it. The README's bar uses `vlm_ds_1`. Energy is a
  different matter: `vlm_1`'s SoC J/token is within 2% of Dec 5's, but its whole-machine J/token is 5–6%
  lower (1.94 against 2.04–2.06), and `fink_1`'s 4–6% (0.64–0.67 against 0.69–0.70), with the fans faster
  (median 8740 rpm in `vlm_1`'s decode windows against 6723; `lag.py`), which would raise the reading, not
  lower it. Why is not known, so the README compares whole-machine energy only within a day.

Against the predictions (all measured here):

| Quantity | Prediction (range) | Result | |
|---|---|---|---|
| mlx-vlm + DSpark median | 35 (30–40) | 36.2 | inside |
| mlx-vlm plain median | 22.3 (21–24) | 22.5 | inside |
| fastink median | 95 (88–102) | 100.0 | inside |
| fastink / mlx-vlm + DSpark, same session | 2.7× (2.3–3.2×) | 2.76× | inside |

- **Refutation test:** not refuted. DSpark makes mlx-vlm faster on this workload: 1.61× plain in medians, 1.26×
  in aggregate, same session.
- **A/A:** `vlm_ds_1` and `vlm_ds_2` medians are 0.5% apart (aggregates 0.0%), under the 3% rule, so the README
  gives one number (`vlm_ds_1`). All 18 replies have the same length in both runs (seeded sampling).
- **Controls:** `fink_1` is +3.6% and `vlm_1` +0.9% against the README's 96.5 and 22.3, within 5%, so the README
  keeps its Dec 5 numbers and adds `vlm_ds_1`. Each control replayed all 18 replies at the README run's lengths.
- **The README's ratio:** 96.5 / 36.2 = 2.7× (it said 4.3× against plain mlx-vlm). In aggregate tok/s the same
  comparison is 3.3× (93.0 / 28.1); same session 3.40×. The README keeps medians, its metric throughout.

### Found by looking at the data (a hypothesis, not a result)

The drafter changes what is sampled: at temperature 1, 8 of the 18 replies differ in length between `vlm_ds_1`
and `vlm_1` (seeded sampling replays replies within an arm, not across arms), so per-reply ratios compare the same
prompt and seed, not the same text. Of the 10 replies with the same length, 8 run 1.52–1.76× faster with DSpark,
`code_write` seed 3 1.24× and `prose` seed 1 0.90×.

Speed follows acceptance. The two replies where DSpark accepted 25–28% (`prose` seed 1, 1022 tokens of thinking;
`prose` seed 3, 402 of thinking and 617 of text; both at the 1024 cap) decoded at 20.0 and 19.4 tok/s, below every
plain mlx-vlm reply in either session (21.8–23.8). `edit_tool` seed 2 also hit the cap with DSpark, at 78%
acceptance, and ran 36.2 tok/s, so length alone doesn't explain it. Plain mlx-vlm's replies at the cap ran
21.8–22.2 tok/s in the two sessions, close to its median. The two low-acceptance replies hold 29% of DSpark's
tokens and 42% of its decode time (`summary.py`). Without them its aggregate is 34.1, and without `code_write`
seed 3 (50% acceptance) as well, 36.4, against its median of 36.2: those three replies are why the aggregate
(28.1) sits below the median. Over all tokens DSpark's SoC J/token (1.08) is above plain mlx-vlm's (1.02) while
the median (0.83) is below; on the whole machine, over all tokens, they tie (1.87–1.95 J with DSpark in the two
runs, 1.94 J without).

The mechanism, computed from mlx-vlm's `server_timings` (`lag.py`): a DSpark round (decode seconds / `draft_rounds`)
took 81–93 ms in every reply, whatever the acceptance (91 ms at both 25% and 86%), about two plain steps (45 ms at
22.3 tok/s). Low acceptance cuts the tokens per round (1.76 at 25%, 3.57 at 86%), and under about two tokens per
round is slower than plain decoding. A round is not slower when acceptance is low; it yields fewer tokens. Found
here and not tested on other prompts.

fastink's two replies at the cap (`rewrite_file` seed 3, `code_write` seed 3) ran 84.7 and 89.3 tok/s, 0.85–0.89×
its median; its three `prose` replies were 304, 174 and 237 tokens.

### Changes to the public README beyond the decisions above

- The Energy paragraph said "Faster decode at similar power". fastink draws 35 W SoC while decoding, against
  27 W (llama.cpp) and 30 W (mlx-vlm + DSpark), so that sentence now says its CPU, GPU and DRAM draw more power
  and it finishes sooner.
- The Decode paragraph gives mlx-vlm + DSpark's acceptance and aggregate (28.1, fastink 93.0) next to its
  median, since the median hides the two slow low-acceptance replies, and says each engine samples its own
  replies.
- After the first review: the Energy paragraph and the table also give whole-machine (SMC `PSTR`) watts and
  J/token for every engine (METHOD.md: both counters, side by side; the plan had put them only in this file),
  DSpark's energy over all tokens, and footnote 6 gives how far the re-run controls' energy moved from Dec 5.
- After the second review: the whole-machine figures are over all tokens only, as a range over reading the
  counter 0, 1 and 2 s earlier (footnote 7), and DSpark's energy is compared with the same day's plain run.
  `tools/engine_charts.py` computes them into `summary.json` (`decode_j_per_token_sys_overall_shift{0,1,2}s`,
  `decode_watts_sys_shift{0,1,2}s`; the per-reply `decode_j_per_token_sys` medians are gone). Every other value
  in `summary.json` is unchanged, and the 12 charts the tool draws are byte-identical to `docs/charts/` (the
  other charts there come from other tools and were not touched).
- After the third review: the whole-machine figures are the range of two estimates (at each run's lag, and
  lag-free), the cross-day comparisons are labelled by day, and DSpark's SoC cost is stated (5–6%). See below.

## Runs not used

None. Every planned run ran once and was used; no retry was needed.

- The 13:44 smoke start only checked that mlx-vlm 0.8.1 loads the drafter (`data/smoke_server.txt`: "Drafter
  ready; speculative decoding enabled"); it decoded nothing measured.
- `vlm_ds_2`'s stop check logged "STILL RUNNING" at 14:13:46. The process it saw was a `pgrep` started by the
  memory watchdog, which searches for the same pattern (`data/chain_out.txt`: `44431 pgrep -f
  mlx_vlm.server --model models/mlx4`); the server log shows it had shut down at 14:13:46 ("Finished server
  process"), and nothing was left running after the chain. Not a drop condition.
- `data/run.txt`, `data/chain_out.txt` and `data/smoke_server.txt` are the runner's log, the chain's console
  output and the smoke start's server log, with this machine's paths replaced by `<repo>` and `<worktree>`.
  `run.txt` and `chain.txt` were `run.log` and `chain.log` (renamed so that the repo's `*.log` ignore rule
  doesn't drop them).

## Block-size runs (`tune/`)

`tune/cmp_tune_b8.jsonl` and `tune/cmp_tune_b4.jsonl` are the two runs that chose block 4 (Dec 6, 11:00–11:04,
before this run): Inkling 2 on mlx-vlm 0.8.3 with the same drafter, prompts `long:1000:91 long:1000:92
long:4000:93`, temperature 0, 256 tokens, one run per setting, block 8 first. `python3 -I tune/pick_block.py
tune/cmp_tune_b8.jsonl tune/cmp_tune_b4.jsonl` gives 23.1 and 30.2 tok/s (aggregate) and picks 4 (its rule: block
4 only if over 5% faster). Accepted: 503 of 1824 drafted tokens at block 8 (28%), 486 of 836 at block 4 (58%).
Block 8 ran first, so its first prompt may have paid a warm-up; without the first prompt block 4 is still faster
(29.2 against 26.8). The runs were made in an engine comparison for another model, whose other files aren't here.

## Fault-finding review (2026-12-06, after the results above were first written)

A fresh session, told only to find faults, recomputed every number from `data/` and checked the pre-registration
hashes, the README edits and the chart tool. It found the pre-registered sections intact, every table value and
ratio reproduced, and the controls and A/A as stated. Its findings and what changed:

1. "mlx-vlm 0.8.1 doesn't log acceptance" was wrong: each reply's `server_timings` has `draft_n_accepted` and
   `draft_n`. Acceptance is now reported above and in the README, and the slowdown analysis uses it.
2. "`vlm_ds_1` / `vlm_1`, same text" was wrong: the drafter changes the sampled replies (8 of 18 differ in
   length). The per-reply section now says so and compares only same-length replies.
3. The public README stated the two slow replies as "slower than without it", but `prose` seed 3 was a
   different, 204-token reply without the drafter, and `prose` seed 1 is thinking, not prose. The README now
   states the measured facts (acceptance, speed, share of tokens) without the per-reply comparison.
4. "fastink's prose replies … at 1024 tokens" was wrong: they were 304, 174 and 237 tokens. Fixed above.
5. The README's 0.83 J against "1.01 J without" read as DSpark saving energy; over all tokens it costs more. Added.
6. The README gave only SoC watts, against METHOD.md's rule to give the whole-machine counter beside them. Added.
7. Heavy thermal pressure in `vlm_1` and `vlm_ds_2` wasn't mentioned. Added above, with the clock and A/A check.
8. `run.log` and `chain.log` were ignored by git, and the README cited `bench/tmp/` files that are never
   committed. Renamed and copied into `data/`. `run.sh` still names the local worktree path (`WT=`); it is
   covered by `prereg.sha256` and is left as run.
9. The block-size numbers had no data pointer and no version. Copied into `tune/` with the version.
10. Small: the plan says "two new configurations" but names one (`mlxvlm_dspark`; the controls were compared by
    hand, as the same sentence says); the middle-half definitions differed (fixed); the chart has no note that one
    bar is from Dec 6 (the README says so next to the chart; the chart is unchanged).
11. Scope: the engines sample different replies at temperature 1, so the medians compare different reply sets.
    The README now says so. It doesn't favour fastink: over all tokens the ratio is 3.3×, against 2.7× in medians.

## Second fault-finding review (2026-12-06, after the first review's fixes)

A new session, told only to find faults, checked the fixes against `data/`. It confirmed the hashes, the
regenerated `summary.json` and charts, the table values, the acceptance counts (4286 of 8261), `tune/`, and that
no local paths remain in `data/` or `tune/`. Each finding was checked here against the raw data before anything
changed:

1. **Whole-machine energy per reply was wrong, in fastink's favour.** `sys_w` lags the SoC counters by 1–2
   samples (`lag.py`: the correlation of their second-to-second changes peaks at +2 s for Dec 5's fastink and
   mlx-vlm runs, 0.98 and 0.96, and at +1 or +2 s on Dec 6). fastink's decode windows are short (median 2.2 s,
   shortest 0.6 s), so 6 of its 18 replies came out with less whole-machine than SoC energy, which can't be. The
   README's 0.52 J (a median over replies) is now 0.61–0.69 J over all tokens, and every engine's whole-machine
   figure is over all tokens, as a range over reading the counter 0, 1 and 2 s earlier. Over all tokens the
   whole machine is 1.63–2.10× the SoC across engines and shifts, so the methods bullet's 1.6–2.1× stands, now
   with that scope. (Superseded: the 0 s end is wrong; third review, item 1.)
2. **"(2.19 J without)" compared two days.** On the whole machine `vlm_1` is 8% below Dec 5's plain run while
   its SoC figure is within 2%. The README now compares DSpark with `vlm_1` on that counter and says why.
3. **"DSpark costs mlx-vlm energy" was SoC only and across days.** Same day, over all tokens: SoC 1.08 against
   1.02 J (+6%); whole machine a tie (1.87–1.98 J each). The README now says DSpark saved no energy.
4. **The aggregate's cause was incomplete.** The two low-acceptance replies hold 29% of the tokens but 42% of
   the decode time; without them the aggregate is 34.1, and without `code_write` seed 3 as well, 36.4. Added
   here and (the time share and 34.1) to the README; `summary.py` now prints these.
5. **Scope.** Besides the engines sampling different replies, the drafter changes mlx-vlm's own (8 of 18
   lengths differ). Added to the README.
6. **Mechanism.** "Low acceptance makes a DSpark round slower" was wrong: rounds take 81–93 ms at any
   acceptance, and low acceptance yields fewer tokens per round. Rewritten above.
7. Small: plain mlx-vlm at the cap was 21.8–22.2 tok/s over both sessions (it said 21.9–22.2, `vlm_1` only);
   block 4 without the first prompt is 29.2 (it said 29.3); `summary.py` called its quantile "nearest rank"
   (it takes the value at index round(p (n − 1))); the thermal note covered speed only (energy added); "every
   chart is unchanged" holds for the 12 charts the tool draws, not the others in `docs/charts/`. Fixed.
8. Two errors in the hash-covered plan, left as written: the smoke start's log is `data/smoke_server.txt`, not
   `bench/tmp/mlxds_smoke`, and the block-size prompts were `long:1000:91`, `long:1000:92` and `long:4000:93`
   (about 1k to 4k tokens), not "long:1024". `run.sh` names the local worktree path (first review, item 8).

## Third fault-finding review (2026-12-06, after the second review's fixes)

A new session, told only to find faults, checked the second review's fixes against `data/` and the Dec 5 files. It
confirmed the hashes, the decode figures and ratios (96.5, 22.9, 36.2, 22.3, 67.2, 16.4; 4.2× and 2.7×), the
acceptance counts, the share of tokens and time in the low-acceptance replies, the controls, the round mechanism,
the watt ranges and every cell of the table above as it then stood, and that the chart tool's change only added
fields and left the 12 charts byte-identical. Each finding was recomputed here from the raw files
(`lag.py`, `summary.py`; a separate standard-library script, not kept, gave the same values) before anything
changed:

1. **The 0 s end of every whole-machine range was known to be wrong, and favoured fastink.** `sys_w` is one PSTR
   reading per sample (`fastink/telemetry.py`), not a mean over the second. Read without its lag, fastink's short
   windows lose energy: on Dec 5, 6 of its 18 replies came out below their own SoC energy at 0 s, 3 at 1 s and 0
   at 2 s, its lag, and over all tokens 0 s gave 0.612 J/tok against 0.687 at 2 s (11% low). The range is now over
   two estimates: sys read at each run's lag (2 s for fastink's runs, 1 s for llama.cpp's, 2 s for Dec 5's
   mlx-vlm and 1 s for Dec 6's; `sys_lag()` in `tools/engine_charts.py`), and lag-free, SoC energy plus the rest
   of the machine's power measured inside long windows (`rest_of_machine()`). The two agree within 4% (fastink Dec
   5 0.69 / 0.70, llama.cpp 2.12 / 2.13, mlx-vlm + DSpark 1.95 / 1.93, plain 2.04 / 2.06 on Dec 5 and 1.94 / 1.94
   on Dec 6). fastink's whole-machine figure rose from 0.61–0.69 to 0.69–0.70 J/tok, and its watts from 57–64 to
   62–65 W (both days).
2. **"1.6–2.1×"** for the whole machine against SoC came from the same shifts. Over every configuration and both
   estimates it is 1.73–2.00× (README methods: 1.7–2.0×).
3. **"Measured the same day" labelled cross-day comparisons**: the README set fastink's Dec 5 figure beside
   mlx-vlm's Dec 6 ones, and its watt ranges mixed the days. It now gives fastink and llama.cpp from Dec 5, and
   fastink (`fink_1`, 0.64–0.67) beside both mlx-vlm arms from Dec 6.
4. **Footnote 6's "8% less" compared fixed shifts while mlx-vlm's lag changed** (2 s on Dec 5, 1 s on Dec 6).
   At each run's lag, plain mlx-vlm is 4.9% lower on Dec 6 and fastink 6.3% lower; lag-free, 5.8% and 3.9%. Both
   engines read lower that day, not just mlx-vlm. The README now says so and no longer mentions the fans and
   thermal pressure next to it, since faster fans would raise the reading.
5. **The table's SoC row is a median over replies and its whole-machine row is over all tokens.** The SoC row's
   label now says so. Over all tokens the SoC figures are 0.38 (fastink), 1.17 (llama.cpp), 1.08 (mlx-vlm +
   DSpark) and 1.02–1.03 (plain mlx-vlm).
6. **"DSpark saved mlx-vlm no energy" undersold a cost.** Over all tokens, same day, its SoC energy is 6.5%
   (`vlm_ds_1`) and 4.8% (`vlm_ds_2`) above `vlm_1`'s, and the two DSpark runs are 1.6% apart, so the cost is
   larger than the A/A spread. On the whole machine it is a tie (+0.2% and −3.7% at each run's lag, −0.6% and
   −3.9% lag-free; plain mlx-vlm has one run that day). The README now says "5–6% more".
7. **The chart tool's comment had the days backwards** (Dec 5's llama.cpp runs peak at +1 s and Dec 6's `fink_1`
   at +2 s). Rewritten with the code.

Changed with them: `tools/engine_charts.py` (`SYS_SHIFTS` replaced by `sys_lag()` and `rest_of_machine()`;
`summary.json`'s `decode_j_per_token_sys_overall_shift{0,1,2}s` and `decode_watts_sys_shift{0,1,2}s` replaced by
`sys_lag_s`, `decode_j_per_token_sys_overall_at_lag`, `decode_watts_sys_at_lag`, `rest_of_machine_w` and the two
`_lagfree` fields; every other value unchanged, the 12 charts byte-identical), `summary.py` (the same two
estimates), `lag.py` (shift 3 and the lag-free estimate added) and the table above.

Not explained: the rest of the machine (sys minus SoC) draws 29–31 W in fastink's runs (`fink_1` 28.8, Dec 5
29.8, without its drafter 30.9 from 71 samples) against 21–24 W for llama.cpp and mlx-vlm (15.7 W for llama.cpp
+ DSpark). The lag-free estimate uses each run's own value, so this doesn't move the comparison, but it is about
7 W during decode that nothing here accounts for.

## Fourth fault-finding review (2026-12-06, after the third review's fixes)

A new session, told only to find faults, checked the public README against `data/`, the Dec 5 files and the
scripts. It found no wrong arithmetic, and confirmed every cell of the table above, the regenerated `summary.json`
and charts, and that the rest-of-machine estimate barely moves with the lag. Each finding was recomputed here
(`lag.py`, extended for this review; a separate script gave the same values, but it imported `sys_lag`,
`rest_of_machine` and `energy` from `tools/engine_charts.py`, so it checked `lag.py`'s use of them, not the
functions themselves; it was not kept) before anything changed:

1. **The whole-machine row still mixed days.** One row held fastink and llama.cpp from Dec 5 beside mlx-vlm from
   Dec 6, and the watts sentence spanned both days. The README now has one whole-machine row per day (Dec 5:
   fastink 0.70, llama.cpp 2.13, plain mlx-vlm 2.06; Dec 6: fastink 0.67, mlx-vlm + DSpark 1.87 and 1.93, plain
   1.94) and gives watts per day.
2. **The day difference is about the size of the same-day noise.** Both engines read 4–6% lower on Dec 6
   (lag-free: fastink −3.9%, plain mlx-vlm −5.8%; on CPU + GPU + DRAM −2.1% and −1.6%). The two same-day DSpark
   runs differ by 3.4% lag-free (4.0% at their lag). The README gives the 3% and says that this noise rests on one
   pair, instead of treating the day difference as established.
3. **The DSpark cost's counter was not named.** The 5–6% (+6.5% and +4.8%) is CPU + GPU + DRAM, against one plain
   run; on the whole machine the two DSpark runs read 0.6% and 3.9% less than it (lag-free). The README says both.
4. **The lag is per run, not per engine.** On Dec 5, llama.cpp's six power files peak at 1 s in three and at 2 s
   in three, and mlx-vlm's eight at 1 s in three and at 2 s in five; on Dec 6, `fink_1` peaks at 2 s and the three
   mlx-vlm runs at 1 s. Read at its peak lag, each of fastink's runs (all at 2 s) sits 1.5–3.8% below its lag-free
   figure, and every other run within 1%. So the old ranges (0.64–0.67 and 0.69–0.70) reached lower for fastink
   partly through its lag. Read at 1 s or at 2 s, every run lies between −4.7% and +1.9% of lag-free; at 1.5 s,
   between −1.4% and +2.0% (corrected in the fifth review, below; this sentence first said "within 2%" and that
   it suggested the true lag lies between 1 and 2 s). The table
   now gives the lag-free figure alone, for every engine, and `summary.json` keeps both. This raised fastink's Dec 6
   figure from 0.64–0.67 to 0.67. "Agree within 4%" described fastink's runs; the others agree within 1%.
5. **"Not known" was too strong.** The rest of the machine rises with DRAM power in the decode windows:
   8.7 W + 3.00 × DRAM W, r 0.984 over nine runs (the reviewer, averaging DRAM differently: 8.0 + 3.13, r 0.985).
   Fitted to the six runs of the other engines alone (4.2 + 4.10 × DRAM W, r 0.968), the line predicts 32–35 W for
   fastink's three runs against 28.8–30.9 W measured. So DRAM power goes the right way to explain fastink's higher
   figure, but does not match it. This is a pattern found here, not a tested result; a run that changes DRAM
   traffic at a fixed GPU load would test it. The README says so.
6. **Numbers.** "53–55 W" for mlx-vlm with its drafter spanned both estimates (52.5–54.7); "30 W" for fastink's
   rest of machine was 28.8–30.9; llama.cpp + DSpark's 15.7 W was missing. Now 52–54 W (lag-free), 29–31 W and
   16 W.
7. **Footnote 7's logic.** "Over all tokens fastink read 11% low. So this row is over all tokens" did not follow:
   over all tokens the 0 s reading was still 11% low. Rewritten: the row sums all windows *and* uses the estimate
   that hardly depends on the lag.
8. **Traceability.** The README did not name the scripts behind 0.64–0.67, 1.87 / 1.94, 1.06, "6 of 18" and
   "11%". Footnote 7 and the raw-data line now name `lag.py` and `summary.py`.
9. **Code.** `rest_of_machine()` found the lagged sample by time, which could pick lag + 1 after two short gaps in a
   row. It now uses the sample index, as `sys_lag()` pairs them. `decode_j_sys` with ten or fewer samples would
   have passed `shift=None` and raised a TypeError; that is now guarded. The rest-of-machine windows can include
   replies that `bad()` or first-error truncation drop later, but no agent reply in these runs is dropped (checked
   for all ten runs). `summary.json` regenerated identically; the 12 charts are byte-identical.

Changed with them: `tools/engine_charts.py` (item 9), `lag.py` (`e_fastink_plain` added; the 1 / 1.5 / 2 s
comparison with lag-free, DRAM power, the peak lag of every power file and the DRAM fit), and the public README's
energy paragraph, table, footnotes 6 and 7, the methods bullet and the raw-data line.

## Fifth fault-finding review (2026-12-06, after the fourth review's fixes)

A new session, told only to find faults, checked the public README's energy paragraph, table and footnotes 6 and 7
against `data/`, the Dec 5 files and the scripts (its own scripts stayed in the session's scratch space). Each
finding was recomputed here before anything changed (with a script that imported `rest_of_machine` from
`tools/engine_charts.py`, not kept). `lag.py` prints every number below except the CPU + GPU + DRAM medians in
item 4 and the thermal counts in item 5, which come from `summary.py` (since the sixth review `lag.py` prints the
thermal counts too).

1. **"Always the same way" was wrong, and the error favoured fastink.** Footnote 7 said that reading the counter
   without its lag moves energy across the windows' edges "always the same way". The direction depends on whether
   CPU + GPU + DRAM draw more inside a decode window or in the 3 s before it. fastink's draw more inside (34.8–36.0
   W against 21.6–22.1 W, medians; 33.5 against 20.5 W without its drafter), so read at 0 s it comes out low:
   −12.2% against lag-free over all tokens on Dec 5, −10.5% on Dec 6, −5.4% without its drafter; per reply, the
   0 s reading is below the peak-lag one in 11 of 18 replies on both days. mlx-vlm's draw more before (30.8–34.6 W
   against 22.5–30.1 W), so it comes out high: +1.9% to +5.0%, above the peak-lag reading in 15–18 of 18 replies.
   llama.cpp: −2.7%, and +0.5% with its drafter. Against mlx-vlm, both errors favoured fastink.
2. **"1 s in some runs and 2 s in others, for each engine" was false for fastink.** All four of its power files
   peak at 2 s; llama.cpp's and mlx-vlm's at 1 or 2 s depending on the run.
3. **"11% low" was measured against the wrong figure.** It compared the 0 s reading with the peak-lag one; against
   the lag-free figure the row uses, fastink read 12.2% low on Dec 5 and 10.5% on Dec 6.
4. **The energy sentence compared across days, unevenly.** "0.37 J against 0.83 J" set fastink's Dec 5 median
   beside mlx-vlm + DSpark's Dec 6 one, and 0.83 was one of two runs (0.80 and 0.83). The README now compares
   within each day: Dec 5, 0.37 against 1.16 (llama.cpp) and 1.01 (mlx-vlm), 32% and 37%; Dec 6, 0.36 against
   0.80 and 0.83, 43–44%. The table cell gives both runs. "Under half of mlx-vlm's" is gone.
5. **"May be noise between days" did not follow.** The two DSpark runs ran in one session and the second ran hotter:
   heavy thermal pressure in 127 of its 250 decode samples, none of the first's 249 (`summary.py`). They don't
   measure the spread between days. The README now says the day difference is unexplained.
6. **The ±1 W claim was not computed by a committed script.** `lag.py` now prints the rest-of-machine median at the
   peak lag ±1 s: the largest change is 1.00 W (`fink_1`, 29.82 / 28.82 / 28.90 W); `e_fastink` 0.20 W,
   fastink without its drafter 0.39 W, the other engines' runs at most 0.11 W. It also prints what each median rests on: fastink's 18 and 20 samples in 4 windows of at least 8 s (71
   in 9 without its drafter), against 165–568 samples in 6–15 windows for the others. The README says so.
7. **"r 0.98" overstated the DRAM pattern.** The runs fall in two groups (DRAM 6.9–7.5 W in fastink's, 2.8–4.7 W in
   the others'), two of fastink's three runs are the same configuration, and the other engines' fit (r 0.968) rests on
   llama.cpp + DSpark (2.8 W): without it r is 0.753 over five runs. The README drops r and gives the groups.
8. **The 1.5 s reading.** "Within 2%" was not true (`fink_1` +2.0%, `vlm_1` −1.4%), and whether a good fit at
   1.5 s places the lag between 1 and 2 s depends on how each counter's sample is time-stamped (the SoC counters
   are means over the past second, `sys_w` one reading), so the README no longer says it. Item 4 of the fourth
   review is corrected in place.

Changed with them: the public README's energy paragraph, table cell, footnotes 6 and 7; `lag.py` (the edges and
rest ±1 s lines, the DRAM groups, the fit without its leverage point, the 1.5 s range); the comment above
`SYS_LAGS` in `tools/engine_charts.py` (`summary.json` and the 12 charts regenerate byte-identically); and the two
"separate script" sentences above, which now say where that script was.

## Sixth fault-finding review (2026-12-06, after the fifth review's fixes)

A new session, told only to find faults, checked the public README's energy paragraph, table and footnotes 6 and 7,
`lag.py`, `summary.py`, the chart tool's comment and this file against `data/` and the Dec 5 files. It found no
wrong arithmetic in the table. It raised ten points; each number below was recomputed here before anything changed
(`lag.py`, extended for this review, prints all of them except where `summary.py` is named).

1. **The "separate script" sentences overstated the checks.** The fourth and fifth reviews' checks here imported
   `rest_of_machine` (the fourth also `sys_lag` and `energy`) from `tools/engine_charts.py`, so they checked how
   `lag.py` used those functions, not the functions. Only the third review's script was standard library only.
   None was kept. The three sentences above now say so (corrected in place).
2. **Heat, time of day and order were not disclosed.** Within each day the arms ran once each in one order, not
   reversed, at different times (Dec 5: mlx-vlm 13:14, fastink 13:28, llama.cpp 19:01, llama.cpp + DSpark 19:59,
   fastink without its drafter 20:54; Dec 6: as the plan). macOS's thermal pressure in decode windows
   (nominal/moderate/heavy samples): fastink 73/0/0 and 76/0/0, fastink without its drafter 112/36/0, llama.cpp
   156/249/0 (61% moderate), llama.cpp + DSpark 211/465/0, mlx-vlm 330/0/0 (Dec 5) and 57/165/108 (Dec 6, 83%
   moderate or heavy, 33% heavy), mlx-vlm + DSpark 179/70/0 and 102/21/127. The hot Dec 6 mlx-vlm run came within
   1% of the cool Dec 5 one in speed (22.5 against 22.3 tok/s) and CPU + GPU + DRAM energy (0.998 against 1.006 J,
   `summary.py`). Footnote 6 now says this. *Corrected after the eighth review (its item 2): "hot" and "cool"
   here mean thermal pressure only; the Dec 6 run's die, GPU and CPU sensors read 2–5 °C lower than Dec 5's.*
3. **"18–71 readings in 4–9 of its 18 windows" mixed in a run the row doesn't use.** 71 readings in 9 windows is
   fastink without its drafter; the row's runs rest on 20 (`e_fastink`) and 18 (`fink_1`) readings in 4 windows.
   Taking every reading inside the decode windows instead (73 and 76) raises fastink's lag-free figure by 0.1% and
   1.1% (0.697 to 0.698, 0.670 to 0.677 J); the other runs move by 0.3% or less. The reviewer gave +0.5–0.7%
   from its own rule; the README gives the figures here.
4. **The energy rows did not say they cover decoding only.** All energy figures integrate over decode windows
   (first token to last); prefill is not counted. The paragraph and the three table rows now say "decoded
   token" and "decoding only, not prefill". The reviewer's script (scratch space, not kept; not rechecked here)
   integrated CPU + GPU + DRAM over whole turns instead (request sent to last token) and got fastink at 0.26–0.40
   of the others per token by median and 0.35–0.44 over all tokens, against 0.32–0.44 for decode alone: closer
   to llama.cpp, further from mlx-vlm, whose prefill on these turns is slower (time to first token on seeds 2–3,
   medians: fastink 1.22 s, llama.cpp 0.30 s, mlx-vlm 3.55–4.43 s). Those whole-turn figures are not in the README.
   *Corrected after the seventh review (its item 4):* `lag.py` now computes the whole-turn figures, and they are in
   the README. "Further from mlx-vlm" holds by median only: 0.266–0.295 whole turn against 0.356–0.443 decode
   only, but 0.346–0.376 against 0.341–0.365 over all tokens.
5. **The chart tool's comment gave the 0 s error's direction for fastink and mlx-vlm only.** llama.cpp read 2.7%
   low, and 0.5% high with its drafter. The comment above `SYS_LAGS` now says so and that the README uses the
   lag-free estimate (`summary.json` and the 12 charts regenerate byte-identically).
6. **"Given over all tokens only" did not say the figure is an estimate.** The paragraph, the sentence on the lag
   and the two whole-machine rows now say "lag-free estimate".
7. **The DRAM sentence still leaned one way.** Over the other engines' six runs, the rest of the machine follows
   die temperature (median in decode windows) about as closely as DRAM power: r 0.937 against 0.968, and 0.700
   against 0.753 without llama.cpp + DSpark. The reviewer looked at six quantities (CPU, GPU and DRAM power, their
   sum, fan speed, die temperature); with five runs, r 0.75 is far from settled. The DRAM line predicts 32.4–35.0
   W for fastink's runs (measured 28.8–30.9), the temperature line 19.1–25.8 W. The README now gives both and
   says we don't know why fastink's is higher; "which may be why" is gone.
8. **The fifth review said `lag.py` prints every number in it.** The CPU + GPU + DRAM medians of its item 4 and the
   thermal counts of its item 5 came from `summary.py`. Corrected in place; `lag.py` now prints the thermal
   counts too.
9. **Which drafter run the charts show.** Footnote 6 now gives it: the first, 36.2 tok/s and 0.83 J.
10. **"For reasons we don't know" was partly explainable.** Whole machine, lag-free, Dec 5 to Dec 6, split
    exactly by `lag.py` (seventh review; first split here by hand from `summary.py`'s rounded columns, which gave
    −5.9%, 78/14/8, −3.8% and 40/34/26): mlx-vlm 2.062 to 1.942 J (−5.8%), 81% of it the rest of the machine
    drawing 2.2 W less (22.8 to 20.6 W), 14% less CPU + GPU + DRAM energy (1.0324 to 1.0155 J), 5% speed; fastink
    0.697 to 0.670 J (−3.95%), 39% the rest of the machine (29.8 to 28.8 W), 32% a faster run (93.0 to 95.7 tok/s
    over all tokens, +2.9%), 28% CPU + GPU + DRAM (0.376 to 0.369 J). *After the seventh review (its item 1):*
    fastink's split can't be resolved, because its rest-of-machine change depends on how the counter is read
    (−0.2 to −1.0 W), so footnote 6 gives mlx-vlm's split only. Why the rest of the machine drew less is still
    unknown (mlx-vlm's Dec 6 run was the hotter one). *Corrected after the eighth review (its item 2): it met
    more thermal pressure, but its temperature sensors read 2–5 °C lower.*

Changed with them: the public README's energy paragraph, three table rows and footnotes 6 and 7; `lag.py` (run
times, thermal counts, die temperature, every-reading rest of machine, the die-temperature fit); the comment above
`SYS_LAGS` in `tools/engine_charts.py`; and the three review notes above (items 1 and 8). The pre-registered part
of this file still hashes to `e02db291…`.

## Seventh fault-finding review (2026-12-06, after the sixth review's fixes)

A new session, told only to find faults, checked the public README's energy paragraph, table and footnotes 6 and 7,
`lag.py`, `summary.py` and this file against `data/` and the Dec 5 files. It found the table's arithmetic, the
within-day ratios, the watts, the lags, the thermal counts and the token counts right. It raised nine points.
Each was checked against the data here before anything changed, and `lag.py`, extended again, prints every
number below.

1. **fastink's Dec 5 to Dec 6 split can't be resolved.** Split exactly (the change in the rest of the machine at
   the mean of 1 / tok/s, the change in speed at the mean rest of the machine, and CPU + GPU + DRAM), mlx-vlm goes
   2.0617 to 1.9419 J (−5.81%): 81% rest of the machine (22.79 to 20.63 W), 5% speed, 14% CPU + GPU + DRAM.
   fastink goes 0.6974 to 0.6698 J (−3.95%): 39%, 32% and 28%. But fastink's rest-of-machine change depends on how
   the counter is read: −1.02 W lag-free, −0.38 W over every reading in the windows, and −0.23 and −0.87 W at the
   peak lag minus and plus 1 s. Its median rests on 18–20 readings. mlx-vlm's change stays between −2.04 and −2.16 W.
   Footnote 6 now keeps mlx-vlm's 2.2 W and says that fastink's 4% can't be split (0.2–1.0 W less, depending on
   the reading).
2. **The correlations were selective.** The README gave r for DRAM power and die temperature, out of six
   quantities looked at. The telemetry records more. Several fit the other engines' six runs about as well, and
   they move together: DRAM power against die temperature gives r 0.93 over those runs. With six runs (five
   without llama.cpp + DSpark), none of these is a result. The README now says only that the rest of the machine
   drew 29–31 W in fastink's runs and 21–24 W in the others' (16 W for llama.cpp + DSpark), and that we don't know
   why. The full table is below, labelled exploratory.
3. **Heat may lower the rest of the machine, so a day can't be separated from heat.** In both pairs of mlx-vlm
   runs that differ in heat, the hotter run's rest of the machine read lower:
   - plain, Dec 5 to Dec 6: 22.79 to 20.63 W, thermal pressure 330/0/0 against 57/165/108;
   - with DSpark, run 1 to run 2: 23.87 to 22.55 W, 179/70/0 against 102/21/127.

   fastink's runs met nominal pressure throughout. Two pairs make this a pattern, not a result. Footnote 6 now
   says the pairs can't separate the day from heat. It no longer implies that comparing within a day controls for
   heat. *Corrected after the eighth review (its item 2): "hotter" here is thermal pressure; in the plain pair the
   temperature sensors disagree with it. Removed, as it took one side of an unknown: "If heat lowers this counter,
   comparisons in which the others ran hotter understate fastink's advantage on the whole machine, but" (before
   "two pairs make this a pattern"). Wording quoted after the ninth review (its item 7).*
4. **Counting decode only favours fastink against llama.cpp.** From request sent to last token, with prefill
   counted, `lag.py` gives the following, fastink against the other engine of the same day, CPU + GPU + DRAM
   J per token:

   | | Decode only, median | Decode only, all tokens | Whole turn, median | Whole turn, all tokens |
   |---|---|---|---|---|
   | Dec 5, llama.cpp | 0.322 | 0.321 | 0.398 | 0.437 |
   | Dec 5, llama.cpp + DSpark | 0.292 | 0.267 | 0.258 | 0.326 |
   | Dec 5, mlx-vlm | 0.371 | 0.365 | 0.266 | 0.376 |
   | Dec 6, mlx-vlm | 0.356 | 0.363 | 0.273 | 0.375 |
   | Dec 6, mlx-vlm + DSpark, run 1 | 0.430 | 0.341 | 0.288 | 0.346 |
   | Dec 6, mlx-vlm + DSpark, run 2 | 0.443 | 0.346 | 0.295 | 0.353 |

   Prefix caching is part of the cause. On seeds 2–3, which repeat earlier prompts, llama.cpp served all but 4
   prompt tokens from its cache in 10 of 12 turns and the shared 604 in the other 2 (median 1136 of 1140; 0.30 s
   to the first token). fastink served 592 or 604, because it reused only the
   tokens that all the prompts share (592 or 604, by prompt), on every turn after the first (1.22 s). *Corrected
   after the ninth review (its item 7): this said "fastink served 598", the median of nine 592s and nine 604s.* mlx-vlm served none
   (3.55–4.43 s). *Corrected after the eighth review (its items 1 and 5): the cache explains only part of the
   rise, and the count is now exact.* The README now gives the whole-turn figures against llama.cpp and against mlx-vlm next to the
   decode-only ones. This rechecks the sixth review's item 4, which quoted the reviewer's unkept script: its 0.26–0.40
   by median and 0.35–0.44 over all tokens agree with `lag.py` to rounding, apart from the llama.cpp + DSpark row
   (0.326). Item 4 there is corrected in place: "further from mlx-vlm" holds by median only.
5. **Not every number could be traced.** Footnote 7 named `lag.py` and `summary.py`, but the Dec 5 speeds,
   watts and CPU + GPU + DRAM medians (22.9 and 16.4 tok/s, 1.16 and 1.28 J, 27 W) come from
   `bench/2026-12-05-engines/summary.json`, written by `tools/engine_charts.py`. Footnote 7 now names all three.
   This run's `data/`, `summary.py` and `lag.py` must be committed before the README is published.
6. **Footnote 6 did not label medians and all-token figures.** "fastink 0.36 against 0.37 J" are medians (over
   all tokens 0.369 against 0.376 J). The hot Dec 6 mlx-vlm run came within 1% of the cool Dec 5 one by median
   (CPU + GPU + DRAM −0.8%, speed +0.9%; *after the eighth review: hot and cool by thermal pressure only*). Over all tokens it was −1.6% and +0.5%. Both are labelled now.
7. **"1% and 4% less" did not say which reading.** Those figures are the lag-free estimate: −0.6% and −3.9% (1.930
   and 1.867 against 1.942 J). At each run's lag they are +0.2% and −3.7% (1.946 and 1.871 against 1.943 J). The
   paragraph now says lag-free estimate.
8. **Two things were not disclosed.** First, each arm's agent turns ran once a day, except mlx-vlm + DSpark, which
   ran twice. Second, the lag-free estimate is about the fifth way of reading the whole-machine counter that was
   tried, and it was chosen after seeing the data. The earlier ones were per reply, at 0 s, at fixed shifts of
   1–2 s, and at each run's lag. Most of them read fastink lower (at 0 s by 10.5–12%). None was published; the
   public README gave CPU + GPU + DRAM only. Footnotes 6 and 7 now say both. The reviewer also gave a whole-turn
   figure (0.52 J) that could not be reproduced here, so it is not used.
9. **Two of the sixth review's items needed correcting.** Item 10's hand split had rounding errors (−5.9%,
   78/14/8, −3.8%, 40/34/26). `lag.py` now gives −5.81%, 81/5/14, −3.95% and 39/32/28. Item 4's "further from
   mlx-vlm" holds by median only. Both are corrected in place, with notes.

### Rest of the machine against what the telemetry records (exploratory)

Below, each quantity's median in the decode windows, correlated over the other engines' six runs with the rest of
the machine (lag-free, W). r5 drops llama.cpp + DSpark, the run with the lowest DRAM power and rest of the machine.
The fastink column lists `e_fastink`, `e_fastink_plain` and `fink_1`, in that order. These numbers came from
looking at the data. No fit to fastink's runs was tried beyond the DRAM and die-temperature lines that the fourth to
sixth reviews give.

| Quantity | r | r5 | Others | fastink |
|---|---|---|---|---|
| `dram_w` (W) | +0.97 | +0.74 | 2.83–4.76 | 7.36, 7.45, 6.92 |
| `t_die` (°C) | +0.94 | +0.70 | 59.3–65.7 | 63.9, 67.2, 61.6 |
| `gpu_busy` | +0.94 | +0.46 | 0.61–1.00 | 1.00, 1.00, 1.00 |
| `t_die_avg` (°C) | +0.91 | +0.57 | 57.9–63.4 | 60.1, 64.2, 58.2 |
| `t_gpu` (°C) | +0.90 | +0.89 | 81.2–89.2 | 94.7, 90.7, 90.4 |
| `swap_mb` | +0.76 | +0.45 | 308–400 | 336, 250, 375 |
| `t_cpu` (°C) | +0.75 | +0.43 | 79.0–89.1 | 87.3, 84.5, 84.1 |
| `t_bat` (°C) | −0.71 | −0.74 | 33.9–35.9 | 34.0, 35.7, 34.2 |
| `soc_w` (W) | +0.68 | +0.64 | 21.8–30.5 | 37.4, 30.9, 36.6 |
| share of samples under thermal pressure | −0.54 | −0.75 | 0.00–0.83 | 0.00, 0.24, 0.00 |
| `load1` | +0.49 | +0.05 | 1.44–2.61 | 1.67, 12.18, 1.24 |
| `gpu_w` (W) | +0.47 | +0.57 | 14.8–22.9 | 29.6, 22.1, 28.7 |
| `gpu_mhz` | +0.37 | +0.46 | 1293–1296 | 1205, 1085, 1267 |
| `cpu_w` (W) | +0.22 | −0.22 | 2.09–3.83 | 0.73, 1.65, 0.70 |
| fan (rpm, sum) | +0.04 | +0.15 | 6723–9925 | 4828, 9219, 6195 |

`mem` (macOS memory pressure level) is constant. The rest of the machine is 22.79, 21.76, 15.69, 23.87, 20.63 and
22.55 W in the others' runs and 29.84, 30.88 and 28.82 W in fastink's. A test would vary one quantity while holding
the others, for example DRAM traffic at fixed GPU load and temperature, with a wall meter.

Changed with them: the public README's energy paragraph (whole-turn sentence, "lag-free estimate" on the drafter
comparison) and footnotes 6 (medians labelled, the split replaced, heat, one run per arm per day) and 7 (the
correlation sentences replaced, the reading chosen after the data, every source named). `lag.py` gained the whole
turn, the time to first token and cache use on seeds 2–3, the same-day ratios, the correlation table, the DRAM
against die temperature line and the Dec 5 to Dec 6 split, and prints the rest of the machine to 0.01 W. The sixth
review's items 4 and 10 are corrected in place. The pre-registered part of this file still hashes to `e02db291…`.

## Eighth fault-finding review (2026-12-06, after the seventh review's fixes)

A new session, told only to find faults, checked the public README's energy paragraph and footnotes 6 and 7,
`lag.py` and this file against `data/` and the Dec 5 files. It raised six points. Its own scripts were not used:
each point was rechecked with a separate script, then `lag.py` was extended to print every number below (the
sections after the same-day ratios). *After the ninth review (its item 7): that script is now kept here as
`check8.py`, with only its path line changed; it reruns to the same values.*

1. **Prefix caching explains only part of the whole-turn rise.** Three checks, CPU + GPU + DRAM throughout:
   - On seed 1 alone, where no engine served more than the shared prefix from cache, fastink against llama.cpp
     still rises from 0.296 / 0.324 (decode only, median / all tokens) to 0.365 / 0.435 (whole turn). Seed 1 is 6
     turns, and fastink's replies were much shorter there (1394 tokens against 2367–3352), which spreads its
     prefill over fewer tokens, so these move a lot.
   - With llama.cpp's own seed-1 prefill energy put in for its seeds 2–3 (same prompts), fastink against llama.cpp
     is 0.318 by median (decode only 0.322) but 0.359 over all tokens (decode only 0.321).
   - Over all turns, fastink's prefill took 0.35–0.38 of mlx-vlm's prefill energy and 0.37 of llama.cpp + DSpark's
     (which served only the shared prefix), against 0.18–0.35 in decode. Its lead is smaller in prefill, so over
     all tokens, decode only favours fastink against every engine here, not only llama.cpp.

   The README now says "partly because", gives the 32% and 36% above, and says that over all tokens the decode-only
   figures favour fastink against every engine. Item 4 of the seventh review is corrected in place.
2. **"Hot" and "cool" followed thermal pressure, and the sensors disagree.** In decode windows (medians):

   | Run | Die / GPU / CPU (°C) | Fan (rpm, sum) | Moderate or heavy pressure |
   |---|---|---|---|
   | mlx-vlm, Dec 5 | 64.6 / 87.6 / 89.1 | 6723 | 0% |
   | mlx-vlm, Dec 6 | 62.3 / 83.3 / 83.7 | 8740 | 83% (heavy 33%) |
   | mlx-vlm + DSpark, run 1 | 64.4 / 88.6 / 84.7 | 9925 | 28% (heavy 0%) |
   | mlx-vlm + DSpark, run 2 | 65.7 / 89.2 / 86.2 | 9559 | 59% (heavy 51%) |

   The Dec 6 plain run met more pressure yet read 2–5 °C cooler (with fans 2000 rpm faster); the second DSpark run
   met more pressure and read 0.5–1.5 °C warmer. Footnote 6 now says "more thermal pressure" and gives the sensors.
   The seventh review's item 3 dropped a one-sided sentence; it and the sixth review's items on the Dec 6 run are
   corrected in place with notes.
3. **mlx-vlm ran without its prefix cache, and the README didn't say so next to the whole-turn figures.**
   Confirmed: `run.sh` (line 23) here and `bench/2026-12-05-engines/run_engine.sh` (line 41) start mlx-vlm without
   `APC_ENABLED`, mlx-vlm defaults it to off (`apc.py`, `server/runtime_config.py`), and every mlx-vlm run reports 0
   cached prompt tokens on seeds 2–3. So the whole-turn figures against mlx-vlm compare against its default, not
   its best for repeated prompts: with its cache on, its seeds 2–3 would likely have cost less (our estimate, not
   measured on these turns; its cache was tried on Dec 5 only on the long-context workloads, footnotes 3 and 5).
   The README now says "run without its prefix cache (off by default)" next to those figures.
4. **Per turn reads differently from per token.** On the same 18 prompts, total CPU + GPU + DRAM energy over the
   turns, fastink against: llama.cpp 0.333 (median of per-turn ratios 0.355), llama.cpp + DSpark 0.219 (0.278),
   mlx-vlm 0.357 and 0.356 (0.358, 0.346), mlx-vlm + DSpark 0.341 and 0.348 (0.342, 0.352). Reply tokens: fastink
   6955 (2 replies at the 1024 cap), llama.cpp 9138 (5), llama.cpp + DSpark 10375 (6), mlx-vlm 7309 (3), mlx-vlm +
   DSpark 7047 (4). Per token, llama.cpp's longer replies spread its energy further, so fastink reads less
   favourably per token (44% over all tokens) than per turn (33%). The README adds the per-turn figures.
5. **"1136 of 1140" was a median.** Exactly: on seeds 2–3, llama.cpp served all but 4 prompt tokens from cache in
   10 of 12 turns and the shared 604 in the other 2. The README and item 4 of the seventh review now say this.
6. **The turn figures stop at the last token, and fastink draws more just after.** Median CPU + GPU + DRAM power
   in the 2 s after each turn's last token: fastink 6.2 W (`e_fastink`) and 8.4 W (`fink_1`), the others 4.2–5.3 W.
   fastink's excess over the same-day engine is 26–89 J over 18 turns, 0.6–2.3% of its whole-turn energy. Why is
   not checked. Footnote 7 now says the turn figures leave this out. *Wrong, found by the ninth review (its item
   1): those 2 s hold the end of the turn's own last second and, 2.01 s after the last token, the start of the next
   request. Between turns, fastink drew 0.5–0.6 W and the others 0.2–0.7 W; what this item measured was energy the
   turn figures had lost at their edge. Footnote 7 now says so and the figures put it back.*

Changed with them: the public README's energy paragraph (whole-turn sentences, the mlx-vlm prefix-cache note, per
turn) and footnotes 6 (thermal pressure and sensors) and 7 (the 2 s after a turn); `lag.py` (seed 1 alone, prefill
and decode energy, the cache counts, the counterfactual, per turn, the 2 s after, the sensors); the sixth review's
items on the Dec 6 run and the seventh review's items 3, 4 and 6, corrected in place with notes. The pre-registered
part of this file still hashes to `e02db291…`.

## Ninth fault-finding review (2026-12-06, after the eighth review's fixes)

A new session, told only to find faults, checked the same text against the data. It raised seven points. Every
number below is printed by `lag.py` (the sections from "ninth review"; `python3 -I -B lag.py`), and all seven were
confirmed.

1. **The decode and turn figures lose energy at their edges, fastink's most.** The CPU, GPU and DRAM counters give
   the mean over the second before each reading (readings 0.99–1.01 s apart in every run), and `integrate()` splits
   the second that straddles a window's edge pro rata. At a turn's last token the other side is the harness's pause
   (the next request came 2.00–2.23 s after the last token, in every run), where the draw falls to 0.5–0.6 W for fastink
   and 0.2–0.7 W for the others (median of the whole second after the turn; *tenth review: fastink without its
   drafter 1.5 W*), so the turn's last fraction of a
   second was counted at the second's mean. `edge()` takes the pause's part at the level of that next whole second
   instead (and, for the whole turn, the second in which the request arrives at the level of the whole second
   before it). All 18 turns of every run have whole seconds in the pause on both sides. *(Tenth review: not each run's first
   turn, whose request followed the unrecorded warm-up with no pause, so the second before it is the warm-up's
   tail; item 9 there.)* The end edge adds to decode
   energy: fastink 4.9% (Dec 5) and 5.8% (Dec 6), with 5 and 6 decode windows under 1 s; fastink without its
   drafter 1.6%; the other engines 0.6–1.5%.

   | Run | Median over replies, J/tok | Whole machine, lag-free, all tokens, J/tok |
   |---|---|---|
   | fastink, Dec 5 | 0.374 → 0.393 | 0.697 → 0.716 |
   | fastink without its drafter, Dec 5 | 0.500 → 0.510 | 0.969 → 0.977 |
   | llama.cpp, Dec 5 | 1.160 → 1.177 | 2.130 → 2.141 |
   | llama.cpp + DSpark, Dec 5 | 1.278 → 1.291 | 2.436 → 2.444 |
   | mlx-vlm, Dec 5 | 1.006 → 1.041 | 2.062 → 2.075 |
   | fastink, Dec 6 | 0.356 → 0.387 | 0.670 → 0.691 |
   | mlx-vlm, Dec 6 | 0.998 → 1.021 | 1.942 → 1.955 |
   | mlx-vlm + DSpark, run 1 | 0.829 → 0.864 | 1.930 → 1.944 |
   | mlx-vlm + DSpark, run 2 | 0.803 → 0.837 | 1.867 → 1.882 |

   fastink against the same-day engine, pro rata → edges fixed:

   | Pair | Decode only, median | Decode only, all tokens | Whole turn, median | Whole turn, all tokens | Whole machine, lag-free |
   |---|---|---|---|---|---|
   | Dec 5, llama.cpp | 0.322 → 0.334 | 0.321 → 0.333 | 0.398 → 0.428 | 0.437 → 0.455 | 0.327 → 0.334 |
   | Dec 5, llama.cpp + DSpark | 0.293 → 0.304 | 0.267 → 0.278 | 0.258 → 0.281 | 0.326 → 0.341 | 0.286 → 0.293 |
   | Dec 5, mlx-vlm | 0.372 → 0.377 | 0.365 → 0.378 | 0.266 → 0.278 | 0.376 → 0.390 | 0.338 → 0.345 |
   | Dec 6, mlx-vlm | 0.357 → 0.379 | 0.363 → 0.379 | 0.273 → 0.280 | 0.375 → 0.394 | 0.345 → 0.354 |
   | Dec 6, mlx-vlm + DSpark, run 1 | 0.430 → 0.448 | 0.341 → 0.356 | 0.288 → 0.294 | 0.345 → 0.363 | 0.347 → 0.356 |
   | Dec 6, mlx-vlm + DSpark, run 2 | 0.444 → 0.462 | 0.346 → 0.361 | 0.294 → 0.305 | 0.353 → 0.371 | 0.359 → 0.367 |

   The fix is an estimate. If the draw tails off after the last token rather than dropping at once, the next second
   is below the pause's part of the straddling second and the fixed figure gives the turn slightly too much; the pro
   rata figure gives it too little whenever the turn draws more than the pause. The README now gives the fixed
   figures in its text and table, says how they were made, and says that the charts and `summary.json` (from
   `tools/engine_charts.py`'s `energy()`, the same pro rata split) still show the old ones. Its "2 s after a turn"
   sentence is replaced; item 6 of the eighth review is corrected in place.

   Not raised by the reviewer, found while checking this: the first token splits a second between prefill and
   decode the same way. `first_token()` estimates the decode part from the whole second before it (in 3–18 of 18
   turns, by run) or after it (10–18): it moves decode-only energy by −1.5% to +0.9%, the two estimates disagree in
   sign for fastink (−0.5% / +0.6% and −0.3% / +0.9%), and both are at or below zero for mlx-vlm (−1.5% to 0.0%). So that
   edge is left pro rata and named in footnote 7 as a ±1.5% uncertainty on decode-only figures; the whole-turn
   figures don't have it. *(Tenth review: on the ratios it is not ±; both estimates raise fastink's share, item 3
   there.)*
2. **"Per turn 33%" was the ratio of totals, and reply length isn't controlled.** The median of the per-turn ratios
   against llama.cpp is 0.355 (total 0.333; edges fixed 0.382 and 0.346). Reply length is an outcome here: on the
   same prompts llama.cpp wrote 9138 tokens, fastink 6955, and fastink without its drafter 9980. The README now
   gives the totals with that caveat.
3. **The eighth review's counterfactual gave llama.cpp a cold prefill.** It put llama.cpp's seed-1 prefill in for
   seeds 2–3, but its seed-1 `edit_tool` turn was its first request (0 cached, 504 J), where fastink served 604 on
   seeds 2–3. llama.cpp + DSpark's same prompt took 502 J cold and 405 and 395 J with 604 cached (×0.797); with that
   turn scaled by it, fastink against llama.cpp is 0.329 by median and 0.364 over all tokens (pro rata), 0.340 and
   0.380 with edges fixed (was 0.318 and 0.359). An estimate: the scale comes from the other llama.cpp arm. The
   README gives 34% and 38% and says how. "First-pass" is replaced by "seed-1".
4. **"Decode only 34–37%" against mlx-vlm over all tokens was 34–36%** (0.3411, 0.3464, 0.3631, 0.3647). With edges
   fixed it is 36–38% (0.3564–0.3793), which the README now gives.
5. **"Over all tokens that favours fastink against every engine" holds only over all tokens.** By the median over
   replies, the decode-only ratio is higher than the whole-turn one against mlx-vlm (0.377–0.462 against
   0.278–0.305, edges fixed) and llama.cpp + DSpark (0.304 against 0.281); only against llama.cpp is it lower (0.334
   against 0.428). The README now says so.
6. **Footnote 6's "neither separates the day from the heat" doesn't follow for the drafter pair**, which ran in one
   session on one day. In the plain pair the Dec 6 run's fans ran about 2000 rpm faster (8740 against 6723 rpm,
   medians of the summed fan speeds) and its rest of the machine still drew 2.2 W less. Footnote 6 now says the plain pair can't separate day
   from heat, and the drafter pair shows the rest of the machine moving 1.3 W within a day.
7. **Three notes here were wrong or incomplete:** the seventh review's item 3 removed a sentence without quoting
   it; "fastink served 598" was a median (each turn served 592 or 604); the eighth review cited a separate script
   that wasn't in this folder. Fixed in place: the sentence is quoted, the counts are exact, and the script is kept
   as `check8.py`.

Changed with them: the public README's energy paragraph, its table's energy rows, footnotes 6 and 7 and the method
note on energy; `lag.py` (`edge()`, `first_token()` and the ninth-review sections); `check8.py`; the notes above.
The charts and `summary.json` are unchanged and still count the edges pro rata. The pre-registered part of this file
still hashes to `e02db291…`.

## Tenth fault-finding review (2026-12-06, after the ninth review's fixes)

A new session, told only to find faults, checked the public README's energy text against the data. It raised ten
points, and all ten were confirmed by rerunning its checks. Its scripts held absolute paths, so their logic is now
in `lag.py` (the sections from "tenth review"); every number below is printed there or in the ninth-review sections.

1. **Footnote 7 compared the 0 s reading with the pro rata figure but called it "the row's figure"**, and the row is
   now edge-fixed. fastink at 0 s is 12.2% and 10.5% under the lag-free estimate counted pro rata (like for like),
   14.5% and 13.4% under the row (0.612 against 0.716, 0.599 against 0.691). The footnote now says which.
2. **Footnote 6's "within 1%" in CPU + GPU + DRAM energy** (mlx-vlm without its drafter, Dec 5 → Dec 6) was pro rata;
   edge-fixed it is −1.9% (1.041 → 1.021). Now "within 2%".
3. **The first-token boundary leans one way on the ratios.** On each engine's own figure `first_token()`'s two
   estimates move decode energy by −1.5% to +0.9%, but on fastink's share of each other engine's energy both
   estimates raise it: medians over replies +0.4% to +3.7%, all tokens −0.2% to +1.3% (raised in 11 of 12). The
   pro rata boundary the decode-only figures use therefore favours fastink by up to that much. The README says so;
   the whole-turn figures don't have this edge. *Corrected after the eleventh review (its item 7): "both raise it"
   and "−0.2%" contradict each other, and the estimates cover only some turns (fastink 9–12 of 18, llama.cpp's first
   3 of 18), so "up to that much" is not a bound.*
4. **"The charts show fastink lower" was one-sided.** Pro rata, every engine reads lower and fastink most, so in
   the charts fastink's share of each other engine's energy (medians) is 2.0–6.0% smaller than in the text
   (0.3219/0.3337 to 0.3564/0.3790). The README and its method note now say the charts favour fastink by 2–6%. *Wrong, found by the
   eleventh review (its item 2): this mixed denominators (0.3564 is an all-token figure; the like-for-like median is
   0.3571), and the charts set Dec 5's fastink against every bar, the Dec 6 DSpark run included, where the chart
   shows fastink's share 0.6% LARGER than the text.*
5. **The sources were wrong.** The edge-fixed energy and watt figures come from `lag.py`, not `summary.json` or
   `summary.py`, which give the speeds. Fixed in footnote 7 and in the list of raw results.
6. **The counterfactual read as if llama.cpp's cache hits were an artefact.** On the repeated prompts llama.cpp
   reused the whole prompt and fastink only the shared 592–604 tokens; that is fastink's prefix cache falling
   short, not the harness favouring llama.cpp, and we haven't found why. The README now gives 43% and 45% as the
   figures and the counterfactual (34%, 38%) as what they would be had llama.cpp prefilled those turns too.
7. **"33–37%" on the whole machine is decode only.** Over whole turns, taking the rest of the machine to draw in
   prefill what it drew while decoding (not checked), fastink's share is 0.453 of llama.cpp's (0.365 with its
   drafter) and 0.372–0.386 of mlx-vlm's. The README now labels the 33–37% and gives 45% and 37–39% as an estimate.
8. **"36–38% of mlx-vlm's in total" per turn** is 36–37% edge-fixed (0.3586–0.3746). Fixed; "the same 18 prompts"
   is now "the same 18 turns" (6 prompts, 3 seeds).
9. **Each run's first turn has no pause before it.** `tools/engine_compare.py` sleeps 2 s only after recorded
   requests, so the first recorded request follows the warm-up at once and `edge()` took the warm-up's tail
   (5.8–22.7 W) for pause. Leaving that edge out changes no median and the all-token whole-turn ratios by 0.11
   point or less (largest 0.3900 → 0.3889). The README says so; the ninth review's item 1 has a note.
10. **The tail caveat's direction is mixed.** Against a draw that drops at once at the last token (checked on the
    10–18 turns per run whose two samples before the end lie in decode), `edge()` gives fastink +0.09% and +0.34%
    (+0.22% without its drafter), the plain engines +0.37% to +0.65%, and the drafter runs +0.14% to +0.26%: it
    favours fastink by 0.2–0.6% against the plain engines and moves it by 0.2% or less either way against the
    drafter runs. Between turns fastink without its drafter draws 1.52 W, not 0.5–0.6 W; the README now gives it.
    Also checked: the energy paragraph's 37 W is the edge-fixed decode power (36.7 and 37.4 W; pro rata 35.0 and
    35.3), while footnote 7's 35–36 W are medians of the readings inside decode windows; the footnote now says so.
    *Wrong, found by the eleventh review (its item 1): they are medians over replies of each window's mean power
    (`lag.py`'s `ins`); the readings' own medians are higher.*

Changed with them: the public README's energy paragraph, footnotes 6 and 7, the method note on energy and the list
of raw results; `lag.py` (the tenth-review sections, and each turn's duration and start kept in `turns`); the notes
above. The charts and `summary.json` are unchanged. The pre-registered part of this file still hashes to
`e02db291…`.

## Eleventh fault-finding review (2026-12-06, after the tenth review's fixes)

A fresh reviewer, told only to find faults, checked the public README's energy text, footnote 7 and method note
against the data after the tenth review's fixes. It raised 8 findings; I checked each against the data and all 8
hold. Every number below is printed by `lag.py` (the sections from "eleventh review", and the ninth- and
tenth-review sections it names).

1. **Footnote 7's "35–36 W against 22 W, medians of the readings"** are medians over replies of each decode window's
   mean (and of the 3 s before it), not medians of the readings. The footnote now says so; the tenth review's item
   10 has a note.
2. **"The charts favour fastink by 2–6%"** was wrong in range and in one direction. The charts set Dec 5's fastink
   (`e_fastink`) against every bar (`tools/engine_charts.py` CONFIGS). Decode-only medians: against llama.cpp,
   llama.cpp + DSpark and mlx-vlm the chart's share is 3.4%, 3.8% and 1.5% smaller than the text's; against mlx-vlm
   + DSpark (`vlm_ds_1`, Dec 6, set against `fink_1` in the text) it is 0.6% larger (0.4509 against 0.4482). Within a
   day, pro rata makes the shares 1.5–5.8% smaller; the 5.8% pair (`fink_1`/`vlm_1`) is not in the charts. The
   README and its method note now give 1.5–3.8% smaller and 0.6% larger.
3. **The drop-at-once tail check leaves out fastink's shortest replies.** It needs two readings inside decode before
   the last token, so it covers all 18 turns of each other engine but 10 and 12 of fastink's 18 (15 of 18 without
   its drafter). On the 8 and 6 left out (decode 0.61–1.93 s) the second holding the last token adds 18.7% and 51.2%
   to their decode energy (summed), 46% of the energy this edge adds in each of fastink's runs; on the checked turns
   +3.0% and +3.3%. The check's 0.1–0.3% are sums over checked turns. How the draw ends on short replies is not
   known; the README now says so.
4. **The cache-shortfall counterfactual has a measured counterpart.** On the first sendings (seed 1), both engines
   reused only the shared prefix; whole turn, edges fixed, fastink / llama.cpp is 0.382 (median) and 0.465 (all
   tokens), against 0.422 and 0.468 on seeds 2–3 (pro rata, seed 1: 0.365 and 0.435). On seed 1 fastink wrote 1394
   reply tokens and llama.cpp 2407, which raises fastink's per-token share of prefill, so this does not settle the
   34% / 38% estimate either way. The README now gives it. (Against llama.cpp + DSpark: 0.357 / 0.457 on seed 1,
   0.276 / 0.312 on seeds 2–3.)
5. **Footnote 7's fixed-shift readings and the method note's at-lag readings were against the pro rata figure**,
   not the row's (edges fixed). Against the row: −7.1% to +1.3% at 1 s or 2 s, −3.2% to −0.1% at 1.5 s; at each
   run's peak lag, fastink −4.0% and −6.8% (−4.1% without its drafter), the others −1.6% to +0.1%. So reading the
   counter at the lag would lower fastink's figure; the row's way is, if anything, against fastink. Both now
   give both.
6. **The whole-turn whole-machine estimate's direction can be checked.** It takes the rest of the machine to draw
   in prefill what it drew in decode. In fastink's runs it drew less in prefill: 21.5 and 18.6 W (20.1 without its
   drafter), against 30.0 and 29.4 W in decode (medians of 10–12 readings at least 1 s inside prefills of 4 s or
   more, at the run's peak lag). The others are mixed (prefill 18.0–24.9 W against decode 15.7–23.9 W). Reading the
   counter directly over whole turns, each run at its peak lag, gives fastink / llama.cpp 0.429 and fastink /
   mlx-vlm 0.346–0.366 (0.39–0.43 and 0.32–0.37 over 1–2 s), against the estimate's 0.453 and 0.372–0.386. So the
   estimate likely overstates fastink's share; the README now says so and gives the direct reading.
7. **"Both estimates raise … (raised in 11 of 12)"** contradicts itself, and the first-token estimates exist only on
   turns with a whole reading on that side of the boundary (fastink 9–12 of 18, llama.cpp 3–18, mlx-vlm all; the
   ninth-review section), so "by up to that much" is not a bound. Reworded in the README; the tenth review's item 3
   has a note.
8. **Wording.** "0.1 point or less" is 0.11 (0.3900 → 0.3889); "scaled by the 0.80 that the shared prefix saved"
   was backwards (0.80 is what llama.cpp + DSpark still spent with the prefix cached: 405 J against 502 J cold);
   "the 592–604 tokens all the prompts share": the shared prefix is 604 tokens (llama.cpp reused 604 on every
   first sending after the first), and fastink reused 592 of them on three of the six prompts, 604 on the other
   three. Fixed.

The reviewer also confirmed the other numbers in the energy paragraph, footnotes 6 and 7 and the method note, the
first-turn and "fastink's own shortfall" statements, the sources, and that `run.sh`, `chain.sh` and the
pre-registered part of this file match `prereg.sha256`.

Changed with them: the public README's energy paragraph, footnote 7 and method note; `lag.py` (the
eleventh-review sections); the tenth review's items 3, 4 and 10 (notes). The charts and `summary.json` are
unchanged. The pre-registered part of this file still hashes to `e02db291…`.
