# Routing prediction: can knowing the next experts pay for itself?

**Question.** When only part of the experts is in memory (see [expert caching](../expert-caching/README.md)), a token
waits for every routed expert that is missing. A predictor that guesses which experts come next can start those
reads early. On an M1 Max with its internal SSD, does a predictor's gain survive its own cost?

**Status: ONGOING.** Engine measurements on development prompts are done. The confirmation on held-out prompts,
registered before the run, has not run. v0.0.1 ships without a predictor (`--predictor none`); see
[Release scope](#release-scope).

## The predictors

| Name | What it predicts from | Training |
|---|---|---|
| `none` | nothing: least-recently-used replacement, reads on demand | none |
| `lens8` | the next layer's router applied to the current layer's hidden state (a logit-lens-style guess), top 8 | none |
| `rt8_lmap` | layers 1-8: a table keyed by the previous and current token (ridge regression); layers 9-39: a linear map from the hidden state; top 8 each | fitted on development prompts |
| `f16` | `rt8_lmap`'s table for layers 1-8; for 9-39 the linear map's top 16, filtered by a small MLP | fitted on development prompts |

All of them run on the GPU inside the decode step and only decide which reads to issue. They do not change what is
computed, so the output stays the same: in the engine comparison below, every arm's token ids equalled a reference
capture recorded on the all-resident engine, in 855 of 855 runs (measured).

## How the work went

1. **Simulator first (computed).** We recorded the exact engine's routing on development prompts and replayed it in
   a simulator of the pool, the SSD queue and the per-layer compute. The simulator's miss counts matched the engine
   read for read; its absolute times ran 12-14 % fast.
2. **Bounds (measured).** An oracle that prefetches the true next-token experts closes 58.5 % of the gap between
   `none` and fully resident at a 30 % pool (37.89 against 23.85 ms per token; resident 13.89). Nothing can do
   better than the oracle with this SSD.
3. **Where the simulator points.** Removing the training-free `lens8`'s false positives, with no change in misses,
   was worth more than finding more of the misses: on this device, wasted reads cost more than they save. That
   pointed to `f16`'s filter. In the simulator, on prompts held out from fitting, `f16` with learned retention beat
   `lens8` by 5-8 % (a registered result, computed).
4. **The engine disagreed (measured, registered).** The engine comparison (855 runs: 810 analysed at pools of 20, 30 and 40 %, plus 21 warm-up runs and
   24 repeat runs for the noise estimate;
   about 13 hours, 2026-12-15) gave:

| Throughput ratio (pool 20 / 30 / 40 %) | Measured | Registered expectation |
|---|---|---|
| `rt8_lmap` / `none` | 1.228 / 1.170 / 1.105 | |
| `lens8` / `none` | 1.076 / 1.053 / 1.023 | |
| `f16` / `lens8` | 1.095 / 1.055 / 1.012 | at least +4 % at each pool: met at 20 and 30 %, not at 40 % |
| `f16` / `rt8_lmap` | 0.959 / 0.949 / 0.937 | at least +1.5 % at 30 and 40 %: **REFUTED**, `f16` is 5-6 % behind |

   95 % intervals were about ±0.005-0.013 on these ratios; noise from 12 repeated pairs: median |log difference|
   0.0064. 803 of the 810 analysed runs were used: one run had the GPU clock below the 1,000 MHz rule, and the
   registered analysis then drops that prompt (all 7 arms) at the 30 % pool. Medians at a 30 %
   pool: 39.9 ms per token for `none`, 37.9 for `lens8`, 33.5 for `rt8_lmap`, 35.3 for `f16`.

**Why `f16` lost: its own cost.** With the predictor running but issuing nothing, the added time per token at a
30 % pool was 1.2 ms for `lens8`, 1.5 for `rt8_lmap` and 3.9 for `f16`. All three exceeded the overhead ranges we
registered (0.2-0.4, 0.3-0.6 and 0.5-1.0 ms). Run back through the simulator at the engine's measured costs, `f16`
gains nothing over `rt8_lmap` even when both are charged the same 2.0 ms (0.986 / 0.999 / 1.007, computed,
exploratory): it avoids 2.0-3.9 more misses per token, but issues 9.5-13.1 more prefetches. The
simulator's earlier +1.2-1.6 % for `f16` came from charges set too low.

**What we changed our mind about.** We expected a more accurate predictor to win. On this device the predictor's
compute sits on the critical path of a step that is already short, and a few milliseconds of prediction cost more
than the misses it removes. Judge predictors in the engine, not by recall or by the simulator.

## A side result: the early-decode dip

Learned retention (keeping experts by a learned score instead of recency) loses in the first part of a decode and
wins later. In the simulator on development prompts, the per-token gain under `f16` turns positive after 215, 490
and 586 tokens at pools of 20, 30 and 40 %; under `lens8` after 164, 219 and 274 (replicated on a second prompt set,
exploratory). Two follow-ups:

- Starting retention late, from the pool LRU built, nearly removes the dip (dip ratio 0.002-0.12 of the cold start),
  and the saving at the 1,537-token cap was the same or larger. This is a reading of registered runs, not a
  registered prediction: a hypothesis.
- Routing shifts at the boundary between prompt and generation: the experts used in the first decode tokens differ
  more from the prompt's last tokens than tokens within the decode do (ratio 1.19 on two prompt sets, registered,
  SUPPORTED). That the size of this shift predicts an item's dip was registered for one cell and **REFUTED** there
  (rho +0.004). It held in other cells we looked at afterwards (rho +0.37 to +0.53); only one survives a multiple-
  comparison correction. A hypothesis for a new registered test.

## Release scope

The predictor's data files are not distributed in v0.0.1. The release's public default is `--predictor none`, and
its benchmarks measure that. The server also accepts `--predictor rt8_lmap`, which needs files you cannot download
yet. `lens8` and `f16` exist in the engine code but are not exposed as server options in this release.

## Limitations

- Development prompts only, written by us, agent-style; the learned predictors were fitted on part of them. The
  held-out confirmation is registered and has not run.
- One device. The ranking depends on the SSD's latency and on the GPU's time per step; a faster SSD or a slower GPU
  changes it.
- Decodes ran to at most 1,537 tokens. Long decodes favour learned retention (the dip is paid once).

## Next questions

- Can `rt8_lmap`'s data files be made small and general enough to distribute (they are per model)?
- Cheaper predictor kernels: at 1.5 ms per token, `rt8_lmap`'s own cost is about a third of what it saves.
- Late-start retention, on prompts not yet seen.

## Reproduction

The engine-side predictors are in [fastq4/offload2.py](../../fastq4/offload2.py); the server selects `none` or
`rt8_lmap` with `--predictor`. The comparison's harness, prompts and raw data are in our working repository and not
yet public.
