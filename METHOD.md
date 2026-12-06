# Method

A number in this project is worth something only if it holds up when someone else checks it. Three things
pull our conclusions one way: we built fastink and want it to win; we like some research directions more
than others; and the assistant that does much of the work tends to agree with its user. This file is how we
push back. The goal is to follow the evidence wherever it goes, including to "this doesn't work" and "the
other engine is better".

## Before a run

- Write the question, the hypothesis and a prediction with a number ("dynamic K makes agent turns at least
  5% faster"), and the result that would show it wrong.
- Write the plan: arms, workload, metric, number of runs, how the result is computed, and which runs may be
  dropped and why (a crash, swap, throttling). Put it in the run's README (`bench/<date>-<name>/README.md`)
  and commit or date it before the run starts. Changing the plan mid-run is allowed, but say so: the run
  becomes exploratory.
- Know the noise. Run the same arm twice (an A/A run) or use earlier repeats; a difference smaller than that
  spread is no difference.
- Before starting a line of work, write what result would make us stop, and stop when it comes.

## Baselines and conditions

- Compare against the strongest fair version of the other side: the other engine at its best settings for
  this machine (its own speculative decoding, flash attention, batch sizes), the same model, quantization,
  prompts and context. If it didn't run at its best, say so next to the number.
- Same conditions for every arm: one model process at a time, arms in order and then reversed, pauses
  against heat, on AC power, same macOS and memory headroom.

## After a run

- Report every run, including crashes, nulls and results against us. "Runs not used" says which and why.
- Check a good surprise as hard as a bad one. A result that favors fastink gets the same hunt for bugs as one
  that doesn't.
- Something found by looking at the data is a hypothesis, not a result. Confirm it on a new run or on
  prompts it wasn't found on.
- Keep a held-out workload that is never used for tuning, only for final checks. Real use (`--telemetry`)
  outranks prompts we wrote.
- When several arms or settings were tried and one is reported, say how many were tried.

## Claims

- Every number in README.md, HARDWARE.md and the report points to raw data under `bench/` and the script
  that computes it.
- Each claim gives its scope (machine, model, workload, date) and the kind of evidence behind it:
  - measured here (raw data in `bench/`);
  - computed from our logs;
  - reported by others: peer-reviewed, preprint, vendor, or community;
  - our estimate.
- Words match the evidence: "on these prompts, on this Mac", not "faster".
- Power: give the whole-machine counter (SMC `PSTR`, `sys_w` in telemetry) next to the SoC counters
  (`gpu_w + cpu_w + dram_w`). During decode the whole-machine figure is 1.5–2.0× the SoC sum
  (`bench/2026-12-06-ablation`, not yet in the public repository). Neither is wall power; say which one a
  number uses.

## Others' work

- Read the primary source and check that it says what we quote. Note who measured, on what, and how.
- Look for replications, failures and critiques, and make the strongest case against an idea we like before
  acting on it.

## Our known biases, and what we do about each

- **We built fastink.** Strong baselines, held-out workloads, raw data and scripts so anyone can rerun.
- **We have favorite directions** (looped models, n-gram tables, Apple Silicon's energy efficiency). For
  each, look for the evidence against it first.
- **The assistant tends to agree with the user and to present results kindly.** It says when it disagrees
  or is unsure. Before a claim is published, a fresh reviewer (a person, or a new session told only to find
  faults) checks it against the data.
- **We wrote the test prompts and tuned on them.** Held-out set and real-use telemetry.

## Record

Rejected ideas stay in HARDWARE.md with their numbers and the reason, as carefully as the ones that worked.
