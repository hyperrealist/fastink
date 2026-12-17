# Research notebook

fastink is an ongoing investigation into how much intelligence we can fit into consumer hardware. The engine is one
outcome of that investigation. The experiments, including the ones that went nowhere, are another.

This folder is the second outcome, curated for readers. It started on release day (2026-12-17) with a few reports;
more will follow. Every report sticks to one question and keeps the negative results.

## How to read it

Each report follows the same outline where it can: question, hypothesis, method, measurements, results,
interpretation, limitations, next questions, reproduction.

**Verdicts** are scoped to the hypothesis as it was written before the run, and to the evidence:

- **SUPPORTED:** a prediction registered before the run held.
- **REFUTED:** a prediction registered before the run failed. Most of what we learned is here.
- **INCONCLUSIVE:** the run could not tell (noise, a confound, or too few items).
- **ONGOING:** not finished, or the confirmation on held-out data has not run.

**Kinds of evidence** are named next to each number: *measured* (on the machine), *computed* (from logged
measurements), *simulated* (a replay or model of the engine, not the engine), *estimate* (ours), *reported by
others*. "Exploratory" means seen by looking at data after the fact. It is a hypothesis until a registered run on new
data confirms it.

**Machine.** Unless a report says otherwise: one MacBook Pro (MacBookPro18,4), M1 Max with a 32-core GPU, 32 GB, macOS 26.7.3, on AC power.
Model: Qwen4-35B-A3B, mlx-community's oQ4e 4-bit conversion. One run per configuration is common. Each report says
how many runs there were and which were not used.

**Provenance.** Each experiment has a folder `bench/<date>-<name>/` in our working repository with its plan
(committed before the run), raw data, scripts and results. The v0.0.1 release's own runs are published now
([bench/2026-12-17-rel-v001](../bench/2026-12-17-rel-v001/README.md),
[bench/2026-12-16-rel-ref15](../bench/2026-12-16-rel-ref15/README.md)). The other folders cited here, and the commit
hashes, are not public yet; we will publish them over time. Until then, treat those numbers as reported by us, not
as independently checkable. Methods for all of it: [METHOD.md](../METHOD.md).

## Reports

| Topic | Question | Verdicts |
|---|---|---|
| [Expert caching](expert-caching/README.md) | How far can a 32 GB Mac stretch context by keeping only part of a MoE's experts in memory, and what does a miss cost? | offloading SUPPORTED as a range lever; online prefetch from routing structure REFUTED as a large win; read-splitting REFUTED |
| [Routing prediction](routing-prediction/README.md) | Can a predictor of which experts come next pay for itself on this device? | learned predictors beat the training-free baseline on development prompts; the most accurate one loses to a cheaper one (overhead); held-out confirmation ONGOING |
| [Prefill](prefill/README.md) | Where does long-prompt prefill time go, and which speed-ups keep the arithmetic bit-identical? | BF16 routed experts REFUTED; BF16 scratch for dense projections: bitwise equality on all 9 weights REFUTED (8 of 9), engine test pending; larger MoE batches exact only with per-chunk routing |
| [Exactness](exactness/README.md) | What does "exact" mean here, how is it tested, and what broke it? | release claim SUPPORTED at 8k and 32k; three failures and their diagnoses |
| [Long context](long-context/README.md) | Can 512k tokens of BF16 K/V fit next to the model on 32 GB without swap? | SUPPORTED on one run per depth; where the memory goes, and what we got wrong |
| [Open questions](open-questions.md) | What we do not know yet, including ideas we have not tried | |

## Registers

Two working documents are published as they are kept, with small edits for privacy:

- [ANOMALIES.md](ANOMALIES.md): process errors, unexplained results and known bugs, including our own mistakes.
  Entries are closed with a note, never deleted.
- [ELASTIC.md](ELASTIC.md): the design notes behind the memory planner (2026-12-16), including the parts that turned
  out wrong.

## Not here, and why

- Held-out prompt sets and their contents: they are kept for confirmations that have not run. One of them (ho2) was
  read once for routing traces on 2026-12-12, so it counts as held-out for candidates only (anomaly register, X1).
- Raw session telemetry from real use: it holds private conversations.
- Notes on other people's engines that were shared with us privately.
