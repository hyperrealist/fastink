# Prefill: where long-prompt time goes, and what stays exact

**Question.** Reading a long prompt is the slow part of long-context use on this machine: 247.6 s for 131k tokens
in the release's 128k run (measured), against about 8 s to write 474 tokens of reply. Agent clients re-send long
prompts often, so prefill sets how usable the engine is. Which speed-ups exist, and which of them leave every output
bit unchanged?

Prefill runs in chunks of 2,048 tokens. "Exact" below means bitwise equal outputs from the changed unit, at the
sizes tested, unless a whole-prompt engine test is named.

## The time map (measured, 2026-12-12)

One 2,048-token chunk at 32k depth took 3.60 s (mean of 28 chunks, two runs). By unit:

| Unit | Share of the chunk | Achieved rate |
|---|---|---|
| Routed experts (4-bit) | 26.7 % | 4.28 TFLOP/s |
| 8-bit dense projections (linear attention, attention, shared expert, mixing) | about 30 % | 3.9-6.7 TFLOP/s |
| Sparse-attention kernel | 19.6 % | 0.98 TFLOP/s |

The GPU's measured matrix peak is 9.35 TFLOP/s (float accumulators, 1,296 MHz). The attention kernel was the
furthest below it, so it went first.

## What was tried

| Idea | Verdict | Result |
|---|---|---|
| Split the sparse-attention kernel's work across more threadgroups | SUPPORTED, shipped | exact on whole prompts; kernel alone 1.39x at 30k, 1.44x at 120k; engine prefill 1.050x at 32k, 1.053x at 98k; +0.21 GB peak (measured) |
| A second attention kernel ("PK"), faster in isolation at 120k (1.082x) | REFUTED in the engine, removed | exact, but the engine got 1-2 % slower: see the power cap below |
| BF16 copies of routed experts, to use faster matrix paths | REFUTED | no crossover: dequantizing costs 1.22-1.95x the 4-bit kernel at every batch size up to 512 rows; even free BF16 weights were 8-23 % slower from 64 rows up (bandwidth, not arithmetic, binds) |
| Dequantize 8-bit dense weights once into a BF16 scratch, then multiply densely | prediction "bitwise equal on all 9 weights" REFUTED by one weight; speed SUPPORTED; deferred | 24-26 % faster on the dense set; 8 of 9 weights bitwise equal; one narrow, deep shape (256 x 8,192) differs at 2,048 rows (209-237 of 524,288 elements) but not at 512. Estimated about 7 % of prefill (computed from the time map, not measured in the engine) |
| Run the MoE block on 8,192 rows instead of 2,048 | stock version not exact; per-2,048 routing exact; deferred | see below |

### Batch size changes the router's arithmetic

The most useful finding of the day was a correctness one. Running the stock MoE block on 8,192 rows instead of four
calls of 2,048 is 14 % faster, but it is **not** bitwise equal: 24 of 24 checks failed. A part-by-part diagnosis put
the whole difference in the router gate, a BF16 `nn.Linear` with M = the number of rows. Its logits differ in 163-213
of 8,192 x 256 elements (largest 0.03-0.06), which flips 0-7 of the top-8 expert choices per 8,192 rows. Everything
downstream is equal wherever the chosen experts are equal.

So the matrix multiply's result depends on how many rows are in the batch: the library picks a different reduction
for a different M. Computing the routing per 2,048-row slice and the rest at 8,192 rows was bitwise equal in 24 of
24 checks and 32 of 32 repeat calls. It kept 97 % of the speed-up (13.97 % of the block's time, 13.76 % of its
whole-machine energy) at the same peak memory as four 2,048-row calls (0.45 GB above the base). Estimated at 4.7 % of
a 32k chunk. This is exactness of the
block alone. The engine has not been tested with it.

The general lesson: **batch size is part of the arithmetic.** A change that only regroups work can change the
results, and it has to be checked bitwise, at the sizes the engine will use.

### The power cap judges kernels

Under sustained load this machine settles at about 59.5 W whole-machine power (SMC `PSTR`, not wall power) and the
GPU clock falls to hold it. A kernel that does the same work faster but draws more power can lower the clock enough
to slow the whole engine. That is what happened to the PK kernel (confirmed by a registered test). Benchmarks that
alternate arms in short rounds hide this, because each arm runs cool. We now judge kernels in long blocks, by
whole-machine joules per call next to time.

## Limitations

- The isolated kernel results are one run each, on recorded activations from our prompts, at 2,048-row chunks.
- The 7 % and 4.7 % prefill estimates are computed from a 32k time map. At 512k, attention dominates more and their
  share should fall (not measured).

## Next questions

- Both deferred items (dense scratch, per-slice routing) need an engine A/B with a whole-prompt exactness test.
- An exact attention kernel that reaches more of the matrix peak without raising power.
- Why prefill rate falls with depth, measured per unit at 128k and 512k.

## Reproduction

The shipped attention kernel is [fastq4/qsa3.py](../../fastq4/qsa3.py). The micro-benchmarks above live in our
working repository (`bench/2026-12-12-q4-pfmap`, `-qsa3`, `-qsapk`, `bench/2026-12-17-q4-dqscratch`, `-moebatch`)
and are not yet public.
