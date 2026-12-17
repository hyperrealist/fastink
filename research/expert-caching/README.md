# Expert caching: trading resident experts for context

**Question.** Qwen4-35B-A3B has 40 layers of 256 routed experts, 8 used per token per layer. In 4-bit form the routed
experts are 18.1 GB of a 32 GB machine. At long context the BF16 K/V cache needs that memory too. How far can context
go if only part of the experts stays in memory and the rest are read from the SSD when routed, and what does each
miss cost?

## What we did

The engine keeps a pool of C expert records (1,769,472 bytes each) in memory, laid out so that one expert is one
contiguous read. A routed expert that is not in the pool is read with `pread` by a small thread pool while the GPU
waits at a gate inside the step. The pool's replacement policy is least recently used (`none` in the tables: no
prediction). [fastq4/offload2.py](../../fastq4/offload2.py) has the mechanism; the planner that sizes C for each
request is described in [ELASTIC.md](../ELASTIC.md).

The line ran in stages from 2026-12-08, each registered before its run: a simulator on recorded routing traces, then
the engine at short context, then at 160k-288k, then the v0.0.1 release path.

## Results

**Exactness (measured).** Offloading changes where bytes come from, not which arithmetic runs. In every stage
of the earlier experiments (not the release's own 512k run, which has no reference) the offloaded engine's tokens
equaled the resident engine's: in the 160k-216k stage the logprob hashes did too, and in the E-series runs it was
855 of 855 (against a capture recorded on the resident engine) and 49 of 49 runs. This is token equality to the
resident engine on those prompts; the release's own exactness test covers the resident gear only (see [exactness](../exactness/README.md)).

**Range per memory (estimate, computed from the planner's measured memory terms).** Each 10 % of routed experts moved
out frees about 1.8 GB, which holds about 80k tokens of BF16 K/V and indexer keys (21,120 bytes per token). At a 30 %
pool the computed range is about 719k tokens; the release caps context at 524,288.

**Cost of a smaller pool (measured).**

| Setting | Decode | Source |
|---|---|---|
| All resident, 8k context, plain decoding | 13.89 ms per token | E0, 7 development prompts |
| 30 % pool, LRU (`none`) | 37.89 ms per token | same |
| 30 % pool, oracle prefetch (the next token's true experts, read ahead) | 23.85 ms per token | same |
| 80 % pool at 8k (an early version) | 7.2 % slower than resident, 1.72 loads per token | Stage 1.1 |

Oracle prefetch closes 58.5 % of the gap between LRU and resident (computed). Even perfect knowledge of the future
leaves 10 ms per token behind resident at a 30 % pool on this SSD. That is the ceiling for any predictor here.

**Release 512k demonstration (measured, 2026-12-17, one run).** At 522,225 prompt tokens the planner chose a pool of
5,504 records (54 %, 9.7 GB) with LRU replacement. Prefill read 3.79 TB from the SSD, about 7.3 MB per prompt token,
in line with the 7.5 MB measured earlier at a 50 % pool. Decode ran 44.5 tok/s (22.5 ms per token) over a 513-token
English reply: 7.2 misses per token (about 2.3 % of the 320 expert uses per token), 4.7 ms per token stalled on
reads. We had predicted 22-30 tok/s from earlier runs that continued source code at a 49 % pool with the learned
`rt8_lmap` predictor (30 tok/s); the gap is untested, and our guess is
that the text sets the miss rate. ([bench/2026-12-17-rel-v001](../../bench/2026-12-17-rel-v001/README.md))

## What did not work

- **Routing structure for an online prefetcher (exploratory, REFUTED as a large win).** On recorded routing, Belady's
  optimal replacement needs 0.41-0.72 times LRU's misses (from 50 % down to 6 % resident), so replacement has some
  room. But an online prefetcher built from the routing history removed only 6-17 % of LRU's stalls, at 1.2-1.9
  times the reads. We found no phases in the routing; its periodicity came from recurring tokens. In the simulator,
  more lookahead bought little: which experts matters more than when, and on this device prefetch is limited by
  precision (wasted reads cost bandwidth) more than by recall.
- **Splitting one read into parallel pieces (REFUTED, measured).** A lone 1.77 MB read takes 0.72 ms. We predicted
  that four parallel quarter-reads would cut that by at least 25 %. They cut it by 5.8 % on an idle SSD and made it
  2.0 % slower with one other read in flight (both repeats agree). A quarter of a record takes about as long as the
  whole one: the read is latency-bound, not transfer-bound. The only way to shorten a wait is to issue the read
  earlier, which is prediction.
- **The simulator's absolute times (measured against it).** The simulator's misses matched the engine's read for read,
  and its ratios (LRU over oracle 1.613 simulated, 1.578 measured) transferred. Its absolute times did not: the
  engine ran 12-14 % slower than simulated. Decisions moved from the simulator to the engine.

## Interpretation

Offloading is what makes 512k possible on this machine, and it costs speed in proportion to the misses. On a 32 GB
Mac, context length and decode speed trade against each other through one number, the pool size, and the planner
picks it per request from the memory actually free. What is left to win at a given pool size is prediction
([routing prediction](../routing-prediction/README.md)), bounded above by the oracle.

## Limitations

- One machine, one SSD. The latency of a 1.77 MB read sets most of these numbers. Other Macs' SSDs differ.
- The E0 and Stage 1.1 numbers come from earlier engine versions on development prompts, not from the release
  candidate.
- Natural-context decode on short prompts dominates the comparisons; at 512k the miss pattern may differ.

## Next questions

- How does the miss rate depend on depth and on the text? At a 50 % pool, decode at 163k took 31 ms per token, 12-13
  ms of it stalled on reads, against 21.5 ms on a 10k-token prompt at the same pool (measured, one prompt each).
- Prefill pays for misses too: at 128k, 573 tok/s all resident against 481 at a 50 % pool (measured, 2026-12-16,
  earlier commit). That pool reads about 7.5 MB per prompt token. Keeping each record through a 2,048-token chunk
  would bring it near 4.5 MB (estimate). Is that enough to close most of the gap?

## Reproduction

The release's long-context run uses the pool gear when memory requires it:
[bench/2026-12-17-rel-v001](../../bench/2026-12-17-rel-v001/README.md) (`longctx.py --tokens 522240`). The pool's
counters (hits, misses, reads, read and stall time) are in that run's last row.
