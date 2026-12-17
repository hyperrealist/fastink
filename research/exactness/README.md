# Exactness: what it means here, how it is tested, and what broke it

**Question.** fastink's Qwen4 engine aims to compute the same numbers as stock mlx-vlm 0.8.3, bit for bit, while
being faster and reaching longer context. What exactly is claimed, on what evidence, and where did it fail?

## Why bitwise

Two results made us keep the claim bitwise instead of "close enough".

- **Ties happen.** In the release's own exactness test the reference's top two log-probabilities are exactly equal
  at 8 of the 512 generated positions: 2 in the 8k run (positions 181 and 202) and 6 in the 32k run (21, 51, 64, 67,
  85 and 163). At a tie, which token wins is decided by the last
  bit of the arithmetic. A tolerance-based comparison says nothing about those positions.
- **Tiny changes are not small.** Moving 1 % of the K/V cache's elements by one BF16 ulp, at random, changes the
  next-token distribution about as much as quantizing the whole cache to 8 bits: mean KL 0.0093 against 0.0095 at
  8k, 6 prompts (measured, registered, SUPPORTED). Over a 100-fold range of perturbation size there was no
  measurable dose response. So "it only differs in the last bit" is not a reason to call two engines equivalent,
  and KL alone cannot rank formats below that floor.

## Levels of equality

We distinguish four, from weakest to strongest:

1. **Same generated tokens** (greedy).
2. **Same log-probabilities:** a hash of the whole BF16 log-probability vector at each generated position
   (`h16`) is equal.
3. **Same logits.** Not tested directly in the release; equal log-probabilities at every position make a logit
   difference very unlikely but do not prove its absence.
4. **Same intermediate tensors.** Tested bitwise for single kernels and blocks in micro-tests (for example the MoE
   block in [prefill](../prefill/README.md)), not end to end.

## The v0.0.1 claim (measured, 2026-12-16/17)

**Reference.** Stock mlx-vlm 0.8.3's own modules, run one layer at a time with teacher forcing (`ref_driver.py`),
because stock `generate` runs out of memory past about 32k on this Mac. Before it was used, the driver was compared
with stock `stream_generate` at 8k and 32k: log-probability hashes 256/256 and tokens 256/256 equal at both depths.

**Engine.** The release candidate's engine, in-process (not through the server: no HTTP, chat template or
tokenizer rendering, and the MTP head off, where the server's fresh greedy requests use it): elastic planner, gear R (all experts
resident; at these depths the planner always picks it), plain greedy decoding, with a hook that hashes each step's
log-probabilities.

**Prompts.** Prefixes of 8,192 and 32,768 tokens of one public text (mlx-vlm's own source files), without a chat
template; 256 generated tokens each.

**Result.** Log-probability hashes equal at 256 of 256 positions, and tokens 256 of 256, at both depths. All 8 tie
positions were resolved identically (the comparison script reports only the first tie per run; the 8 were counted
from the raw reference rows, after a reviewer found the first count of 2 was wrong). Verdict: **SUPPORTED** for these two prompts.

**Not covered by the release test:**

- the multi-token-prediction head (MTP), which the server uses by default in gear R;
- the expert pool gear (partial residency);
- depths above 32,768;
- chat-templated prompts, sampling with temperature above 0, and the second slot.

Earlier engine versions were tested on some of these; see below. Those results are historical: they were measured on
different commits, and we do not carry them over to v0.0.1 as release evidence.

## Earlier evidence (historical, earlier engine commits)

- **MTP.** The exact verify step computes each draft row as plain decoding would: per-row attention, a two-row
  quantized matmul whose rows are bitwise equal to one-row calls, and a per-row router. With it, MTP output equalled
  plain decoding's in 54 of 54 runs (code and prose prompts, 2026-12-09).
- **Expert pool.** At 160k, 200k and 216k, six offloaded runs equalled the resident engine's 256 tokens and 128
  log-probability hashes each (2026-12-09). In the predictor comparison, all 855 offloaded runs equalled a reference capture
  recorded on the resident engine, in token ids (2026-12-15).
- **Depth.** Reference runs above 32k (131k to 522k) were planned with the same driver and deferred, not dropped.

## Failures and their diagnoses

| When | What failed | Cause | Status |
|---|---|---|---|
| 2026-12-13 | Decode stopped (gate time-outs, or a Metal out-of-memory) at the first sparse-attention step, 2,052 keys in, when the prompt had ended below that | Stock's one-token steps append to the sparse-attention indexer lazily and nothing evaluates them until the first sparse step; our decode loop turns off stock's every-50-token evaluation, so every append since the prompt came due at once (+5.45 GB) | Fixed (`fastq4/idxtie.py`, in the default stack): each step's output depends on its own appends. Exact by construction (same ops, evaluated earlier); bit-equal in model-free checks; engine cost within noise |
| 2026-12-17 | The release exactness test's first engine runs stopped after 3 tokens with the engine's own error "gate timed out ... its rows were wrong" | The test's hook, not the engine: it forced each step's log-probabilities to the CPU while that step's GPU gate waited for an n-gram row the CPU publishes only after the hook returns | Fixed in the test harness (hash one step later). The release path has no hook. The engine's gate check caught the wrong row and refused to continue, as designed |
| 2026-12-17 | A batched MoE block at 8,192 rows differed from four 2,048-row calls | The router's BF16 matmul result depends on M, the number of rows | Not in the engine; found before adoption. Exact variant: route per 2,048 rows |
| 2026-12-10 | A fused kernel for the hyper-connection mixing step was exact but 1.5x slower | Not a correctness failure: a reminder that exact is necessary, not sufficient | Rejected |

## What is not exact, and is not claimed

- The engine for Inkling (the older model in this repository) is fast but not bit-exact against its reference.
- Quantized K/V caches are lossy. Only the BF16 cache is in v0.0.1.
- Sampling at temperature above 0: the release makes no claim about equality of sampled tokens.

## Reproduction

[bench/2026-12-16-rel-ref15](../../bench/2026-12-16-rel-ref15/README.md) has the reference driver, the engine-side
hook, the comparison script and the raw hash files (`raw/a2`, `raw/bc2`). Each run needs one model process at a
time; the 32k reference takes about 2 minutes, the engine run less.
