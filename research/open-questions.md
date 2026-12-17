# Open questions

Things we do not know, and ideas we have not tried. Some are cheap to test; some need more compute than one laptop.
If one interests you, open an issue; we would rather compare notes than duplicate work.

## Unexplained results

- **Why did 216k decode at 41.3 tok/s when 200k ran at 53-56?** Seen once. The memory-limit explanation we
  registered was refuted. ([ANOMALIES.md](ANOMALIES.md) X8)
- **Why do some BF16 matmuls change their bits with the number of rows?** The stock router (rows x 2,048 -> 256)
  gives different logits for the same rows in a batch of 8,192 than in a batch of 2,048. A dense matmul on one
  narrow, deep shape (8,192 -> 256) matches the quantized kernel at 512 rows but not at 2,048. Our guess for both:
  MLX picks a different reduction split at those sizes. We have not read the dispatch code to confirm.
  ([prefill](prefill/README.md))
- **Why does learned expert retention lose in the first few hundred decode tokens?** A late start from the LRU pool
  nearly removes the loss in the simulator, but our first explanation (missing history) was contradicted by a
  consistency check. ([routing prediction](routing-prediction/README.md))

## Questions we plan to test

- **Do the learned predictors hold on prompts they have never seen?** A registered confirmation on held-out prompts,
  at natural context, is scheduled after this release.
- **Two exact prefill speed-ups, in the engine:** dense projections from a BF16 scratch (about 7 % estimated) and a
  larger MoE batch with per-2,048 routing (about 4.7 % estimated). Both need whole-prompt exactness tests.
- **Exactness above 32k.** The layer-by-layer reference driver can reach 522k in about 19 GB (computed); the runs at
  131k-522k are planned.
- **Exactness of the MTP head and the expert pool on the release commit**, with the same log-probability hashes.
- **Agent sessions as the workload.** Long sessions with compaction, measured from real use rather than prompts we
  wrote.

## Ideas not tried yet

- **Lossless K/V compression.** BF16 K/V values have skewed exponents. Splitting exponent and mantissa bytes and
  entropy-coding the exponents could add context at no change in the numbers, if decompression is cheap enough
  inside attention. First step: histograms of real K/V exponents.
- **Read each offloaded expert once per prefill chunk.** Prefill reads about 7.5 MB per token at a 50 % pool; keeping
  records across a chunk could bring it near 4.5 MB (estimate).
- **Distilled low-bit experts as a second tier.** Keep a much smaller approximation of each non-resident expert in
  memory, and use it only to choose what to prefetch, never to compute the output.
- **Fine-tunes as a class.** Many fine-tunes and merges share the base model's architecture and quantization layout.
  A header-only check could say whether the engine's kernels apply as they are, before any weights are read.
- **Names for levels of equivalence.** Exact (bitwise), Equivalent (reordered arithmetic with a proved or measured
  bound), Lossy (quantization and the like). Which level a feature has should be visible where it is switched on.
- **Prompt-cache checkpoints on disk, written once per distinct system prompt,** so a restart does not re-read a
  long system prompt. Restore at 53k took 0.44 s against 86 s of prefill in a first test (2026-12-12).

## Questions that need more than one laptop

- How do these results move on other Apple Silicon (M2-M5, Pro and Ultra, 16-192 GB)? The SSD's latency and the
  power cap set most of our numbers, and both differ by machine.
- Training-side ideas that could change the picture: models that route more predictably, or that are trained to be
  robust to partial expert residency.

## Our own biases

We built this engine and want it to look good. We prefer some directions (n-gram tables, looped models, energy per
token on Apple Silicon) and tend to look for evidence in their favour. If you see a claim here that our data do not
support, please tell us. That is the most useful contribution of all.
