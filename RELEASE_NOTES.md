# fastink v0.0.1 (2026-12-17): engineering preview

The first public release of fastink's Qwen4 engine, and the start of its open research notebook.

## What it is

A text-only inference server for Qwen4-35B-A3B (mlx-community's oQ4e 4-bit MLX conversion) on a 32 GB Apple Silicon
Mac, built on MLX and mlx-vlm 0.8.3 with custom Metal kernels. It speaks the OpenAI chat-completions and Anthropic
messages APIs on localhost.

- Context up to 524,288 tokens with a BF16 K/V cache, no K/V on disk.
- An elastic memory planner: all routed experts resident while they fit; past that, a pool of experts in memory and
  the rest read from the SSD on demand. No K/V or cache is written to disk.
- Built to reproduce stock mlx-vlm's arithmetic bit for bit, and tested for it (below).

## Measured on the release candidate

One MacBook Pro, M1 Max (32-core GPU), 32 GB, macOS 26.7.3, AC power; engine freeze `a14b7b7` plus the launchers;
expert predictor `none`. One run per configuration: preliminary.

- **Exactness at 8,192 and 32,768 tokens:** the full BF16 log-probability vector at each of 256 generated positions
  hashes equal to stock mlx-vlm 0.8.3's (layer-by-layer reference), and 256/256 tokens agree; gear R, plain greedy,
  untemplated prompts. Not tested on this commit: other depths, the pool gear, the MTP path's log-probs, templated
  or sampled decoding.
- **128k demonstration (130,997 tokens):** passphrase retrieved on the first line; time to first token 247.6 s;
  decode 62.9 tok/s; peak footprint 26.2 GB; 13.3 GB read from the SSD, 53 KB written; no swap.
- **512k demonstration (522,225 tokens):** pool gear (54 % of experts in memory); passphrase retrieved on the
  first line; time to first token 1,387.6 s; decode 44.5 tok/s on this reply (text-dependent; an earlier commit ran
  30 tok/s continuing source code); peak footprint 26.3 GB; 3.79 TB read from the SSD, 2.7 MB written; no swap.
- **Smoke test:** the server loads in 7.6 s and answers on both APIs; 79-85 tok/s on short prompts.

Raw data, scripts and the plan written before the runs: `bench/2026-12-17-rel-v001`, `bench/2026-12-16-rel-ref15`.

## Known limitations

- Tested on one machine only. Text only.
- The learned expert predictor's data files are not distributed; the pool gear uses least-recently-used replacement.
- Long context is for one conversation at a time: past about 490k tokens, a request on the second slot makes the
  planner drop the long conversation's cache (output stays exact; the prefill time is lost).
- An identical repeated request can be sent to the idle second slot and prefilled again instead of reusing the
  first slot's cache (same output, lost time).
- On `/v1/chat/completions`, a request without `reasoning_effort` thinks at high effort (the chat template's
  default); `/v1/messages` defaults to no thinking.
- Prefill at depth is slow: 4 minutes at 131k, 23 minutes at 522k.
- The clean-install test (fresh clone, new environment, smoke test with the same replies) reused prepared model files,
  checked against the manifest, rather than rerunning the download and conversion.
- The first request after a fresh install is slow (4.2 s prefill for 50 tokens, 58 tok/s); later requests are not.

## Research notebook

`research/` starts with five reports (expert caching, routing prediction, prefill, exactness, long context), an
open-questions page, and our anomaly register. Negative results included: the most accurate expert predictor lost
to a cheaper one in the engine; BF16 routed experts were slower at every batch size; a faster attention kernel made
the engine slower under the machine's power cap; batch size turned out to change the router's arithmetic.

## Deferred

Predictor data files (after held-out confirmation), faster exact prefill, disk checkpoints for long system prompts,
agent-client optimizations, other Macs, comparisons with other engines at their best settings, vision.
