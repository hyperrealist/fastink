# Long context: 512k tokens of BF16 K/V on a 32 GB Mac

**Question.** Qwen4-35B-A3B can attend over 524,288 tokens. Can a 32 GB laptop hold that much context at full BF16
K/V precision, next to the model, with no swap and no cache spilled to the SSD, and still produce the reference's
numbers?

**Verdict, fitting: SUPPORTED on one run per depth.** The release's 128k and 512k runs finished without swap
(below). One run per depth is a demonstration, not a distribution of outcomes. **Verdict, the reference's numbers:
not tested at these depths on the release.** The release's exactness test stops at 32k (see
[exactness](../exactness/README.md)); token equality to 216k was measured on earlier commits only.

## The budget

Everything has to fit in what macOS will keep in memory: in practice about 26.5 GB for the process before the
system starts to swap (estimate: one run reached a 27.45 GB footprint and swapped 0.14 GB). What competes for it:

| Item | Size | Kind |
|---|---|---|
| Routed experts, all 10,240 (40 layers x 256) | 18.1 GB | computed (1,769,472 B each) |
| Everything else in the model and engine buffers | about 2.4 GB | computed from measured totals |
| K/V for the 10 sparse-attention layers, BF16 | 20,480 B per token: 10.7 GB at 522k | measured |
| Sparse-attention indexer keys | 640 B per token: 0.33 GB at 522k | measured |
| MLX's buffer cache | 1.5-2.2 GB uncapped; capped at 512 MiB in the release | measured |
| Prefill's per-chunk working memory | 0.8-1.3 GB | measured |

Only 10 of the 40 layers keep K/V (sparse attention: every key is stored, a selected subset is attended per token).
The other 30 use linear attention with a fixed-size state (0.064 GB in all), which is why 512k is possible at all.
The model also has a 12.8 GB n-gram embedding table. It stays on the SSD and is read row by row as tokens need it;
the engine only reads it.

At 512k the experts no longer fit next to the K/V. In the release run the planner kept 54 % of them (9.7 GB) in a
pool and read the rest from the SSD on demand ([expert caching](../expert-caching/README.md)).

## The planner

Before each request, the server reads the memory macOS reports as available and picks a gear:

- **R:** all experts resident plus the MTP head, if the request fits with a 1.5 GiB reserve. In the release run this
  held up to 131k.
- **O(k):** a pool of 512·k − 128 expert records, the largest k that fits. The smallest pool allowed is k = 6 (30 %);
  below that, other conversations' caches are dropped, and then the request is refused with HTTP 400 ("prompt is
  too long"), which agent clients answer by compacting. Nothing is ever swapped or spilled to disk on purpose.

Moving from O back to R needs a restart. The design notes, including what we got wrong on the way, are in
[ELASTIC.md](../ELASTIC.md).

## What we got wrong, and fixed

- **A constant 0.62 GB nobody had placed.** It was the pool's one-layer prefill buffer (0.45 GB), staging, and
  smaller pieces. Found by walking the allocations at 4k (measured).
- **Host memory that grew 2.75 KB per token.** A copy of the indexer keys kept on the CPU side, about 2.6 KB per
  token: 1.4 GB at 522k. Dropped (exactness checked first).
- **MLX's buffer cache** held 1.5-1.9 GB during long prefill. Capping it at 512 MiB saved 0.69 GB of footprint at
  1.001x prefill time (measured, 4 runs in ABBA order).
- **The indexer's lazy appends** (see [exactness](../exactness/README.md)): +5.45 GB at the first sparse step, fixed.

## Results on the release candidate (measured, 2026-12-17)

| Prompt | Gear | Time to first token | Decode | Peak footprint | SSD read / written | Swap |
|---|---|---|---|---|---|---|
| 130,997 tokens | R + MTP | 247.6 s (529 tok/s) | 62.9 tok/s over 474 tokens | 26.2 GB | 13.3 GB / 53 KB | none |
| 522,225 tokens | O, k = 11 (54 % pool) | 1,387.6 s (376 tok/s) | 44.5 tok/s over 513 tokens | 26.3 GB | 3.79 TB / 2.7 MB | none |

Both prompts hide one passphrase sentence at 37 % of a long public document (mlx-vlm's source code) and ask for it on
the reply's first line, then for an overview of the code. The 128k reply gave the passphrase on its first line and
then a structured overview; so did the 512k reply. This is a single retrieval check, not a recall benchmark.

Two things in the 512k run need a caveat. Decode beat its prediction (22-30 tok/s, from earlier runs that continued
source code) by a wide margin, untested; decode speed in the pool gear depends on the text. And the least available
memory fell to 1.35 GiB, below the planner's 1.5 GiB reserve, without swapping. The process wrote 53 KB (128k) and
2.7 MB (512k) during the requests; the engine writes no K/V or cache file, and these bytes are not traced.

## Things we do not understand yet

- **216k decoded slower than 200k** (41.3 against 53-56 tok/s, once). A memory-limit explanation was registered and
  refuted. Open.
- **Power, not bandwidth, sets the long-run pace.** Under sustained load the machine settles near 59.5 W
  whole-machine power and the GPU clock drops, so decode speed is power divided by energy per token (confirmed).
  How this interacts with long prefills has not been measured.
- **After the GPU idles, macOS unwires the model's memory;** the next prompt pays 0.44-0.45 s to wire it again
  (confirmed). The server keeps the GPU ticking to avoid it.

## Limitations

- One machine, one run per depth, one kind of document (source code).
- Prefill at 522k took 23 minutes; that is usable for a one-off long document, not for interactive agents at
  that depth.
- The release does not test exactness above 32k (see [exactness](../exactness/README.md)).

## Reproduction

`bench/2026-12-17-rel-v001/longctx.py` builds the same prompt from the pinned mlx-vlm 0.8.3 and records everything
above: [bench/2026-12-17-rel-v001](../../bench/2026-12-17-rel-v001/README.md).
