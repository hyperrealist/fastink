# Hardware-specific decisions (tuned for M1 Max, 32 GB)

fastink was tuned on one machine: **MacBook Pro M1 Max, 32-core GPU, 32 GB unified memory,
~400 GB/s memory bandwidth**, with Claude Code as the main client. This file lists every
choice that depends on that machine, why it was made, and how to re-check it on a different
Mac. When something here changes, update this file in the same commit.

It is the 14-inch model (MacBookPro18,4), which has no High Power Mode (the 16-inch M1 Max does),
so every number here was measured at the default power setting, in a laptop chassis that heats up
and slows down as it warms ("Heat" below).

The other decisions fall into two groups:
- **Portable across Macs:** prefix cache design, the Anthropic API shim, the effort cap.
- **Model-specific (Inkling 2 Mini):** 48 layer visits, 8 of them global attention, and a
  1024-token sliding window. These change with the model, not the Mac.

## Heat (how much, and how A/B runs deal with it; 2026-12-04)

How much the GPU slows depends on the shape of the load:
- **Continuous GPU work.** An independent review measured a plain decode step going from 14.1 to 20.2 ms
  (+43%, −30% tok/s) after ~13 minutes of back-to-back in-process benches. Shorter bursts cost less:
  after 40–60 s of heavy work a step slowed 8% (16.8 → 18.2 ms at 23.5k), and a step took 15.2 ms
  instead of 14.3 on a warmer GPU.
- **Request-shaped load**, like a session, with 1 s between requests:
  - Over 10 minutes of requests (0.6–3.2k context, up to 1024 tokens each), the plain reference held
    within ±3% for each prompt.
  - The first plain request after a 136 s prefill at 61k ran 8% slower (51.4 against 56.0 tok/s).
  - After 5–8 minutes of back-to-back 1–1.5k-token replies, a plain step at 61k took 20.4 ms against
    17.9 earlier in the hour (+14%).
- **Day to day:** plain decode ran 63–66 tok/s one day and 68–73 the day before.
- Speculation slows more than plain decode when hot, because verify is ALU-bound ("Heat costs
  speculation more than plain decode").
- **Not measured yet: real long sessions.** The request-shaped runs above used small contexts or a
  few minutes of load. Real use includes hour-long Claude Code tasks at 100–160k context that reach
  auto compaction, and the slowing is noticeable there. Nothing in fastink reacts to heat: kernels
  are chosen by context length and rows verified only, and speculation's cost table is fixed. So
  before any heat-dependent choice is made, the server records real use (`--telemetry`, below).

**Recording real use** (`--telemetry DIR`, `fastink/telemetry.py`, 2026-12-04). A separate process
samples once a second, without sudo: GPU clock (residency-weighted over the P-states) and busy share,
GPU/CPU/DRAM power from IOReport, GPU and CPU temperatures, fans and whole-machine power from the
SMC, die temperatures from the IOHID sensors, and macOS thermal and memory pressure. The server adds
one record per request: context, cached tokens, prefill time per chunk, and speculation's time per
verify round at each K. Each reply token is labelled thinking, prose, code (inside ``` fences),
`tool:<name>` (Claude Code's tool names) or struct, with the rounds that produced it, so acceptance can
be compared by kind of text. Each request also records what the prompt ends with (a tool result or a
user message). `tools/telemetry_report.py` joins them. The time per round at a given K and
context depends only on the GPU's speed, which separates heat from how well drafts landed. The
sampler costs ~1.4% of one CPU core and 24 MB.

First readings (one test each, not yet conclusions):
- **A power limit, not a temperature limit.** A sustained fp16 matmul ran at 1296 MHz and ~46 W for
  ~8 s, then held ~1100 MHz at ~34 W. The GPU was at 68 °C when the clock dropped and 78 °C at the
  end; fans stayed at 0 rpm and macOS thermal pressure stayed nominal.
- **Server requests at 7k context:** prefill held 1291–1296 MHz at 33–41 W. Decode read 1030–1260
  MHz while DRAM power rose from ~3 to ~7.7 W, so the GPU may be clocking down for memory-bound work
  rather than heat. The GPU reached 86 °C within ~40 s of load, fans still at 0 rpm.
- **Acceptance by kind of text** (3 requests, 740 tokens): code 7.1 tokens per round (K 6.6), a Bash
  tool call 4.3, prose 2.9, thinking 2.2.

So A/B runs here interleave their arms in time, pause between runs (`tools/spec_bench.py` `PAUSE`), and
run a plain reference among the arms. Through the server, `POST /admin/spec {"draft": false}` gives
that reference. Compare arms only with references taken at the same time. A better-cooled Mac (16-inch,
Studio, mini) may hold higher clocks over long runs: re-measure there rather than scaling these numbers.

## Memory budget (the tightest constraint on 32 GB)

| Setting | Value | Why | On a bigger Mac |
|---|---|---|---|
| Weights | ~16 GB (4-bit) plus ~0.2 GB fp16 copies for prefill | — | — |
| `--wired-gb` | `-1`: the GPU's `max_recommended_working_set_size` (24.96 GiB here) | Unwired, macOS compressed and swapped cold MoE experts. Prefill chunks stalled at random: 6–37 s instead of 3–6 s per 1k tokens (commit 4056041). | Keep `-1`; the limit scales with the Mac automatically. |
| DFlash2 drafter (`--spec-k` > 0) | ~0.75 GB (8-bit weights) + 43 MB per context ring, up to 3 (`DRAFT_RINGS`, "Drafter context per conversation") + 43 MB draft-vocab head ("Draft vocab") | Speculative decoding ("Speculative decoding: the loop"). The cache budget counts it as non-cache memory, so it comes out of the cache. | Keep. |
| `--cache-gb` | 5 | Conversation KV kept in memory. Two ~50k conversations need ~4 GB. | Raise it (e.g. 15–30 GB on 64–128 GB) to keep more conversations resident. |
| `INK_PREFILL_HEADROOM_GB` | 3.75 | Room left inside the working set for one prefill chunk (~2.3–3 GiB peak at 1k tokens) plus margin. The cache budget shrinks to keep weights + cache + headroom under the limit; past it, macOS pages GPU memory and prefill slows 30–60% (commit f5f721a). | Same value is fine. It's per-chunk, not per-machine. |
| `INK_GPU_RESERVE_GB` | 1.0 | Taken off the working set before the cache budget is computed: other apps' GPU memory (WindowServer, terminal, editor: ~0.2–1 GiB) and MLX's buffer pool, which active memory doesn't count. Without it, a 71k conversation ran the GPU out of memory (below). | Keep ~1 GiB; it matters less with more memory. |
| `mx.set_memory_limit` | working set − `INK_GPU_RESERVE_GB` | Before allocating past it, MLX waits for queued work to free buffers, instead of running straight into a GPU out-of-memory error. | Follows the working set. |
| `INK_DECODE_ROOM` | 4096 | Global KV rows reserved for the reply when a request starts. A longer reply grows the buffers in 16k-row steps (`Engine.grow`, one copy per step). Reserving `max_tokens` (Claude Code sends 32000) made a 71k conversation hold a 120k-row buffer: +0.67 GiB. | Could reserve more; growth is cheap either way. |
| `mx.set_cache_limit` | 2 GiB | MLX buffer pool. | Could grow; small gain. |
| `--disk-cache-gb` | 8 | System-prompt checkpoints on SSD. | Raise freely. |
| Global KV format | k8v8 (8-bit K and V) | Halves KV memory and bandwidth vs bf16; accuracy checked (commit 0871466). | Keep. It's still faster at decode, which is bandwidth-bound everywhere. |
| Global KV buffer size | `prefill_attn.kv_cap`: power-of-two buckets up to 16k rows, then 16k steps | 17.25 KiB per row over the 8 global visits, so a step wastes < 276 MiB; few CAP variants of the decode kernels to compile. | Keep. |
| `--max-ctx` | 204800 | Claude Code's 200k window. k8v8 KV for 200k is ~3.3 GB per conversation. | Keep. |

### GPU out of memory at 71k context (2026-12-01)

A Claude Code session stopped with `Insufficient Memory` in the first prefill chunk past 71k
tokens, and every retry failed the same way until the server restarted.
- **First failure: thin margin.** 21.06 GiB active before the chunk (16 GiB weights, the 71k
  conversation in a 120k-row KV buffer, a second 35k conversation), plus the chunk's peak, the
  MLX pool and other apps' GPU memory, against the 24.96 GiB working set. The budget counted
  weights + cache + 3.75 GiB headroom, and nothing for the rest.
- **The retries: memory not freed.** The failed request's Python frames, holding the chunk's
  arrays and the dropped conversation, sat in a reference cycle (exception → traceback → job →
  done callback → exception) until Python's cycle collector ran: the cache budget fell from
  4.78 to 0.05 GiB.

Fixed with `INK_GPU_RESERVE_GB`, `mx.set_memory_limit` and `INK_DECODE_ROOM` (table above),
plus: tracebacks are cleared and memory freed as soon as a request fails, and a prefill that
fails part-way rolls the conversation back to its last checkpoint (verified with a checksum of
the global KV, since a failed GPU copy can leave a buffer garbage) instead of dropping it.
`tools/prefix_cache_test.py` checks this without the model, and `tools/oom_recovery.py` with a real
out-of-memory error (2026-12-02: HTTP 500 in 0.9 s, back to 17.8 GiB active, conversation kept
at its 4031-token checkpoint, later answers token-identical).

## Prefill

| Setting | Value | Why | Re-check with |
|---|---|---|---|
| `--prefill-dtype` | float16 | The M1 GPU has no native bf16 math; fp16 prefill is ~20% faster (KL vs bf16 ~4e-4) (commit 174210a). M2 and later have bf16 support, and M3+ GPUs differ further. | `tools/fp16_prefill.py` |
| `--prefill-chunk` | 1024 | **Limited by memory, not speed.** MoE cost per token is nearly flat beyond 1k (26.8 µs at 1k, 25.0 at 2k, 27.9 at 4k). Whole model, 40k and 70k context: 2k chunks are 2.3–2.7% faster per token but peak at +2.50 GiB against +0.93 GiB (2026-12-02). A 2k chunk ran out of GPU memory under the server's layout (2026-12-01). | `tools/prefill_lookahead.py D 1024,2048 sync` with `ALT=1`; try 2048 on ≥48 GB |
| `INK_PREFILL_LOOKAHEAD_BELOW` | 512 | Chunks under 512 tokens (a small tool result, a reply re-rendered) commit each layer and wait for the one before it, so the GPU never idles while the CPU encodes, and at most two layers' buffers exist. At 16k context: 8 tokens 213 → 124 ms, 128 tokens 574 → 491 ms, 384 tokens 1213 → 1190 ms; peak +0.16 GiB at 128 tokens, +0.80 at 384 (a 1k chunk: +0.93). The same lookahead for 1k chunks too (threshold above 1024): −1.2% per chunk for +0.27 GiB of peak, rejected because memory is the tighter limit on 32 GB. Not waiting at all (`INK_PREFILL_ASYNC_BELOW`, before 2026-12-02) let the CPU encode all 48 layers first: +4.3 GiB at 128 tokens, +7.2 at 212, and an out-of-memory error at 255; a server follow-up peaked at 23.7 GiB (now 18.4). | `tools/prefill_lookahead.py` |
| `MLX_MAX_OPS_PER_BUFFER`, `MLX_MAX_MB_PER_BUFFER` | 100000 (unbounded) | Big command buffers suit decode. Prefill bounds memory by committing after each layer instead. | — |
| `INK_PF_BAND` | 1 | Fused prefill attention kernel (`fastink/band_attn.py`, below) for global (k8v8) and sliding layers. `0` falls back to the MLX-op paths. | `tools/band_attn_test.py bench`, `tools/band_e2e.py` |
| `INK_PF_BAND_MIN` | 32 | Sliding-layer chunks shorter than this use stock mask + SDPA: below ~32 tokens both take ~0.5 ms, and the kernel can't fill the GPU. | `tools/band_attn_test.py bench` |
| `INK_PF_MIN_KEYS`, `INK_PF_BLOCK` | 8192, 2048 | Only for the fallback path (`INK_PF_BAND=0`, or a 4-bit-V cache). Block 4096 measured equal; fp16 math there was 15–30% *slower* than fp32 on M1. | — |
| `INK_PF_OPS` | 1 | Fused kernels for the small per-layer ops (`fastink/prefill_ops.py`, below). `0` uses stock mlx-vlm. | `tools/prefill_ops_test.py bench`, A/B with `INK_PF_OPS=0` |
| `INK_PF_MOE` | 1 | Grouped NVFP4 and MXFP8 expert GEMMs for chunks of more than 8 tokens (`fastink/prefill_moe.py`, below). `0` uses stock `SwitchGLU`. | `tools/prefill_moe_test.py bench`, A/B with `INK_PF_MOE=0` |
| `INK_PF_MOE_SMALL` | 112 | Chunks of at most this many tokens run the prefill MoE with 16-row tiles and 2 fragments per simdgroup instead of 32 × 4 ("Prefill MoE kernel", below): −15 to −26 ms per chunk of 16–100 tokens, no gain from ~128 on. Bit-identical. `0` turns it off. | A/B with `0`; crossover sweep as described below |
| `INK_INCHUNK_SNAPS` | 1 | A prefix-cache checkpoint that falls inside a prefill chunk is taken from that chunk instead of ending the chunk there ("Per-turn prefill", below): −80 to −210 ms on a 110–560-token Claude Code turn. `0` ends a chunk at each checkpoint. | A/B with `0` using `tools/turn_bench.py` |

### Fused prefill attention kernel (`fastink/band_attn.py`)

Global attention is the only prefill cost that grows with context. One Metal kernel now
handles the causal mask, sliding window, relative-position bias band and per-query sink,
reading int8 K/V for global layers. It replaced stock mask + SDPA (sliding) and a blocked
MLX-op path (global). Single-layer times for a 1024-token chunk, on random data:

| Layer | Before | Kernel |
|---|---|---|
| sliding, full window | 7.85 ms | 2.80 ms |
| global, 9k context | 40.0 ms | 16.9 ms |
| global, 40k | 147.5 ms | 73.8 ms |
| global, 128k | 468 ms | 244 ms |

Real model, fp16, 12k tokens in 1k chunks: 3.0–3.35 → 2.75–2.9 s per chunk (−11% overall);
final logits KL < 1e-6, top-1 unchanged. The gain grows with context.

Tuning choices, all measured on the M1 Max's 32-core GPU. **Re-sweep on M3+** (dynamic caching
and a different register file change the trade-offs):
- **Tile: 8 simdgroups × 8 rows, 32-key tiles (`WM=8, BK=32`).** 64-key tiles exceed the 32 KB
  threadgroup-memory limit with int8 staging. 16 simdgroups (512 threads) exceeded the
  register-limited thread cap (448 on the variant tried).
- **Every inner loop fully unrolled** (`clang loop unroll(full)`): 1.4 → 5.5 TFLOP/s.
- **16-byte loads** (`uint4`, int8 → half4 conversion in registers): 5.5 → 7.1 TFLOP/s on far
  tiles. Math-only ceiling is ~7.7; MLX's fused fp16 SDPA reaches 7.6 without int8 input.
- **K bytes through `c4h`** (fp16 magic number, `kern.py` `C4H`; see "Magic-number conversion",
  2026-12-03): bit-identical. Global layer, 1024-token chunk, min of 5: 9k 16.95 → 16.69 ms, 40k
  73.8 → 72.9, 128k 241.1 → 238.6 (−1.1 to −1.5%; ~20 ms per 1k chunk at 128k over the 8 global
  layers). V through `c4h` (then the float scale) gave nothing more. V as `c4h(w) * half(s)` was no
  faster and is not bit-identical.
- **Rejected:** prefetching the next tile into registers (slower, register pressure), 2 rows
  per thread (spills, 3× slower), fp16 softmax probabilities (no gain).
- **GQA rows**: a KV head's 3 query heads share each K/V tile (rows in position × head order).
- **Key split** (`NS_KEYS`=1024): a chunk with too few row blocks to fill the GPU splits its
  keys over threadgroups, then merges. 256 keys per split helped only below ~32 tokens, which
  stock handles anyway.

### Fused small ops (`fastink/prefill_ops.py`, 2026-12-02)

Between attention (~0.8 s) and MoE (~1.5 s), a 1k-token chunk spent ~0.3 s in small ops that
stock mlx-vlm builds from many MLX ops, each a separate pass over fp32 [L, 2304] rows.
Replacing each one with a cheap stand-in gave upper bounds on what fusing could save: message
controllers ~200 ms, attention residual ~120 ms, short convolutions ~85 ms, all three ~284 ms.
Now each is one or two Metal kernels:

- **AttentionResidual** (96 calls): stock stacks all blocks plus the partial into one
  [L, n, 2304] fp32 copy. The kernel reads each state in place: one 256-thread threadgroup per row,
  pass 1 for norms and query dots, then softmax, then pass 2 for the weighted sum.
- **MessageController** (96 calls): one kernel for both rms-norms (writes the [L, 4608] fp16 pair
  for the rank-64 matmul), and one for the tanh gating. Forget and gain share one matmul.
- **ShortConvolution** (176 calls, no padding mask): one elementwise kernel, bit-identical to stock;
  the next conv state is taken from the last rows instead of a concatenated copy.

Server-like 1k chunks at 5–13k depth (`MLX_MAX_*=100000`, alternating base/ops): 2614–2777 ms →
2433–2478 ms, **−170 to −230 ms (~7%)**. Small chunks at 4k depth: 8 tokens 195 → 170 ms,
32 tokens 380 → 350, 128 tokens equal within noise, 384 tokens 1150 → ~1000.

Accuracy: AttentionResidual differs from stock by f32 summation order (≤1.1e-6 relative on real
activations); the controller by ~1.5e-4 (fp16 rounding flips in the pair). Final logits on 3k
tokens of Claude Code traffic, next 40 tokens: KL 5–9e-3 vs stock. That is the model's own noise
floor (see "Judging prefill changes" below).

Lessons that carry over to any Mac:
- **No per-chunk values as `metal_kernel` template arguments.** Each new template value is a new
  Metal compile (40–130 ms per kernel). Chunk length as a template cost ~300 ms on nearly every
  request, since the last chunk's length is always new. The kernels read lengths from `x_shape`.
  Compiled sources are cached by macOS across processes, so only the first run after a source
  change pays the compile.
- One threadgroup per row with 256 threads (9 elements per thread at H=2304), and simd_sum plus a
  threadgroup reduction. Not swept; on a GPU with a different SIMD width or occupancy, check with
  `tools/prefill_ops_test.py bench`.

What was left per 1k chunk after this: MoE ~1.45 s at ~4.25 TFLOP/s (the attention kernel reaches
~7 on the same GPU), attention ~0.8 s, and ~0.1–0.2 s of other ops (DynamicShortConvolution, norms,
router). The MoE part is next.

Rejected (2026-12-03):
- **A fused fp16 `l2_clip`.** mlx-vlm fuses `prepare_attention_heads` only for bf16, so fp16 prefill
  runs `l2_clip` op by op. The ops cost 1–2% of a chunk, not worth another kernel.
- **Fusing prefill's attention projections into one matmul** (as decode does with its concatenated
  q | r | gate | sink | k | v rows): slower in the measured case (5.47 vs 5.10 ms). Prefill's matmuls
  are already compute-bound, so one wider matmul saves no reads.

### Prefill MoE kernel (`fastink/prefill_moe.py`, 2026-12-02)

Stock `SwitchGLU` took 26.2 ms per NVFP4 layer visit at 1024 tokens (8192 routes):
- gate 8.3, up 8.7 and down 8.5 ms in `gather_qmm`;
- 0.9 ms for the SwiGLU;
- ~3 ms for routing, the sort/gather of X, the unsort and the combine.

44 of the 48 visits are NVFP4 (layers 0–19). Layers 20–23 have MXFP8 experts and run through the
same kernel with a different dequant (below, "MXFP8 variant").

The replacement uses two grouped GEMM kernels over the routes sorted by expert:
- **gate+up with the SwiGLU fused in.** X rows are gathered from the token rows, so no gathered
  copy of X is made.
- **down.** Rows are scattered back to route order.

A combine kernel and a tiny kernel for the per-expert tile offsets complete the path.

**Times at 1024 tokens:**

| | Stock | New |
|---|---|---|
| gate+up+act | 17.9 ms (~4.3 TFLOP/s) | 14.0 ms (~6.2) |
| down | 8.5 ms | 7.0 ms (~6.2 TFLOP/s) |
| whole visit, routing included | 26.2 ms | 21.2 ms |

On the real model, server-like 1k chunks at 5–10k depth took 2372–2451 ms → 2131–2189 ms,
**−222 to −341 ms (~9.5%)**. Final logits KL 5.1e-3 against stock (top-1 40/40). The noise floor
in the same run was 8.5e-3.

The kernel layout:
- **Operands.** X is the MMA's left operand: 8 rows × 8 k, staged in threadgroup memory. Weights
  are the right operand, dequantized in registers straight into the simdgroup-matrix fragment
  layout.
- **Thread ownership.** Each thread owns 2 output columns × 1 k-row per 8×8 fragment. The k order
  inside each 64-wide block is permuted so that a thread's 8 nibbles per row and block are one
  uint32 under one e4m3 scale. X is staged with the same permutation.
- **Dequant.** `half(e2m1 · 2^-14) × half(e4m3 · 2^7)` is exact in fp16. The global scale (× 2^7)
  is applied in the epilogue.
- **Prefetch.** The next k-block's weights and X go into registers while the MMAs run. The X
  staging is double-buffered, with one barrier per k-block.
- **SwiGLU epilogue.** One `fast::exp` serves both the gate's tanh (cap 4) and its sigmoid
  (exp(−g/2)² = exp(−g)). Near 0, tanh is a short series instead. This matches stock's fp16 output
  on 99.99% of inputs, otherwise 1 ulp.

M1 Max choices. **Re-sweep on another GPU** by editing `BM`/`WN` at the top of the file and `NF`
per format in `FMT`, then running `tools/prefill_moe_test.py bench`. The ablation timings below come from synthetic weights
and balanced routes, in ms for gate+up / down at 1024 tokens:
- **Tile: BM=32 rows × NF=4 fragments per simdgroup, WN=4 simdgroups** (64 columns of I for
  gate+up, 128 of H for down): 15.1 / 7.0, before the SwiGLU change.
  - BM=64 × NF=2: 15.8 / 7.5.
  - BM=64 × NF=4: slower. That is 64 accumulator registers plus the prefetch, too much register
    pressure on M1.
  - WN=8: 20.2 / 8.9.
  - Dispatching tiles before column blocks made no difference.
- **Short chunks (≤ `INK_PF_MOE_SMALL` = 112 tokens) use BM=16 × NF=2** (`SMALL_CFG`, 2026-12-03).
  A Claude Code turn of a tool call plus a short result is 70–110 tokens. That is ~5 routes per
  expert, so 32-row tiles are mostly padding and few threadgroups are launched. The per-output
  arithmetic is the same, so results are bit-identical to the default tiles (tested). Real routing
  at ~3k depth, MoE of all 48 visits, current → small tiles:

  | Chunk (tokens) | 16 | 32 | 64 | 96 | 128 | 160 | 256 | 512 |
  |---|---|---|---|---|---|---|---|---|
  | MoE (ms) | 92 → 77 | 132 → 110 | 168 → 143 | 207 → 180 | 233 → 237 (231 → 208 on other tokens) | 277 → 287 | 362 → 382 | 571 → 631 |

  Other sweeps at 128 tokens: BM=16 × NF=4 221–233, BM=32 × NF=2 225–241, BM=16 with WN=2 213–248,
  WN=8 288 ms. BM=16 with WN=8 doesn't compile (fewer X loads than threads).
  Whole chunks in-process: 16 tokens 149 → 134 ms, 32: 194 → 178, 64: 273 → 247, 100: 353 → 338.
  Server, ~18k conversation, 68–95-token turns, two runs per mode: prefill 408–464 → 386–450 ms
  (about −25 ms per short turn). **On another GPU:** redo the crossover with a sweep like this one
  (`SMALL_T=0` vs default) at 16–256 tokens; a GPU with more cores wants the small tiles longer.
- **Partial tiles** (the last tile of each expert, ~128 of ~320 tiles at 1k tokens) run a code path
  compiled for their exact number of 8-row fragments. An `if (i < nmf)` per fragment inside the
  unrolled MMA loop cost ~15%.
- **No `break`/`continue` and no runtime index into `simdgroup_matrix` arrays.** Either one spills
  the accumulators to memory: the first version took 950 ms instead of ~20.
- **Transposed `simdgroup_load`** (weights as the left operand, X transposed): 5–8% slower. That is
  why the weights are the right operand.
- **Where the time goes in gate+up**, measured before the SwiGLU change at 15.1 ms:
  - MMAs ~9.6 ms;
  - dequant ~2.9 ms, of which the scale multiply is ~1.7: on M1 the ALU work competes with MMA
    issue;
  - X loads ~1.8 ms;
  - epilogue ~1.7 ms; the shared exp saves 1.1 ms of it (plain `fast::tanh`/`exp` saved 1.6 ms, but gave NaN for large inputs and differed from stock on 17% of outputs).

  With the MMAs removed, the remaining work takes 5.5 ms; it overlaps only partly with the MMAs.

#### Why 6.2 TFLOP/s and not the 9.35 peak: ALU work does not overlap MMAs on M1 (2026-12-02)

`tools/mma_bench.py` measures the two facts behind the kernel's design:
- **MMA peak:** 9.35 TFLOP/s with float accumulators, 9.43 with half. Half accumulators gain
  nothing, so the kernels keep float.
- **ALU work overlaps MMAs only ~20%.** An integer chain feeding each B fragment adds ~80% of its
  own time to the MMA time, whatever the ratio (1.8–7 ops per MMA). Memory loads do overlap: MLX's
  dense fp16 GEMM reaches the MMA peak.

Every instruction on the dequant path therefore costs MMA time. Ablations (gate+up, synthetic,
1024 tokens; the times include the rest of the kernel):
- The dequant path's single fp16 multiply (e2m1 × scale) costs ~1.25 ms of 14.0. In the LUT
  variant below, which has more ops per pair, it cost 1.9 ms of 14.3. Replacing it with an fp16
  add costs the same; an integer xor costs about half.
- With every expert's weights in cache (all routes on 8 experts), gate+up still takes 12.5 ms
  (6.95 TFLOP/s). DRAM latency costs ~1.5 ms; the rest is the instruction mix.
- MLX's own kernels at the same shape (M=8192, N=1152, K=2304; throwaway scripts, not in `tools/`):
  dense `quantized_matmul` nvfp4 8.6 TFLOP/s, mxfp4 8.8, affine 4-bit 7.9, mxfp8 6.7, fp16 9.24.
  Grouped `gather_qmm` (sorted routes over 128 experts): nvfp4 5.4, mxfp8 4.8. Dense GEMMs amortize
  each dequantized weight over 32 tiles of rows; here each expert has ~64 rows (2 tiles).

Rejected variants (all correct, all slower on M1):
- **Byte → half2 lookup table in threadgroup memory** (weights as the left operand, X transposed in
  threadgroup memory): 14.3 / 7.1 ms against 14.0 / 7.0. The table lookup replaces the bit
  arithmetic, but the scale multiply remains and the transposed layout costs more.
- **MLX-style tiles:** dequantize each 32-k block of weights into threadgroup memory, then 2×2
  simdgroups share it (two barriers per block). 26.4 ms per visit against 20.7. Sharing a dequant
  between simdgroups doesn't pay when the dequant phase can't overlap the MMAs anyway (above).
- **Prefill chunk 2048** (more rows per expert, better weight reuse): see `--prefill-chunk` above;
  limited by memory.

**On a new GPU** (Apple describes M3+ as issuing FP16, FP32 and integer work concurrently, with
dynamically allocated registers): run `tools/mma_bench.py` first. If the overlap is close to 1, retry the lookup table
and threadgroup-staged weights (BM=64, shared dequant): their extra ALU work would then be free.

#### MXFP8 variant (layers 20–23, 2026-12-02)

The MXFP8 experts (e4m3 weights, one e8m0 power-of-two scale per 32) use the same kernel. Only the
per-row word (8 bytes, a `uint2`, instead of 8 nibbles) and the dequant change:
- Two weight bytes (rows n, n + 1) are placed at bits 8–15 and 24–31 (`pair8`). Two masks and a
  shift make them half values × 2^-8 (`fp8x2`, exact, subnormals included).
- The scale 2^(b − 127 + 8 + CE) is built as a half straight from its exponent field. One fp16
  multiply per pair gives w × 2^CE, and the epilogue multiplies by 2^-CE. CE = 133 − (largest
  scale byte of the layer) puts the largest possible product at 448 × 2^6 < 65504. Every scale must
  be a normal half, so the layer's scale bytes must lie within 28 of each other. The model's lie
  between 113 and 118; a layer outside that rule falls back to stock. CE is computed once per layer
  (a reduction over the scales) and kept on the `SwitchGLU`.
- **NF=2 instead of 4.** A fragment's weights take twice the registers (the prefetched `uint2`s
  plus their copies). Synthetic, 1024 tokens, gate+up / down / whole visit:

  | BM, WN, NF | MXFP8 | NVFP4 |
  |---|---|---|
  | 32, 4, 4 | 16.1 / 8.5 / 24.5 ms | **14.0 / 7.0 / 20.9 ms** |
  | 32, 4, 2 | **14.0 / 7.1 / 21.0 ms** | 14.0 / 7.3 / 21.3 ms |
  | 32, 8, 2 | 14.6 / 7.4 / 21.8 ms | |
  | 32, 2, 2 | 15.9 / 8.0 / 23.6 ms | |
  | 64, 4, 2 | 14.6 / 7.5 / 21.9 ms | |
  | 16, 4, 4 | 15.9 / 8.0 / 23.8 ms | |

- **Real model,** on hidden states from a 2k-token prefill: each MXFP8 visit took 29.2–30.3 ms
  stock and takes 22.1–22.4 ms, **−30 ms per 1k chunk** (4 visits). A whole-chunk A/B at 6–18k
  depth saved 9–57 ms per chunk; that is within the run's noise, so the per-layer number is the
  one to trust. Final logits KL against stock (both formats on) is 5.1e-3 with top-1 40/40. The
  noise floor in the same run was 8.5e-3.

Accuracy: projections are rounded to fp16 as stock does, but with a different k summation order.
Against stock, activations differ by ~1e-3 relative and the MoE output by ~7e-4.

Each output row depends only on its own token row and expert, in a fixed k order with no atomics.
`tools/prefill_moe_test.py` checks this: a prefix of the batch gives bit-identical rows. So the MoE
output doesn't depend on chunking. (Global prefill attention does, by summation order; the prefix
cache tolerates that, see "Per-turn prefill" below.)

Peak memory is lower than stock, which keeps a sorted copy of X plus separate gate and up outputs.
`tools/oom_recovery.py` still fails at a 16k chunk and recovers.

### Judging prefill changes: the noise floor

The model amplifies tiny rounding differences, likely through MoE routing flips: logits drift
measurably even when the math is identical. Prefilling the same 3k tokens of Claude Code traffic
in 1000- instead of 1024-token chunks gives KL 7.4e-3 (38/40 top-1 agree) on the next 40 tokens,
and 512-token chunks give 1.2e-2. Compare a prefill change against that spread, not against zero.
A real bug (a wrong mask, a stale cache row) shows as KL ≫ 0.1 and top-1 disagreement on most tokens.

### Per-turn prefill in Claude Code: in-chunk checkpoints (`INK_INCHUNK_SNAPS`, 2026-12-03)

A Claude Code turn appends the assistant's tool call (~20–200 tokens, re-sent by the client) and
the tool result. The prefix cache checkpoints the sliding windows and conv windows at message
boundaries; the "tail" checkpoint sits at the start of the last message, so a retried or edited
last message resumes there. Before this change the prefill ended a chunk at every checkpoint, so
each turn ran the re-sent assistant message as a chunk of its own. A short chunk is not cheap on
this Mac: it still reads nearly every expert of every layer (~0.15–0.25 s at 20k context).

Now one checkpoint per chunk is taken from inside it. The global K/V needs nothing (a prefix of the
buffer); the sliding K/V rows before the boundary are still in the buffer after the chunk
(`AttentionSinkKVCache` keeps the whole previous window when it grows); the conv windows as of the
boundary row are recorded while the chunk runs (`prefill_ops.capture`, hooked into both fastink's
short conv and mlx-vlm's `_update_conv_cache`). The snapshot becomes a resume point only once the
chunk has been evaluated.

Server, ~18k-token conversation, append-only turns of a tool call plus a tool result of X tokens
(`tools/turn_bench.py 8093 4 60,60,100,100,200,200,500,500,1000`), prefill_s averaged over two
runs per mode:

| New tokens | Chunk at each checkpoint | In-chunk checkpoint | Saved |
|---|---|---|---|
| 111–125 | 642–693 ms | 531–614 ms | 80–110 ms |
| 147–162 | 716–770 ms | 550–562 ms | 165–210 ms |
| 232–261 | 885–999 ms | 738–788 ms | 145–210 ms |
| 541–565 | 1510–1534 ms | 1405–1411 ms | 105–125 ms |
| 1067 | 2529 ms | 2514 ms | ≈0 (two chunks either way) |

**Not bit-identical, by design.** The fused prefill attention (`band_attn.py`) picks its key split
count from the chunk's query blocks and key span, so global attention sums in a different order
when a chunk ends at the boundary than when it runs through it. On the tiny test model a resume
from an in-chunk checkpoint differs from an uncached prefill by up to 1.1e-3 in the logits
(`tools/prefix_cache_test.py` allows 3e-3 for those resumes, exact elsewhere; a window off by one
row gives 8e-3 to 5e-2). A different chunk size already changes results more (noise floor, above).

**On another Mac:** keep it. What it saves is one pass over the weights per turn, which is
cheaper on a Mac with more bandwidth, but never free.

**Tried, not adopted: keeping MLX's buffer pool between turns.** About 0.05–0.1 s of a short turn is
spent outside the chunks: `Engine.load_cache` 40–70 ms (`reset()` allocating the sliding and conv
buffers is ~22 of that), `PrefixStore.acquire` 10–17 ms, and three `mx.clear_cache()` calls
(15–40 ms in total). Making `mx.clear_cache` a no-op on the server saved 5–20 ms on 100–250-token
turns and cost 7–30 ms on 500–1000-token turns (two runs per mode). `acquire` dropped from ~16 to
~3 ms, but `PrefixStore.add` rose from 0.4 to ~5 ms and `reset()` stayed at ~22 ms. So the time
just moved to wherever MLX gives buffers back, and the allocations were not slow because of fresh
pages. Worth a retry on a Mac whose GPU allocator behaves differently (wrap `mx.clear_cache` in a
no-op and time `Engine.reset`, with `tools/turn_bench.py` for the end-to-end number).

**Tokenizing the request** happens before any of that, on the CPU. Claude Code re-sends the whole
conversation every turn, and `anthropic_api.render` used to encode all of it, plus a second full
template render to find the system prompt's cache breakpoints. It now encodes one message at a time
and reuses the ids of messages it has seen (`MessageEncoder`; exact, because `<|end_message|>` is a
special token the tokenizer splits on first, and checked against a full encode on the first
request), and renders the breakpoint copy only up to the last marked system message.
`tools/render_test.py`: 20 → 3–4 ms per turn at 23k tokens, 70 → 13 ms at 67k (most of what's left
is the one template render). The OpenAI endpoint uses the same encoder. Scales with CPU speed, not
GPU: nothing to retune on another Mac.

**Building the decode state** (`Engine.load_cache`, 2026-12-03). The sliding K/V rings and conv states
are now built straight from the prefill cache (one gather per buffer into ring order) instead of
zero-filling ~290 buffers and scattering into them. Bit-exact (greedy logits identical, 1.6k and 3.2k
prompts). Server, ~18k conversation, two runs per mode: `load_cache` 59 → 44 ms on short turns, 38.5 →
26 ms on 500-token turns; in-process 25 → 15 ms. **Pitfall:** `mx.take(x, idx, axis=1)` returns a
non-row-contiguous array, and `metal_kernel` then gives the kernels a contiguous temporary, so the
decode kernels' in-place K/V writes were silently lost (garbled output). Gather along axis 0 of the
flattened state instead. **What's left:** in-process `load_cache` is 13 ms with MLX's default
command-buffer limits but 22–26 ms with the server's unbounded ones (`MLX_MAX_OPS_PER_BUFFER`): the
~600 small ops are all encoded before the GPU starts. **Tried, not adopted:** one gather over the
stacked sliding states plus one stack+pad per conv kind, with each visit a view into the shared
buffer (in-place kernel writes through such views do work). Bit-exact, but slower at 18k: 30 vs 13
ms (default limits) and 40 vs 24 ms (server limits). The stack is an extra copy of ~170 MB, and
alone it was no faster than the per-visit gathers. `mx.set_wired_limit` (as in the server) made no
difference either (24 ms). In the server, `reset` still takes 35–50 ms with the GPU idle at entry
(`mx.synchronize` before it: 0.1 ms); the ~20 ms above the in-process number is unexplained.
On another Mac: keep; re-time with `tools/turn_bench.py`.

### Prefilling the reply ahead (`--predict`, `PREDICT_DELAY`, 2026-12-04)

Claude Code's next request in a conversation re-sends the reply the server just streamed (without
its thinking, which `to_chat` drops) and appends one message. So after a reply, the server renders
request + reply as an assistant message (`anthropic_api.with_reply`) and, once nothing has arrived
for `PREDICT_DELAY` seconds, prefills it on the conversation's slot. When the next request comes,
the reply is already in the cache and only the new message is prefilled. Rendering request + reply
gives exactly the first tokens of the next request (`tools/predict_test.py`, CPU only: 60 cases with
thinking, tool calls with their input keys re-ordered, special-token text, tool results and text
follow-ups, system reminders).

- **Stopping.** Between prefill chunks, the prediction stops for any request (the part done is kept).
  The prompt's resume points stay (`PrefixStore.keep_turn`: the tail checkpoint becomes `prev`, a `pred`
  checkpoint marks the end of the prompt and keeps its last token's logits), so a retried or edited
  request costs what it would have without the prediction (`tools/prefix_cache_test.py` checks the next
  turn, a retry and edits after a prediction). Under memory pressure these two checkpoints go first.
- **Measured** (test server, greedy):
  - Scripted two-turn conversations at ~17k context with 290–400-token replies: the next turn's
    prefill dropped from 0.88–1.12 s to 0.10–0.23 s, and client time to first token from 0.93–1.18 s
    to 0.14–0.33 s.
  - Nested `claude -p` session at 7.3k context: the 359-token reply was prefilled in 0.89 s after the
    turn. The `--resume`d turn read 7699 of its 7713 tokens from the cache and prefilled in 0.16 s.
  - A request that arrives mid-prediction waits for the chunk to finish and then resumes from the
    reply: 0.92 s time to first token, same as without a prediction. An edit of the last message
    rewound to the `prev` checkpoint (0.25 s).
- **Tool calls: off by default** (`--predict all` turns them on). After `tool_use`, the client usually
  sends the tool result within a second. A prediction that is still running then (a 400-token reply
  takes ~1 s at 18k context on this Mac) delays that request by up to the rest of its chunk. It
  saves time only when a tool or a permission prompt takes longer than `PREDICT_DELAY["tool_use"]`
  plus the prefill. In the nested session, Read results always arrived first, so no tool-call
  prediction ran.
- **`PREDICT_MIN` = 64 tokens.** Side requests (auto-mode classifier, titles) end in a few words and
  are followed by more traffic.

**On another Mac:** the prefill rate sets the trade-off. With prefill 2–3× faster, a reply's
prediction takes a few hundred ms, so turning on tool calls (`--predict all`, or a shorter
`PREDICT_DELAY["tool_use"]`) becomes worth measuring. Use a nested `claude -p` session and the server log
(`reply prefilled ahead`, `[predict]` lines).

## Decode kernels (`fastink/kern.py`, `fastink/engine.py`)

Decode is memory-bandwidth-bound. The custom Metal kernels' threadgroup and lane layouts
were picked by benchmarks on the M1 Max's 32-core GPU. **All of these should be re-swept on
a new GPU generation.** M3 and later have dynamic caching and a different register file and
SIMD scheduling, so the best values will move.

| Choice | Where | Measured on M1 Max | Re-check with |
|---|---|---|---|
| qmv lanes per row: 16 for 2304-wide projections; o_proj: a simdgroup per row, 4 per threadgroup | `kern.py` (`INK_QMV_CFG`) | −0.4 ms/token (commit 29159b9) | `tools/qmv_bench.py` |
| qmv 4-bit unpacking with half2 bit tricks (`dot16_aff4h`, below) | `kern.py` | 14.9→14.65 ms GPU per step at 1k, 17.13→16.58 at 32k (2026-12-02) | `tools/qmv_bench.py`, `tools/profile_decode.py` |
| Experts gate/up: half a simdgroup per row | `kern.py` `experts` (`GU_CFG`, `INK_GU_OLD`) | −0.4 ms/token (commit d44ec8b) | `tools/experts_bench.py` |
| Experts down (nvfp4): 3 simdgroups split each row's work, 3 row groups × 4 rows per threadgroup (below) | `kern.py` `DN_CFG` | 14.68→14.43 ms GPU per step at 1k, 16.73→16.48 at 32k (2026-12-02) | `tools/experts_bench.py`, `tools/profile_decode.py` |
| Split-K global attention above `INK_SPLIT_MIN`=512 keys, `INK_KPS`=128 keys per split | `engine.py` | — | `tools/attn_ctx_sweep.py`, `tools/decode_ab.py` |
| Global attention: split shape chosen by context, rel-position projection in threadgroup memory | `kern.py` | 45.9→46.2 tok/s at 32k, 33.2→34.1 at 96k (commit b375c07) | `tools/attn_ctx_sweep.py` |
| Global attention (k8v8): two keys per lane, 16-B V loads (`ink_attn_split_qg8`, below) | `kern.py` | 45.5→47.4 tok/s at 32k, 34.7→38.6 at 96k (2026-12-02) | `tools/decode_attn_bw.py`, `tools/decode_ab.py` |
| GQA-fused split attention for the sliding cache | `kern.py` | commit 0a1444d | `tools/profile_decode.py` |
| Small kernels (mix, router, norm, controllers, sliding attention): loads issued before the first reduction, one threadgroup per row (below) | `kern.py` | 56.7→65.1 tok/s at 8k (2026-12-02) | `tools/profile_decode.py`, `tools/decode_ab.py` |

### Router top-k: device-scope fences (correctness, 2026-12-02)

The router kernels (`ROUTER_SRC`, and `routerp`/`routerp_t`, which share its tail) pick the top 8
experts in the last threadgroup to finish: each threadgroup stores its scores with relaxed atomics,
counts itself, and the last one reads all 128. On M1 Max the last one sometimes read a stale score
(the previous layer's) without device-scope fences: teacher-forced decode from the same state
differed in ~1 step in 100-250 (max |Δlogit| ~0.3 there, then diverging), so greedy output flipped at
near-ties and spec decoding couldn't be checked against plain decode. `atomic_thread_fence(mem_device,
seq_cst, thread_scope_device)` before the count and after detecting the last threadgroup fixed it
(9 × 256 teacher-forced steps bit-identical; decode 62.6 vs 62.1 tok/s, noise). The fences are
portable; on a new GPU, rerun the determinism check before trusting A/B comparisons of output text.

### Decode global attention kernel (`ink_attn_split_qg8`)

At long context, decode time grows with the 8 global visits' K/V reads (2208 B per position per
visit). The kernel reads them at 273–279 GB/s past 96k keys, against ~345 GB/s for a kernel that
only reads the same bytes (the practical ceiling here; the M1 Max's nominal is ~400). The
previous kernel (`ink_attn_split_qg`, still used for a k8v4 cache) reached 185–188. Per visit, on
random data (`tools/decode_attn_bw.py`):

| Keys | Before | Now | Plain read |
|---|---|---|---|
| 4k | 0.221 ms | 0.162 ms | 0.063 ms |
| 32k | 0.467 ms | 0.328 ms | 0.212 ms |
| 96k | 1.176 ms | 0.796 ms | 0.634 ms |
| 128k | 1.540 ms | 1.036 ms | 0.840 ms |

Output differs from the previous kernel's only in summation order. Teacher-forced at 96k on
the real model (`tools/decode_ab.py`), KL vs the old kernel has median 7.1e-4 and max 2.1e-2,
against 9.4e-4 and 2.0e-2 for the old kernel with another split shape. Greedy outputs first
differ at a near-tie (top-2 margin 0.010), as they do with the split-shape change.

Layout choices, all measured on the M1 Max's 32-core GPU. **Re-sweep on M3+:**
- **Two keys per lane** (64 per simdgroup step): each q value read from threadgroup memory
  serves two keys, and the online-softmax rescale runs half as often. 3–4 keys per lane were
  slower (register pressure).
- **V: 16-byte loads, a 128-B row per 8 lanes.** The old kernel loaded 4 B per lane, one row
  across all 32 lanes. This change alone was most of the gain (186 → 248 GB/s at 96k). 8-byte
  loads (16 lanes per row) came close; batching 4–8 rows' loads before use was slower than 2.
- **Rejected:** loading the whole K row, or the block's V rows, before any math (212 and
  156 GB/s at 128k: register pressure); coalesced K loads with shuffles to regroup the dot
  products (151 GB/s: the shuffles cost more than the loads saved); 8 simdgroups per
  threadgroup.
- **Split shape** (`engine.py`): the old kernel's (4 simdgroups × 256 keys per split up to
  12k keys; then 128 splits of 2 simdgroups) is within 3% of the best of 1–8 simdgroups ×
  32–192 splits for the new one too.
- **K bytes through `c4h`** (the fp16 magic-number conversion of "Magic-number conversion" below,
  2026-12-03): `float4(c4h(w))` instead of `float4(as_type<char4>(w))`. The values are the same, so
  the output is bit-identical. On synthetic data, 8 visits, GPU ms (two runs each): 64k 4.26–4.33 →
  4.13–4.20, 128k 8.06–8.12 → 7.94–8.04, 196k 11.60–11.67 → 11.40–11.49 (−1 to −3%; at 196k
  ~0.2 ms of a ~26 ms step). The kernel is mostly memory-bound, so the gain is small. The same
  change on V (and a float magic number, `0x4B000000 | b`, on either side) was 2–9% *slower*: V's
  conversion is already spread over the 16-B loads.

### Small decode kernels: bound by latency, not bandwidth (`tools/profile_decode.py`)

`tools/profile_decode.py` records one real decode step's ~580 kernel calls and replays them on
the GPU as a dependent chain, timing GPU work only: a spinner kernel keeps the GPU busy while
the CPU encodes the replay, and its own time is subtracted. ("cost" per group is the full replay
minus a replay without the group; under ~0.4 ms it is noise and can be negative. "alone" is the
stable number.) Floors on this GPU: an empty dependent launch takes ~1.7 µs, a command-buffer
boundary ~150 µs (hence `MLX_MAX_OPS_PER_BUFFER`/`MLX_MAX_MB_PER_BUFFER` = 100000), and chained
reads peak at ~350–370 GB/s.

At 1k context, ~320 small kernels (mix, router, norm, controllers, sliding attention, ~5–40 µs
each) took ~5.7 ms of GPU time per step while reading little. Each was waiting on memory round
trips one after another: a loop that loads, then reduces across the threadgroup, then loads
again pays the full latency every time. What worked, on the M1 Max:
- **Issue every load before the first reduction or barrier** (unrolled into registers).
- **One threadgroup per independent row** (mix and norm process up to 3 rows: 3 threadgroups,
  same arithmetic per row, bit-identical output). More threadgroups/simdgroups per row also
  helps: the controller down projection splits each row over 9 simdgroups; its up projection
  uses 8 lanes per output.
- **Keep threadgroup reductions small.** `tg_sum<N>` costs ~0.2 µs per value at N ≤ 5, much more
  beyond (N=20 ~4 µs, N=30 ~10 µs: register spills). Two reductions of 5 beat one of 10, so the
  "one Gram-matrix reduction" rewrite of the mix was slower for 4–5 states.
- **1–3 outstanding 16-B loads per lane.** 9+ per lane (full unroll of the controller row) was
  much slower than splitting the row over more simdgroups.
- **Threads per threadgroup are capped by register use:** a 768-thread mix was rejected
  (cap 576, then 512 at 576 threads).

Per step at 1k context, each group's recorded calls replayed alone as a chain, before → after
(the router now redoes the mix in each of its 16 threadgroups of 256 threads; before, 32
threadgroups of 128 threads each ran a 10-value reduction):

| Kernel group | Calls | Before | After | Output |
|---|---|---|---|---|
| mix (`ink_mix`) | 73 | 1.02 ms | 0.71 ms | bit-identical |
| router + top-k (`ink_routerp`) | 48 | 1.48 ms | 0.71 ms | same experts; weights within 3e-5 |
| norm (`ink_norm`) | 24 | 0.29 ms | 0.12 ms | bit-identical |
| controller down (`ink_ctl1`) | 48 | 0.58 ms | 0.28 ms | summation order (bf16 flips ≤ 2e-3) |
| controller up + gate (`ink_ctl2`) | 48 | 0.69 ms | 0.37 ms | summation order (≤ 4e-6) |
| sliding attention + merge | 40 | 41 µs/visit | 27 µs/visit | summation order |

Sliding attention (`ink_attn_split_g`, bf16 cache, ~1k keys per visit) uses 4 lanes per key
(`LPK`): a lane loads a quarter of the K row and the block's 8 V rows are loaded together with
K and rel_proj. 1 or 2 lanes per key: 47 and 36 µs; 8: 29. Prefetching the next block's loads
into registers was slower (31 µs: register pressure). Same split shape as before (128 keys
per split, 4 simdgroups).

End to end at 8k context (`tools/decode_ab.py 8000`): 56.7 → 65.1 tok/s. Teacher-forced, KL vs
the old kernels has median 3.7e-4 and max 1.3e-2, against 3.8e-4 and 8.6e-2 for the old
kernels with another global split shape (the rounding-noise floor); top-1 differs at 1 of 128
steps, a near-tie (margin 0.036). `tools/test_engine.py 64`: 64/64 top-1 agreement with mlx-vlm.

GPU time per step after this change (`tools/profile_decode.py`): 15.05 ms at 1k, 17.13 ms at 32k.
The CPU builds and encodes a step in ~5.6 ms, hidden behind the GPU (`tools/step_overhead.py`).

### 4-bit projections: unpacking arithmetic, not memory (`dot16_aff4h`)

The affine 4-bit matvecs (qkv, o_proj, lm_head; `ink_qmv_h`) unpacked each weight with a shift,
a mask, an int→float conversion and an FMA. With the unpacking replaced by one integer op (wrong
output), the qkv chain (48 calls, random weights) took 1.67–1.69 ms against 2.18 ms for the real
kernel in its best layouts: the arithmetic, not memory, was the limit. `dot16_aff4h` builds the
values with half-precision bit tricks: `(w & 0x000F000F) | 0x64006400` is `half2(1024 + n0,
1024 + n4)`, and the mask `0x00F000F0` gives `1024 + 16·n1`, used against x[1]/16; subtracting 1024
is exact. That is 2 integer ops per 2 weights, and the result is bit-identical (same products, same
order). GPU time per call, chained, before → after:

| Projection | Before | After |
|---|---|---|
| qkv (8600 × 2304), 48 per step | 45 µs | 37 µs |
| o_proj (2304 × 3072), 48 per step | 18.8 µs | 15.7–16.3 µs (also 4 simdgroups × 1 row instead of 2 × 2) |
| lm_head (201k × 2304), 1 per step | 872 µs (299 GB/s) | 663 µs (393 GB/s) |

Real step (GPU only): 14.9–15.05 → 14.65 ms at 1k, 17.13 → 16.58 ms at 32k. That is less than the
sum of the per-kernel gains: some kernels overlap in the real step. `tools/decode_ab.py 8000`:
teacher-forced KL 0, greedy tokens identical.

Rejected, all on the qkv chain (current kernel 2.18 ms, `dot16_aff4h` 1.78 ms):
- MLX's mask trick (x pre-scaled by 16^-k, each nibble used in place: mask, convert, FMA): 1.90.
- Folding the 1024 offset into the bias term instead of subtracting it: 1.75 ms, not bit-exact.
- x pre-converted to fp32 (prescaled, with chunk sums) in device memory: 1.91. Same thing in
  threadgroup memory, once per threadgroup: 2.0–3.2.
- Unrolling the column loop (by 3, or fully): no gain or slower.
- A tiled weight layout with interleaved scales/biases (with the mask trick): 1.77; needs a
  weight copy in the new layout.

### Experts: gate/up at the memory limit, down split across simdgroups (`DN_CFG`)

Per step, on the 44 recorded nvfp4 expert calls of a real step (526 MB of selected weights per
kernel), chained:

- **gate/up** (3.21 ms, 327 GB/s) is close to the memory limit: with the FP4 unpacking replaced by
  one integer op (wrong output) it only drops to ~3.0 ms (353 GB/s). A half2 bit-trick unpack like
  `dot16_aff4h` (FP4 exponent/mantissa bits moved into a half's, sign from the top bit;
  bit-identical) gave 3.17 ms, and a threadgroup lookup table was slower. Neither was kept.
- **down** (one simdgroup per 4 rows, each lane walking 1 of 32 work items at a time over the 8
  experts × 72 groups of 16) ran at 272 GB/s. Too few loads were in flight per row. Now
  S = 3 simdgroups share the same 4 rows, each taking a third of the work items; partial sums go
  through threadgroup memory and the first simdgroup does the epilogue (combine, mlp_sconv,
  residual). 9 simdgroups per threadgroup (3 row groups). Same arithmetic, summed in another
  order: rounding-level differences.

| Down layout (simdgroups per threadgroup, rows, split) | ms per step | GB/s |
|---|---|---|
| before: 2, R4, no split | 1.91–1.94 | 272–275 |
| 2, R4, S2 | 1.86 | 283 |
| 6, R4, S3 | 1.73–1.77 | 298–304 |
| **9, R4, S3** | **1.72–1.73** | **304–305** |
| 12, R4, S3 | 1.91 | 275 |
| 6, R4, S6 / 8, R4, S4 | 1.78 / 1.81 | 296 / 290 |
| 6, R3, S3 / 3, R6, S3 | 1.79 / 1.82 | 294 / 289 |

Real step (GPU only, old and new alternating in one process): 14.68 → 14.43 ms at 1k, 16.73 →
16.48 ms at 32k (−0.25 ms, ~1.7%). `tools/decode_ab.py 8000`: teacher-forced KL median 4.3e-4,
the same as the rounding-noise floor; top-1 differs at 2/128 steps, one of them the near-tie
(margin 0.025) that the noise-floor run also flips. `tools/test_engine.py 64`: 63/64 (HEAD: 64/64);
the miss is at a step where mlx-vlm's own top two logits are 0.137 apart, inside the 0.2–0.45
per-step logit differences the engine already has from mlx-vlm. The mxfp8 down kernel (4 of the 48 visits)
keeps the old layout (S = 1). On another GPU, re-sweep `DN_CFG` (`tools/experts_bench.py`): the best
split depends on how many loads the GPU keeps in flight per simdgroup.

Where a step's GPU time goes now (1k context): experts gate/up 3.2 ms (325 GB/s), experts down
1.7 ms (305 GB/s), qkv 1.8 ms (295 GB/s), o_proj 0.9 ms (218 GB/s), lm_head 0.6 ms (430 GB/s),
then the small kernels (~3 ms together; above).

Reference speeds on M1 Max, as served (2026-12-02, commit 1b032c9; `tools/ctx_bench.py` with each
prompt taken from a different part of the corpus so no prefix is reused, 256 tokens generated,
greedy):

| Prompt | Decode | Prefill (whole prompt, cold) | Peak GPU memory |
|---|---|---|---|
| 1k | 70–71 tok/s | 2.6 s (first request) | 20.1 GB |
| 8k | 62–64 tok/s | 19.5 s (409 tok/s, 2.4 s per 1k) | 21.7 GB |
| 32k | 55–56 tok/s | 86.9 s (368 tok/s, 2.7 s per 1k) | 23.6 GB |
| 96k | 43–44 tok/s | 305 s (315 tok/s, 3.2 s per 1k) | 24.7 GB |

Before the 2026-12-02 decode kernel work: ~58 tok/s at short context, ~47–49 at 32k, ~39 at 96k.

Re-measured 2026-12-05. Setup: commit df48551 on a test server, `/v1/messages`, drafter on, greedy,
256-token text reply, no prefix reused. Prefill is time to first token.

| Prompt | Prefill | Decode |
|---|---|---|
| 0.5k | 466–521 tok/s | 88–93 tok/s |
| 3.5k | 561 tok/s | 76–79 tok/s |
| 23k | 479 tok/s (48 s) | 65 tok/s |
| 61k | 438 tok/s (139 s) | 52 tok/s |

A follow-up turn on the same conversation reused the whole prefix. Its first token came 0.3–1.0 s after
the request, even at 61k.

**200k with speculative decoding** (2026-12-03, commit 1261e19, test server, one 199,966-token user
message from the same corpus, 512 tokens):

| | plain (`--spec-k 0`) | spec (`--spec-k 7`, the default) |
|---|---|---|
| Prefill | 641 s (312 tok/s) | 641–650 s |
| Decode | 31.6 tok/s (T=0) | 32.7 (T=0), 34.4 (T=1) |
| Peak GPU memory | 22.6 GB | 24.0 GB (wired limit 26.8 GB) |
| Cache budget (`mem_budget`) | 4.47 GiB | 4.24 GiB, then 3.60 on the second request |

- The 200k conversation's cache is 3.50 GiB. With the drafter loaded it still fits, but on its own: the
  budget left beside it is ~0.1 GiB, so any other conversation is evicted.
- Spec gains only 4–9% at 200k, against +37% at 62.5k and +49% at 23.5k. The loop fell back to plain for
  about half the tokens (264–272 plain steps, 2.4–2.6 tokens per round). `COST` was not measured at this
  depth, and this prompt (explaining 200k tokens of code) may simply accept less.
- Verify passes cost more relative to a step at depth, because `attention_tq` costs about the same
  per simdgroup of 8 query rows (3·teff rows, so teff 1–2 use 1 simdgroup, 3–5 use 2, 6–8 use 3).
  `tools/verify_prof.py 1,2,3,4,5,8 32768,131072,196608 groups`, GPU ms:

  | Position | step | T=3 | T=4 | T=8 | step's global attention | `attention_tq` 1 / 2 / 3 simdgroups |
  |---|---|---|---|---|---|---|
  | 32k | 16.9 | 30.4 (1.80×) | 33.1 (1.96×) | 49.9 (2.96×) | 2.70 | 2.98 / 5.0 / 7.7 |
  | 131k | 22.6 | 43.4 (1.92×) | 46.9 (2.07×) | 69.0 (3.05×) | 8.33 | 10.7 / 18.5 / 26.7 |
  | 196k | 25.8 | 52.1 (2.02×) | 55.6 (2.15×) | 80.8 (3.13×) | 11.7 | 15.6 / 27.3 / 39.0 |

  At 196k global attention is ~half of a T=4 pass. The rest of the pass costs the same at every depth.
- Re-sending the same prompt resumed at token 12 and prefilled all 200k again. The resume points are
  the system-prompt root and the start of the last message (`PrefixStore.marks`), and a live slot was
  only reused for a longer prompt. **Fixed** (2026-12-03): after a prefill the slot keeps the last prompt
  token's logits (`Slot.logits`), so an identical re-send resumes live at N/N with no prefill. That
  covers a client retry, or a request cancelled before its first token. On a test server, 12.4k tokens
  went from 22.6 s → 0.05 s, and the next turn still resumed live. `tools/prefix_cache_test.py` checks
  two identical retries (one after another session used the store) bit for bit against an uncached
  prefill.

## Speculative decoding: the verify pass (`fastink/kern_t.py`, `Engine.verify`)

`Engine.verify(toks)` runs T ≤ 8 tokens through the model in one pass; `commit(n)` keeps the first n.
Its logits match T sequential steps as closely as steps match mlx-vlm
(`tools/verify_test.py`: top-1 agreement 1.0; mean |Δlogit| ~0.08–0.1, the same as step vs mlx-vlm), and
row t doesn't depend on T (bit-identical across random commit schedules).

Choices made for this GPU:
- **Expert dots in fp16.** On M1 Max fp16 FMA runs at twice the fp32 rate (scalar half as fast as
  half2). Decode's expert kernels are memory-bound and keep f32 sums. The verify pass reads each expert
  once for every row that picked it, so it becomes ALU-bound: products and 8-term sums in half
  (`dot16_hh`, `dot16_fp8hh`), f32 across groups of 16.
- **nvfp4 unpack via a 256-entry threadgroup table** (byte → half2): faster than shift/mask here. In
  the decode kernels the table was slower (different bottleneck). Table values are e2m1 × 2^-2: decode's
  ×2^-14 bit trick would put most fp16 products in subnormals (relative error of the MLP output vs decode
  3.5e-3; with 2^-2 2.7e-3, worst layer 1.3e-2 → 4.5e-3). Measured |x| ≤ ~10; half sums of 8 products
  overflow only past |x| ~5000. The hidden h is rounded to bf16 as in decode.
- **Pairs sorted by expert id along grid x,** so (token, expert) pairs that share an expert run next to
  each other and read it from cache. From T=4 on, pairs of the same expert share a threadgroup (see
  "Verify experts" below).
- **Projections over T rows use 8×8 simdgroup MMA** (`qmv_mma2`; `QKV_CFG`, `O_CFG`, `HEAD_CFG` were
  swept on this GPU).
- **Sliding KV ring of 1040 rows** (`SCAP` = 1024 + 16 ≥ 1024 + TMAX − 1): a verify pass writes all
  T keys before reading. With a 1024-row ring, rows 1..T−1 would overwrite keys still in row 0's
  window. Decode speed is unchanged (`tools/bench_engine.py`: 62.7 vs 63.0 tok/s, noise).
- **T-query global attention** (`attention_tq`, `ATTN_TQ_SRC`): one threadgroup per (key split, kv head)
  runs all 3·T query rows of that kv head through 8×8 simdgroup MMA against each 32-key block, so K/V
  are read once per pass. Only K/V bytes become half operands (exact for int8); Q, P and the
  accumulators stay float. What was measured on this GPU:
  - Peak MMA is ~10 G 8×8×8 ops/s for the whole GPU (~15–16 cycles per op per simdgroup), the same
    for half and float operands. MMA shares the ALUs with everything else: converting int8 operands
    with `half4(as_type<char4>(w))` cost ~25% on top (~20 vs 15.3 cycles per op).
  - **Magic-number conversion** (`c4h`, 2026-12-03): `(w & 0x00FF00FF) ^ 0x64806480` read as half2 is
    1152 + b for bytes 0 and 2 (the sign-flipped byte in the low mantissa of fp16 1024); subtract
    1152 and do the same for `w >> 8`. 7 ALU ops per 4 values, and the same half values, so the
    output is bit-identical. Interior key blocks (all 32 keys visible to every row, no rel bias) also
    run a copy of the loop with no mask, bias or index clamps (`_tq_interior`), again bit-identical.
    Real verify calls, 8 global visits (`tools/tq_attn_test.py`), GPU ms:

    | Position | T=2 | T=4 | T=8 |
    |---|---|---|---|
    | 2.5k | 0.59 → 0.60 | 0.72 → 0.73 | 1.26 → 1.02 |
    | 32k | 2.98 → 2.66 | 5.0 → 4.14 | 7.7 → 6.17 |
    | 65k | 5.95 → 4.72 | 10.0 → 7.65 | 14.7 → 10.9 |
    | 131k | 11.0 → 8.81 | 18.9 → 14.1 | 27.3 → 20.0 |
    | 196k | 15.6 → 12.6 | 27.3 → 20.5 | 39.0 → 28.8 |

    (32k and 196k "before": `tools/verify_prof.py`, the table in "200k with speculative decoding".)

    On synthetic data at 32k the two parts split as conversion −15 to −24% and interior copy −4 to −5%.
    End to end (`tools/spec_bench.py`, 384 tokens, T=1, seeds 0/1, old → new): long:60000 spec
    73.1 / 74.3 → 75.2 / 76.0 tok/s (+2.3–2.9%, plain 60.2 → 60.3); edit_tool and code_write
    (~2–3k context) within run-to-run noise (91.6 / 86.9 → 88.9 / 87.1, 100.7 / 86.0 → 95.3 / 86.5).
    Rejected on top: lazy rescaling (only when a row's max grows by more than 8; ±2%, not
    bit-identical); leaving the +1152 offset in the operands and correcting the scores with
    1152·Σq (K) or the output with 1152·ΣP (V), which saves the subtractions but was slower than `c4h`
    (an extra reduction per row); 256 splits instead of 128 past 32k (±2% on real calls).
    **Overfit to M1:** the gain comes from ALU work not overlapping MMAs. On a GPU that issues
    integer/FP16 work beside the MMA (M3+), compare against `half4(as_type<char4>(w))` again.
  - Registers limit the speed. The kernel compiles to at most 384 threads per threadgroup. Holding
    more state made things slower: loading the next block's K scales or V early cost 10–100%, and half
    Q fragments ran 2× slower. Fragments stay plain `float2` registers.
  - The score MMAs, also rejected (2026-12-03): two key tiles interleaved, with both tiles' K loaded
    first (`kp`), was 1.7× slower (registers again); splitting each tile's 16-deep chain into two
    accumulators summed at the end (`c2`) changed nothing.
  - MMA throughput on this GPU (a GPU-timed variant of `tools/mma_bench.py` part 3, which times wall clock and reads ~10% lower, 2026-12-03: 8×8×8 MMAs in chains of
    independent accumulators, whole GPU): 1 chain 7.2–8.1 TFLOP/s, 4 chains 9.1–9.3, 8 chains
    9.6–9.9, for float, half or mixed operands alike. 16 float accumulators spill registers
    (0.17 TFLOP/s; 16 half×half→float accumulators still ran at 10.2). So on M1 Max half operands buy
    no MMA speed, only registers. At 64k, teff 4, the pass's global attention takes 7.8 ms against
    4.6 ms in a step (`TEFF=4 tools/verify_prof.py 8 65536 groups`): two simdgroups' worth of MMAs over
    every key. **Overfit to M1:** if a new GPU runs half MMAs faster, half Q and P fragments are worth
    retrying.
  - Staging tiles in threadgroup memory (band_attn's / MLX steel's design) was 4–7× slower. A kv head
    has only 3·T ≤ 24 query rows, so a 17.5 KB tile is shared by ≤3 simdgroups and occupancy
    collapses. (4–8 KB of unused threadgroup memory didn't slow the register kernel.)
  - Rel-position bias comes from a [T·24, 1024] table built per pass (`rel_bias_t`), not 16-term dots
    per key.
  - Result: 1.4–2× faster than T rows of the decode kernel (64k, 8 visits: T=5 18.8 → 10.2 ms, T=8
    29.7 → 14.6). Still ~40% of MMA peak: at 64k T=8 the MMA-only bound is ~5.4 ms and the memory floor
    ~2.7 ms.
  - Splits: 128 keys per split up to 8k keys, 256 beyond (`tq_splits`, swept 32–1024 at 2.5k/16k/64k).
    The engine uses it at T ≥ 4, or T ≥ 2 past 8k keys. Below that the decode kernel ties or wins,
    because of the extra bias kernel and padding rows (T=3 fills 9 of 16 MMA rows).
    `tools/tq_attn_test.py` checks values and times both.
- **Tried and rejected for the verify pass** (2026-12-02):
  - Scalar fp16 projections over T rows (each lane unpacks 16 weights of R rows once and runs every
    token row over them with half2 FMAs): 1.4–3× slower than `qmv_mma2` at T ≥ 4 (qkv at T=4: 5.1 vs
    3.3 ms per pass) and less accurate (max |Δ| 0.125 vs 0.008 on qkv). Per-token x loads and
    conversions cost more than the FMAs they feed, and 8 rows per lane spills registers. An 8×8 MMA
    issues as fast as scalar fp32 FMAs here, but it keeps its operands in registers.
  - Controllers reading each bf16 weight once for all T rows: bit-identical but slower (T=8: 3.0 vs
    2.5 ms). These kernels are latency-bound, not limited by weight reads, and the per-row grid gives
    the GPU T times more threads to hide latency.
  - Where the rest goes (32k, T=4: verify 33.4 ms vs step 17.2): experts +8.6, of which ~7.4 is reading
    the union of the rows' experts (a step's experts already run at ~410 GB/s); projections +2.6
    (`qmv_mma2` at ~57% of MMA peak); global attention +2.4 (~40% of MMA peak); controllers +0.9;
    sliding attention +0.7.
- **One command buffer per eval** (`MLX_MAX_OPS_PER_BUFFER`): a synced verify call takes ~5–7 ms
  longer than its GPU time (graph build ~2.5 ms, then encoding before the GPU starts). Decode hides this
  by queuing the next step. The spec loop has to do the same.

GPU ms per pass, 2026-12-02 with T-query attention and per-slot experts (`tools/verify_prof.py
1,2,3,4,5,6,8 16384,65536`; this run's GPU was warmer, step 15.2 vs 14.3 ms before):

| Position | step | T=1 | T=2 | T=3 | T=4 | T=5 | T=6 | T=8 |
|---|---|---|---|---|---|---|---|---|
| 2.5k | 15.2 | 17.5 | 21.0 | 24.8 | 27.8 | 31.5 | 35.4 | 42.1 |
| 16k | 15.6 | 18.7 | 22.4 | 27.7 | 31.0 | 34.3 | 38.8 | 45.8 |
| 64k | 18.6 | 21.6 | 26.8 | 34.6 | 38.3 | 42.2 | 49.6 | 56.8 |

With T-query attention only: 2.5k T=5 32.5, T=8 44.8; 16k T=8 47.7; 64k T=8 57.6. Before both (commit
47eb2e6): 16k T=5 38.9, T=8 53.4; 64k T=4 43.3, T=5 50.3, T=8 72.3. Single runs move by ~0.5–1 ms with
GPU heat; `tools/verify_experts_test.py` is the clean A/B for the experts.

Where the excess goes (`groups`), and the next targets:
- **Experts:** at T=5, 16.9 ms vs 5.6 in a step before the per-slot kernels (below; T=8 −3.2 ms).
- **Global attention:** done for the global layers (above; 64k T=8 29.4 → 14.6 ms). The sliding
  layers still run T rows of the decode kernel (2.5k: 2.1 ms at T=5 vs 0.9 in a step).
  **Tried and rejected** (2026-12-03): an `attention_tq`-style MMA kernel for the sliding layers.
  It ran one threadgroup per (split, kv head), with all 3·T rows over the rows' union window
  [pos − 1023, pos + T) of the bf16 ring and rel bias from `rel_bias_t`. Values matched (≤ ½ bf16
  ulp). It was slower everywhere. Synthetic data at position 5000, 40 visits, T=8 build, GPU ms:

  | teff | now (rows kernel + combine) | MMA path (`rel_bias_t` + kernel + combine, 16 splits) | MMA kernel alone, K in halves |
  |---|---|---|---|
  | 8 | 3.47 | 4.58 | 2.75 |
  | 4 | 2.05 | 3.89 | |
  | 1 | 1.38 | 3.24 | 1.78 |

  Of the path, `rel_bias_t` was ~0.7 ms and the combine ~0.9 ms. A 1k window gives
  too little parallel work: 8 heads × ~1031 keys is a few hundred simdgroups of 1–3 blocks. The
  kernel was latency-bound: the score MMAs alone took ~2 ms at teff 8, against ~0.5 for the value
  MMAs (independent accumulators). bf16 K needs 2× the registers of int8. Loading it in two
  64-dim halves cut 3.59 → 2.75 ms. 4 independent score chains (all K tiles loaded first) were
  slower (5.3), and so were 33 one-block splits. On a GPU that overlaps ALU with MMA, or that has
  faster MMA (M3+ / M5), re-test: the design is in this commit's message.
  **Also rejected** (2026-12-03): the rows kernel taking two rows per pass. It loaded K, V and the rel
  projection once for both rows' windows and kept 6 heads of accumulators. Values matched exactly, but it
  was slower at every teff (synthetic, position 5000, 40 visits, GPU ms): teff 1 1.25 → 1.95, teff 4
  2.06 → 3.17, teff 8 3.48 → 4.07 (best of 1/2/4 row groups per split). Twice the accumulators cost
  occupancy, and pairing halves the threadgroups. The loads it saves come from cache anyway: the rows'
  windows overlap in all but one key.
- **Projections:** +2.8 ms at every T (the MMA kernels' fixed cost vs decode's qmv). An 8×8 MMA costs
  the same for 1 row as for 8, so at teff 1 the verify lm_head is 1.41 ms against 0.72 in a step (2.5k,
  `TEFF=1,4 tools/verify_prof.py 8 "" groups`: qkv 3.41 vs 1.86, o_proj 1.41 vs 0.83). **Tried and
  rejected:**
  - A decode-style path inside `qmv_mma2` for small teff (`if (te <= SMALL) {dot16_aff4h rows; return;}`).
    It saved 2.1 ms at teff 1 but nothing at teff 2 or more. Its registers slowed the MMA path, so it
    gave ~0.5% on average. Row 0's logits would also depend on teff.
  - Two dispatches per projection, each exiting early unless teff is on its side. Launch cost (~6.5 µs
    chained) × ~49 extra dispatches per pass cancelled the gain.
  - Where `qmv_mma2`'s time goes (qkv at teff 8, 48 calls, GPU ms; the variants drop parts of the
    kernel, so their outputs are wrong): full kernel 3.79; no loads 2.27; no loads and no MMA 1.16; no
    loads and no unpacking 1.95; empty kernel 0.09; no x loads 2.90; no weight loads 2.97. It is
    ALU-bound at ~2.3 ms (MMA ~1.1, nibble unpacking ~0.3, the rest ~0.8), and the loads only partly
    overlap it. The x loads come from cache, and what limits them is bytes per load instruction, not
    the number of cache lines touched. Other variants, all rejected (2026-12-03):
    - 4 or 8 weight rows per simdgroup (`RT`) instead of 2: slower.
    - Software pipelining (loading the next k step's weights and x before the MMAs): neutral or worse
      (qkv teff 8 3.78 → 3.91–4.04 ms).
    - Loading x so that each lane group reads whole cache lines (`xline`): no change.
    - Half x (`xh16`, half the bytes per x load): −0.7 ms per pass at teff 8, ~0 at teff 4. It needs
      every producer of x to write half, and a weight nibble repack. The lm_head is shared with
      prefill, so the repack is a 230 MB copy.
    - Leaving the fp16 magic number's +1024 in the unpacked nibbles and subtracting 1024·Σx from each
      group's sum (`nosub`): −0.1 to −0.24 ms per pass, but the cancellation flips bf16 outputs (max
      |Δ| 0.06–0.25, against 0 for the other variants).
  - **Kept** (2026-12-03): qkv splits K over 8 simdgroups instead of 4 (`QKV_CFG` `KS` 4 → 8, so each
    threadgroup covers 2 row tiles instead of 4). The qkv calls alone: −0.1 ms per pass at teff 1–4,
    −0.25 at teff 8. Whole passes at 2.5k (`TEFF=1,4 tools/verify_prof.py 8`, two runs each, GPU ms):
    T=8 42.0 / 42.0 → 41.4 / 42.0, teff 4 29.0 / 29.7 → 28.1 / 28.8, teff 1 19.1 / 19.2 → 19.0 / 19.3.
    The sums run in another order. `MASK=1 tools/verify_test.py edit_tool 64`: top-1 1.000 at every T
    (KS 4: 0.975 at T=8, one near-tie row), max |Δ| medians 0.30–0.69 against 0.51–0.80. o_proj and the
    lm_head gained nothing from KS 8.
- **Controllers** (`ctl1`/`ctl2`): cost grows linearly with T. Each row reads the weights again.

### Verify experts: one threadgroup per expert slot (`expert_slots`, `GU_V_*`, `DN_V_*`, 2026-12-02)

With one threadgroup per (token, expert) pair, the verify experts were bound by ALU issue, not memory.
At T=8 (2.5k) they took ~26 of the pass's 43.8 ms: nvfp4 gate/up 14.9, down 7.4, mxfp8 3.2.
Ablations at T=8:
- all pairs on one expert (no extra weight reads): only −0.6 ms;
- no scale decode: −2.0 ms;
- no table unpack: −1.35 ms.

So the fix is to unpack each weight group once for several pairs.

How the kernels work:
- `expert_slots` is one 64-thread kernel. It sorts the T·8 pairs by expert and cuts each expert's pairs
  into slots of at most `CMAX` = 2 pairs.
- Each threadgroup takes one slot, unpacks a weight group once and runs the slot's pairs over it.
- Gate/up loads all pairs' x rows first, then for each row r unpacks gate, dots every pair, then does
  the same for up.
- Down unpacks all R weight groups first, then for each pair loads its h row and runs R dots. The
  opposite order lost at R=4.
- Per pair, the arithmetic and its order are the per-pair kernels'. Outputs are bit-identical on all
  48 layers at T=2..8 (`tools/verify_experts_test.py`).

**Codegen finding (M1 Max compiler):** each pair count needs its own exact compile-time path:
`if (cnt == 1) { constexpr int CC = 1; ... } else { constexpr int CC = 2; ... }`, with the count uniform
per threadgroup. Two simpler designs compiled to code slower than the per-pair kernels:
- a runtime pair loop with row guards;
- padding 1-pair slots with copies of the row.

CMAX 3 and 4 lose: the largest path sets the register count, and with it the occupancy, of every path.

**Configs swept here:**

| Kernel | Config |
|---|---|
| `GU_V_CFG` nvfp4 | 2 simdgroups, R=2 |
| `GU_V_CFG` mxfp8 | 4 simdgroups, R=1 |
| `DN_V_CFG` nvfp4 | 2 simdgroups, R=4, LPR=8 |

LPR must divide I/16 = 72. LPR=16 timed fast only because it skipped rows; a static_assert now rejects it.

**When per-slot runs** (`V_MIN_T`):
- nvfp4 gate/up and down from T=4;
- mxfp8 gate/up from T=6;
- mxfp8 down never wins and stays per-pair.

Below these T most slots hold one pair, and the 2-pair path's registers cost occupancy, so per-slot
ties or loses (T=2 loses).

**Positive scales:** no nvfp4 scale byte in this checkpoint has its sign bit set (0 of 1.27 G bytes).
`Engine.pos_scales` checks this at load. When it holds, e4m3 → half is one shift (`e4m3p`, template
`PS`); a checkpoint with negative scales gets the exact `e4m3s`. The decode-step kernels gain nothing
from it (memory-bound: a 5.08 vs 5.12 ms replay of their nvfp4 expert calls), so they keep `e4m3s`.

**Result:** per verify pass (2.5k), T=4 −0.56 ms, T=5 −1.03, T=6 −1.6, T=7 −2.4, T=8 −3.2. Round cost
in plain steps (`spec.COST`): K=4 2.81 → 2.73, K=5 3.11 → 2.99, K=6 3.43 → 3.25, K=7 3.72 → 3.48.

**On a new Mac:**
1. Re-run `tools/verify_experts_test.py` and re-sweep the per-slot configs (env `GU`, `DN`) and `CMAX`.
2. Set `V_MIN_T` to the smallest T where per-slot wins.
3. A GPU with more registers per thread may take CMAX 3–4.
4. Re-check the codegen finding: a newer compiler may handle the runtime-guard version well.

## Speculative decoding: the loop (`fastink/spec.py`, `fastink/draft.py`)

The server speculates by default (`--spec-k 7`; `--spec-k 0` is plain decode). `SpecLoop` drafts K tokens
with DFlash2 (`Drafter`, 8-bit weights, ~0.75 GB), verifies [anchor, drafts] in one
`Engine.verify(taps=True)` pass and keeps the longest matching prefix plus one. At temperature > 0 each
verify row is sampled and a draft counts only if it equals the sample: exact, since a draft is one token.

Server, prompts 0.6k–3.2k, `tools/server_bench.py PORT 0,1 0,1` (the `tools/cc_prompts.py` conversations,
max 512 tokens, 2 seeds), tok/s, 2026-12-03:
- Dynamic and windowed K are each the mean of two server runs in opposite order, 4 requests per cell.
- Plain decode ran ~8% slower than on 2026-12-02 (63–66 against 68–73 tok/s): a warmer GPU, with the
  desktop in use.

| Prompt | T=0 dynamic | T=0 windowed | T=0 plain | T=1 dynamic | T=1 windowed | T=1 plain |
|---|---|---|---|---|---|---|
| edit_tool (tool JSON) | 109.3 | 92.0 | 66.0 | 94.1 | 75.8 | 62.8 |
| rewrite_file | 90.1 | 75.0 | 64.4 | 93.4 | 83.6 | 63.0 |
| code_write | 95.4 | 90.1 | 63.1 | 93.0 | 72.1 | 62.0 |
| explain | 71.6 | 65.4 | 63.1 | 77.5 | 67.9 | 62.3 |
| bash_tool | 105.4 | 102.3 | 65.3 | 97.7 | 59.7 | 66.2 |
| prose | 62.1 | 56.6 | 63.8 | 59.3 | 59.2 | 63.2 |
| mean | 89.0 | 80.2 | 64.3 | 85.8 | 69.7 | 63.3 |

Temperature 1 (the server's default when a request sets none) accepts fewer drafts. In this table prose
lost ~6% to plain decode at T=1: bad rounds after the fallback re-enters, plus shadow drafts. The table
predates the fallback's re-measured exit ("Fallback to plain steps, re-measured through the server").
At 23.5k context (greedy, windowed K, before dynamic K; `tools/spec_bench.py
long:60000`): 77.6 vs 59.4 tok/s with a cool GPU, 60–62 vs 57–58 in the server right after the 60 s prefill.

- **Device-resident and pipelined.** Building a round's graph takes 8–15 ms of CPU (verify ~7 ms of it);
  a round's GPU time is 25–55 ms. Everything the next round needs (anchor, position, the engine's
  [pos, nb], the drafter's context rows) stays on the GPU, so the CPU builds round r + 1 while round r
  runs (`Engine.verify(ctl=...)`: the kernels read the position from a device array). A synced loop
  ran ~25% slower.
- **Cost per round / plain step** (`spec.COST`; `tools/spec_bench.py code_write`, 0.7k, cool GPU,
  15.1 ms step): K=1 1.86, 2 2.19, 3 2.48, 4 2.73, 5 2.99, 6 3.25, 7 3.48, i.e. a round is
  ~24 + 4·K ms (before the per-slot verify experts: K=4 2.81, 5 3.11, 6 3.43, 7 3.72). Verify is ~80%
  of a K=7 round (T=8: ~42 ms GPU at 2.5k vs a ~15 ms step), so verify's cost per row, not the
  drafter, decides the best K. These include a GPU wake-up and were scaled by 0.92 on 2026-12-04; see
  "Cost model re-measured" below.
- **Heat costs speculation more than plain decode.** After 40–60 s of heavy GPU work (a long prefill),
  plain steps slow 8% (23.5k: 16.8 → 18.2 ms) but K=7 rounds slow 28% (57.7 → 73.7 ms). Verify is
  ALU-bound, decode memory-bound, and the GPU clock drops under sustained load. `COST` was measured
  cool, so on a hot GPU the policy overrates speculation by ~10%. The 23.5k greedy run (adaptive vs
  plain): cool 77.6 vs 59.4 tok/s, after 40 s of matmuls 64.2 vs 54.9.
- **Fallback to plain steps** (`_leave` / `_enter`):
  - Leaving, with dynamic K (the default): when the stint's last 24 rounds (`LEAVE_W`) made < 0.85
    tokens per modelled plain-step cost (`LEAVE_V`). Measured through the server on 2026-12-04
    ("Fallback to plain steps, re-measured through the server").
  - Leaving, with windowed K: when the best K over the last 6 observations makes < 0.95 tokens per
    plain-step cost (`EXIT_V`, at least 4 observations).
  - While plain, a shadow draft runs every 12 steps (draft only, ~0.4 step). Speculation resumes when
    the last 2 observations value it above 1.10.
  - The windowed exit and the re-entry rule came from an offline simulation over recorded acceptance
    traces (6 prompts × T 0/1), where they scored within 1% of the best of ~150 settings. Real runs
    through the server disagreed for the exit: the traces had no thinking and short contexts.
- **Windowed K** (`spec._choose`; `SpecLoop(dynamic=False)`, `INK_SPEC_DYNAMIC=0` in the server; replaced by
  dynamic K below, which keeps it for the fallback's shadow drafts): over the last 6 rounds, each K gets its expected tokens per round
  (a full accept at K_i counts as accepting larger K) divided by `COST[K]`. An EMA of a geometric
  acceptance rate looked better in an offline simulation but lost in real runs: acceptance is bursty,
  so the geometric model picks K too low.
- Spec output equals plain greedy decode except at near-ties: verify's logits differ from a step's by
  the same noise steps have vs mlx-vlm (`tools/verify_test.py`), e.g. top-2 gaps 0.03 and 0.01.
- The first request after a start compiles the drafter's and verify's kernels (~0.3 s more than plain).

**The drafter** (5 layers over K + 1 rows, plus attention to a 2048-row ring of context K/V). With MLX
ops it was dispatch-bound: ~350 small ops, 8.3 ms for K=7. It now runs ~14 kernels per layer (`draft.py`):
- fused elementwise kernels: the two-tap dynamic conv (`CONV_SRC`), conv residual + RMS norm
  (`NORM_SRC`, 192 threads per row), SiLU-mul (`SILU_SRC`); bf16 between projections, no casts;
- attention in 3 kernels: q/k norm + RoPE (`ATTP_SRC`), an 8×8 simdgroup-MMA pass over key splits
  (`ATTQ_SRC`, the verify kernel's design), merge (`ATT2_SRC`). 22 splits for ≤ 4 rows, 8 for more
  (`attend`). 0.08–0.13 ms per layer vs 0.23 for one lane per key and 0.53 for MLX SDPA + concat;
- top-16 per row and the selector's walk as two kernels (~3 ms of MLX ops → 0.28 ms).

K=7: forward 5.2 → 3.0 ms, a whole draft 8.3 → 4.7–5.5 ms (chained), acceptance unchanged
(greedy tokens/round at K=7: code_write 3.96, prose 1.90, edit_tool 4.96). The lm_head over the full
vocab at 8 rows was ~1.4 ms (`qmv_mma2`), ALU-bound here: 8 rows need ~0.7 ms of FMAs, against 0.78 ms
for one row's weight read. It now covers a 32k-token subset (next paragraph).

**Drafter projections** (`draft.q8_mm`, `Q8_CFG`, `INK_DRAFT_Q8`, 2026-12-03). The 30 8-bit projections
per draft (akp, qkv, o, mkp, gu, down × 5 layers; 393 MB at 8 rows) took 2.24 ms chained through
`mx.quantized_matmul`, against ~1.0 ms to read the bytes. The N = 576 conv-kernel projections ran at only
80–90 GB/s. `q8_mm` is `qmv_mma2`'s simdgroup-MMA design for MLX's 8-bit layout. The MMA's k order inside a
64-group is permuted so that a lane's 16 bytes of a weight row hold all 8 steps, and each step's two codes
are bytes p and p + 2 of one word: the same mask-and-magic half2 unpack as 4-bit, exact for 0–255.
- Chained on the drafter's weights, 8 rows, ms for 5 layers, MLX → `q8_mm` (`Q8_CFG` (nsg, RT, KS)):
  akp/mkp 0.068 → under 0.01 (8, 1, 8; within the noise of the glue), qkv 0.252 → 0.226 (4, 2, 2), o 0.196 → 0.102
  (8, 1, 8), gu 0.607 → 0.530 (4, 2, 4), down 0.419 → 0.320 (8, 2, 8). All 30: 2.24 → 1.90 ms. A draft
  at K=7: 3.06 → 2.70 ms; K=3: 2.74 → 2.39.
- Output equals `mx.quantized_matmul` up to f32 summation order (99.9–100% of bf16 outputs identical on
  random weights). `forward_ref()` keeps MLX's path.
- Spec decode at T=1, dynamic K, 384 tokens, seeds 0 / 1, tok/s, MLX → `q8_mm`: edit_tool 90.8 / 85.6 →
  90.9 / 86.3, code_write 99.6 / 84.8 → 100.8 / 86.2, prose 77.8 / 67.0 → 78.3 / 67.7, explain 97.3 / 91.4 →
  97.5 / 92.5. That is +0.9% mean, faster in all 8 runs. Tokens per round unchanged except one prose run
  (155 → 156 rounds).
- Overfit: `Q8_CFG` was swept on M1 Max. The large N = 576 split (KS = 8) is an occupancy fix for a
  32-core GPU. On another GPU, re-sweep the configs and A/B `INK_DRAFT_Q8=0`.

**Draft vocab** (`draft.SUB`, `INK_DRAFT_VOCAB`, `fastink/draft_vocab.npy`, 2026-12-03; FR-Spec style).
The drafter's lm_head and top-16 cover only the 32768 most frequent token ids, plus the 58 special
tokens (32824 columns). The ids are ranked by count over the venv's site-packages .py/.md/.rst/.txt
files (`tools/draft_vocab.py`: ~8k files, 48M tokens, 46008 distinct ids). `Drafter` gathers those rows
of the target's 4-bit head once (43 MB), and the walk maps columns back to token ids, so `pcb`/`scb` and
the drafts keep real ids. Ties still go to the lowest id, because the columns are in id order. Drafts never
propose an id outside the subset, so only the speed changes, never the output.
- Coverage of the target's own T=1 tokens (6 cc_prompts × 3 seeds × 384): 99.06% at 32k (code and tools
  99.2–99.9%, prose 96.3%), 99.41% at 49k (every id the corpus saw), 96.0% at 16k. Token-id order
  covers only 55% at 32k: this vocab's ids are not in frequency order. The misses are rare English words
  (" lamp", " dusk"), CJK, Gujarati and Arabic, which the drafter rarely gets right anyway.
- Head + top-16 + walk at K=7: 1.72 → 0.33 ms (head 1.37 → 0.19). `HEAD_CFG` stays best for the subset
  (other shapes 0.19–0.57 ms). Top-16 chunks of 1024 instead of 2048 (`CH_SUB`): 0.077 → 0.052 ms.
- Spec decode at T=1, dynamic K, 384 tokens, seeds 0/1, tok/s full → 32k (→ 49k):
  | prompt | full | 32k | 49k |
  |---|---|---|---|
  | edit_tool | 87.7 / 82.6 | 90.3 / 85.8 | 89.9 / 85.2 |
  | code_write | 94.9 / 81.9 | 99.8 / 85.1 | 99.7 / 85.0 |
  | prose | 74.5 / 65.8 | 77.8 / 67.0 | 77.3 / 68.0 |
  | explain | 94.0 / 88.7 | 97.0 / 91.4 | 96.9 / 91.0 |
  That is +3.55% mean at 32k and +3.4% at 49k. Tokens per round only changed on prose: seed 1 went
  2.08 → 2.02 at 32k and 2.04 at 49k; code_write seed 0 went 3.76 → 3.80.
- Overfit: the gain is the head time a smaller vocab saves, and it is large because the 8-row head is
  ALU-bound on M1 Max. On a GPU with more ALU per byte, re-time the full head before trusting 32k. The
  corpus is code- and docs-heavy: for mostly non-English or prose traffic, rebuild the ranking from that kind
  of text, or set `INK_DRAFT_VOCAB=0`.

Measure the drafter **chained** (each call waits for the previous one, as in the loop). A benchmark that
queues many independent calls lets their small kernels overlap. Picking attention splits that way chose
4 splits at 8 rows, the slowest chained choice.

Tried and rejected for the drafter:
- `mx.compile` of the draft: 18 ms per chained call vs 4–5.5 eager (cause not found; queued calls
  looked ~3% faster). Compiling `add_context`: no gain (0.6–0.8 ms either way).
- 4-bit drafter weights: 0.15–0.2 ms faster per draft but 1–5% lower acceptance (prose 1.79 vs 1.88).

### Drafter context per conversation (`DRAFT_RINGS`, `INK_DRAFT_RINGS`, 2026-12-04)

The drafter attends to the target's features at the last 2048 positions: its context ring, 43 MB. A
prefill only computes rows for the positions it runs; rows before them come from earlier requests in
the same conversation. With one ring, any request from another conversation (Claude Code's auto-mode
classifier, a subagent, a title) overwrote it. The next main turn then rebuilt only the rows of its new
message and drafted from a mostly empty context.
- Measured by an independent reviewer through the server (`rewrite_file`, `explain`, T=1, 384 tokens,
  seeds 0–1). The main turn after a side request decoded 9–20% slower than the same turn before it:
  94.0 → 85.6, 99.7 → 79.5, 122.8 → 102.2, 108.1 → 81.5 tok/s. Controls without the side request stayed
  within 1%.
- `Worker._pick_ring` keeps up to `DRAFT_RINGS` = 3 rings and swaps array references, with no copy.
  It picks the ring whose token sequence covers the most of the prompt's last 2048 positions, up to
  where the prefill resumes. Failing that, it takes an empty ring, a new one, or the least recently used.
- The same test with 3 rings: 95.0 → 104.2, 84.8 → 84.0, 110.5 → 110.5, 91.3 → 89.0 (a different
  reply length).
- Not hardware-specific. The cache budget counts the rings as they are allocated (`mem_budget` measures
  active memory). On a Mac with less memory, `INK_DRAFT_RINGS=1` restores one ring.

### Dynamic K (`SpecLoop(dynamic=True)`, the default, 2026-12-03)

Every round drafts kmax = 7 tokens and builds verify at T = 8. The GPU then picks how many drafts to
check (`spec.TEFF_SRC`, one thread). It does not wait for the CPU, so the pipelining above is kept:
- Each draft's acceptance comes from the drafter's confidence u (`draft.top16_walk`'s `conf`: −ln(1 − the
  pick's share of the selector walk's 16-way softmax)) through a calibrated table. The table depends on the
  model and drafter, not the hardware (MODEL.md).
- Expected tokens: E(k) = 1 + Σ_{j≤k} Π_{i≤j} acc_i.
- It takes the k with the largest E(k) − λ·cost(k), where cost(k) = `COST[k]` (`COST0` for k = 0; 1.50 since 2026-12-04, was 1.63)
  plus `MASKED_ROW` for each masked row, and λ = the loop's recent tokens per plain-step cost (48 rounds;
  `LAM0` = 1.2 before 8).
- `Engine.verify` gets ctl = [pos, nb, teff = k + 1], and rows from teff on exit early:
  - the expert slot table, and each expert threadgroup (`_PAIR_GATE`);
  - the router, controllers, global attention (`_ATT_PRE`, `attention_tq`), `_attn_combine`, the
    expert combine, the mixes and the K/V conv chain;
  - sliding attention gets no threadgroups for them, and the 4-bit projections load the last active
    row's x in their place (see "Masked threadgroups" below).
  Their logits are garbage, but finite. `n` is clamped to k.

**What a masked row costs** (`MASKED_ROW` = 0.03 plain step in the cost model. Measured: 0.045 before
the "Masked threadgroups" change below, 0.03 after it, 0.011–0.016 after "Row-loop kernels". The model
keeps 0.03, see there. Table: `tools/mask_cost.py`, edit_tool end, 2.5k context, 14.36 ms step, GPU ms,
before the "Masked threadgroups" change):

| active rows | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| real T-row pass | 17.18 | 20.95 | 26.95 | 28.23 | 32.84 | 35.66 | 39.49 | 42.20 |
| T=8 pass, rest masked | 21.84 | 24.81 | 27.27 | 30.89 | 34.29 | 38.87 | 39.24 | 41.92 |

These runs had ±1 ms of noise (k=7 masked came out below real). Masking only the experts left
~0.085 step per row.
- **At depth:** at first, masked rows got dearer with context: 0.06 step per row at 20k, 0.08–0.10 at 40k,
  0.10 at 60k. A masked T=8 pass cut to one row cost 13.4 ms more than a real T=1 pass at 60k.
  - The cause was `attention_tq`, which ran every query row over the whole context.
  - Now a simdgroup whose 8 (row, head) query rows are all masked returns first (`8·qt ≥ 3·teff`; the
    kernel has no barriers), so the pass does a real T=teff pass's attention work.
  - After that change, masked rows cost 0.04–0.05 step at 2.5k, 20k and 60k (median of k = 1..7).
- **Masked threadgroups were not free** (2026-12-03). Kernel groups of a T=8 pass masked to one row vs a
  real T=1 pass (`verify_prof.py`'s `groups`, 2.5k): 22.3 vs 17.3 ms. The two largest pieces:
  - **Sliding attention, +1.16 ms** (2.09 vs 0.93 ms over 40 visits). The kernel ran one threadgroup per
    (split, row, kv head): 448 of its 512 threadgroups only returned. Each one still reserves its
    ~7.7 KB of threadgroup memory at launch, so occupancy limits how fast they drain (~29 µs per
    call). Now `attention_t` (bf16 caches) runs `ATT_ROW_GROUPS` = 2 threadgroups per (split, kv
    head), each looping over rows rg, rg + 2, … below teff (`_att_rows_src`). Masked rows get no
    threadgroups, and rows are computed exactly as before (bit-identical, `array_equal` over 1600
    calls at T = 1..8, teff 1/3/T, 600 and 2.5k context).
    Time over 40 visits (ms):

    | teff | 1 | 2 | 3 | 5 | 8 |
    |---|---|---|---|---|---|
    | one threadgroup per row | 2.89 | 2.76 | 2.75 | 3.09 | 3.97 |
    | 2 row groups | 1.67 | 1.66 | 2.33 | 3.03 | 3.74 |

    1 row group was faster at teff 1 (1.62) but 6.28 at teff 8; 4 and 8 gave back the teff 1 gain.
  - **qkv projection, +0.96 ms.** `qmv_mma2` has every threadgroup read all T rows of x, so at T=8
    those loads are most of its memory traffic. Its 8×8 MMA costs the same for 1 or 8 rows. Now
    masked rows load the last active row (`TE`: ctl given with teff; duplicate addresses within a
    simdgroup). Active rows are bit-identical (MMA columns are independent). qkv 48 calls −0.4 ms,
    o_proj −0.25 ms at teff ≤ 4; lm_head and teff = 8 unchanged.
  - Both together (T=8 pass masked to k, old and new kernels interleaved in one process, edit_tool
    prompt, GPU ms, medians of 3):

    | k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
    |---|---|---|---|---|---|---|---|---|
    | 2.5k before | 21.80 | 24.51 | 27.43 | 30.89 | 33.95 | 36.96 | 40.54 | 42.28 |
    | 2.5k after | 20.01 | 23.14 | 26.67 | 29.50 | 33.14 | 36.44 | 39.65 | 41.96 |
    | 20k before | 24.26 | 28.23 | 31.55 | 34.75 | 38.13 | 41.58 | 44.52 | 47.00 |
    | 20k after | 22.49 | 26.06 | 30.71 | 33.86 | 37.04 | 41.26 | 44.75 | 47.80 |

    That is ~0.015 step less per masked row, so `MASKED_ROW` 0.045 → 0.03. (`mask_cost.py` alone is
    too noisy for this: single runs moved by ±1 ms.)
  - End to end (`tools/spec_bench.py PROMPT 384`, `KS=-7 DYN=1 TEMP=1 SEED=0,1`, tok/s, seeds 0 / 1,
    before → after, with `MASKED_ROW` 0.03): edit_tool 84.1 / 79.2 → 86.1 / 81.6, prose
    71.0 / 62.0 → 72.5 / 64.9, long:60000 (23.5k) 82.7 / 63.5 → 83.3 / 65.4. Mean +2.6%.
  - Tried first and rejected: re-sweeping the sliding kernel's NSG and keys per split per T. The best
    config differs by T (T=8: NSG 8 / 512 keys −0.4 ms; T=1–2: +0.3 ms), and a per-T config would make
    row t's value depend on T.
- **What a masked row still pays for:**
  - the projections' MMA work, which is the same for 1 or 8 rows;
  - global attention: T=8 takes `attention_tq` (0.54 ms over 8 visits at k = 1 vs 0.17 for T=1's
    `attn_split_qg8`), and a simdgroup with one active row runs all of its 8 (row, head) rows
    (3 heads × T rows packed into simdgroups of 8);
  - kernels that still launch one threadgroup per row, at k = 1 vs a real T=1 pass: the prep kernel
    +0.31 ms, the slot table +0.14, the second controller +0.18, the expert combine ~+0.4
    (`mask_prof`, 2.5k). The row-loop kernels among them were fixed next (below).
- **Row-loop kernels and mix stop at teff** (2026-12-03). Four kernels loop over all T rows inside
  one threadgroup, or write every row. The row loops are serial, so their masked rows cost about as
  much as real ones. Changes:
  - **K/V conv chain (`prep_t`).** It now stops at teff. It also loads every row's projection and
    the conv weights before its first store. The conv state is written through a `const_cast`
    pointer that may alias the inputs, so any load after a store waits for that store.
    - The preload covers all T rows, not just those below teff. Bounding it by teff made the loads
      wait for `ctl`, which cost +0.1 ms at teff 8.
    - Masked rows write no K/V and no conv state. Their cache slots keep older, finite values.
    - Stopping at teff without the preload (`MASKED_PREP`, the first try) measured ±0.2 ms, within
      noise: every row's loads still waited for the previous row's stores.
  - **Expert combine (`COMBINE_SRC`).** The same preload-then-store order. Masked rows write zeros
    and read nothing.
  - **Slot table (`SLOTS_SRC`).** It now loops only over active pairs: a runtime row bound, with
    the 8 pairs of each row unrolled. A fully runtime-bounded pair loop was not unrolled and
    doubled the teff 8 cost (0.47 → 0.94 ms).
  - **Mix (`mix_t`, `ctl`).** Masked rows return at once and write zeros, but only to the outputs
    the caller reads (`zero=`). The zero stores are most of what a masked mix row costs, measured
    over 73 calls at M8/1:
    - zeros in all 3 outputs: 0.85 ms;
    - zeros in the outputs read: 0.76 ms;
    - no stores at all: 0.65 ms. Rejected: uninitialized rows would flow into qkv and attention.
    Taps stay finite: they read `x` at visit boundaries, which the expert combine zeroes, and the
    final mix's `normed`, which is zeroed.
  - Active rows are bit-identical: `verify_test.py MASK=1` gives the same output as before, and an
    `array_equal` dump of 16 masked passes plus 4 steps found 0 non-finite values in any row.
  - Kernel groups, old → new, ms per T=8 pass masked to teff (2.5k, medians of interleaved runs):

    | teff | 1 | 2 | 8 |
    |---|---|---|---|
    | prep_t (40) | 0.37 → 0.15 | 0.36 → 0.15 | 0.40 → 0.27 |
    | combine (48) | 0.36 → 0.22 | 0.38 → 0.25 | 0.58 → 0.52 |
    | slots (48) | 0.37 → 0.08 | 0.41 → 0.22 | 0.47 → 0.52 |
    | mix (73) | 0.87 → 0.76 | 0.87 → 0.73–0.80 | 0.81 → 0.90 |

  - Whole pass (GPU ms, 3 interleaved runs): teff 1 20.2 → 19.45, teff 2 23.4 → 22.75, teff 3
    27.3 → 26.8, teff 5 33.8 → 33.3, teff 8 42.75 → 42.9 (noise ±0.3).
  - `mask_cost.py`: median 0.011 step/row at 2.5k and 0.016 at 32k (was 0.03).
  - End to end (`tools/spec_bench.py PROMPT 384`, `KS=-7 DYN=1 TEMP=1 SEED=0,1`, tok/s, seeds 0 / 1,
    `MASKED_ROW` 0.03; same tokens and rounds before and after): edit_tool 86.7 / 81.7 → 87.0 / 82.2,
    code_write 94.9 / 81.3 → 95.5 / 81.7. That is +0.5%. A round is ~39 ms, and at a mean verified K of
    3.5 the pass saves ~0.5 ms of it.
  - `MASKED_ROW` 0.015, the measured value, picks smaller k (mean K 3.5 → 3.3) and measured 86.2 / 81.1
    and 94.9 / 82.4: a mean of 86.15 against 86.6 at 0.03. That is within noise but not better, so
    the model keeps 0.03. `COST` comes from real T=k rounds and leaves out per-round costs a T=8
    masked round has, such as the drafter's 8 rows. A higher masked-row charge stands in for them.
- **Why it pays.** An offline simulation on recorded rounds (6 prompts × 400 rounds, T=1) scored the
  windowed K at 1.169 tokens per plain-step cost. The confidence choice at fixed kmax = 7 scored:
  - 1.353 with free masked rows;
  - 1.314 at 0.02 step per masked row;
  - 1.212 at 0.09;
  - about 1.27 (+8–9%) at the first measured 0.045, ~1.30 (interpolated) at the current 0.03.

  The windowed K averages acceptance over 6 rounds, while the drafter's confidence says which round
  will run long. A CPU-side kmax picked from recent rounds scored the same as a fixed 7 at small
  per-row costs.
- **Measured** (`tools/spec_bench.py PROMPT 384`, `KS=-7 DYN=0,1`, tok/s; plain decode 65.8–67.6):

  | Prompt | windowed, T=1 seeds 0 / 1 | dynamic, T=1 seeds 0 / 1 |
  |---|---|---|
  | code_write | 74.4 / 67.4 | 74.1 / 68.7 |
  | edit_tool | 72.1 / 70.8 | 84.6 / 76.1 |
  | explain | 78.1 / 77.7 | 81.6 / 80.5 |
  | bash_tool | 65.7 / 63.6 | 65.0 / 77.5 |
  | rewrite_file | 88.7 / 77.5 | 96.3 / 89.2 |
  | prose | 67.5 / 61.9 | 70.5 / 63.6 |

  - Mean at T=1: 72.1 → 77.3 tok/s (+7%).
  - Before commit "Sampling: fused Gumbel-max", spec_bench's T=1 sampler turned u = 1 into +inf noise
    for ~1 in 2^24 tokens: a uniformly random token at ~1.2% of positions. Both policies drew the same
    noise, so the comparison stands, but the T=1 rows understate tok/s (see "Sampling"). The server
    sampled with `mx.random.categorical` and was not affected.
  - Greedy, code_write 256 tokens: 87.3 → 93.6 tok/s.
  - Dynamic K verifies 3–4 drafts on average, against 5–6 for the windowed K, at nearly the same
    tokens per round.
  - At T=1 the bench samples with Gumbel noise keyed by (seed, position), so both policies draw the same
    text until a verify-vs-step near-tie. That happened after 22–123 tokens.
- **At depth** (`tools/spec_bench.py long:60000 192` / `long:150000 192`, `KS=1,...,7,-7 FBS=0 DYN=1,0`,
  greedy, 2026-12-03). The fixed-K round cost in plain steps (COST) barely moves with context. The step
  slows down, while verify's T-query attention reads K/V once, so the ratios hold:

  | context | plain tok/s | COST K=1..7 (plain steps) | best fixed K | windowed K | dynamic K |
  |---|---|---|---|---|---|
  | 0.7k–3k (`COST` before 2026-12-04) | — | 1.86 2.19 2.48 2.73 2.99 3.25 3.48 | | | |
  | 23.5k | 56.2 | 1.81 2.21 2.48 2.82 3.14 3.43 3.76 | 77.5 (K=7) | 80.2 | 83.8 (+49%) |
  | 62.5k | 48.8 | 1.78 2.25 2.49 2.76 3.18 3.40 3.57 | 62.8 (K=4) | 61.4 | 66.9 (+37%) |

  At K ≥ 5, the costs at depth were 3–8% above `COST`. Part of that is heat (the large-K runs come
  last), so `COST` stays one table for all contexts.
  An independent review on 2026-12-04 timed dynamic rounds at 61k by drafts verified (k = 0..7, built
  at K = 7, plain steps): 1.47 1.67 2.01 2.21 2.39 2.69 2.87 3.05. The model (`_cost`: `COST[k]` plus
  0.03 per masked row) says 1.71 1.89 2.16 2.40 2.60 2.81 3.02 3.20. That is 12–14% high at k ≤ 1,
  7–8% at k = 2–4 and ~5% above. Prose runs at low k, so its modelled value reads low; the fallback's
  exit threshold absorbs that ("Fallback to plain steps, re-measured through the server").
- **Temperature.** `ACC_T1` holds E p(d) at T=1 and `ACC_GREEDY` holds P(d = argmax). The server uses
  the greedy table for temperatures ≤ `GREEDY_TABLE_BELOW` (0.5), the nearer of the two. Temperatures
  in between were not measured. top_p/top_k sharpen the distribution, so the T=1 table errs low.
- Exactness does not depend on the tables or the costs: they only change which k is checked.
- **Rejected: speculative sampling at T=1.** This would sample drafts from the selector walk
  (q = softmax(walk scores / τ) over the 16 candidates) and accept them with min(1, p/q).
  - Offline estimate on the same prompts, best-K tokens per plain-step cost:
    - exact match (current): 0.93–1.16;
    - speculative sampling, τ 0.5–1.5: 0.94–1.22, i.e. +0–5% (code_write 0.96 → 0.99,
      explain 1.16 → 1.20, edit_tool 1.16 → 1.19, prose 1.02 → 1.04).
  - It needs a residual-distribution resample and a sampling walk. The measured overlap per position,
    Σ min(p, q) over the 16 candidates, came out about equal to the exact-match acceptance. Sampling the
    drafts has little to gain.
- **Rejected: prompt lookup (n-gram copy drafts, 2026-12-04).**
  - The test: `spec.lookup_shadow`, run offline on a spec run's round log (`tools/spec_bench.py`
    `LOOKUP=1`; `INK_LOOKUP_SHADOW=1` in the server's log line). At each round's anchor it finds the
    latest earlier occurrence of the last 3 tokens and proposes the up to K tokens that followed. It
    then compares accepted tokens with the drafter's.
  - Results at T=1, 512 tokens, seeds 0 / 1 (drafter → best of both per round → lookup in place of the
    draft when its suffix match is ≥ 10 tokens):
    - rewrite_file: 438 / 477 → 470 / 509 (+7%) → 432 / 477;
    - edit_tool: 425 / 445 → 430 / 452 (+1–2%) → 423 / 429;
    - code_write: 512 / 512 → 514 / 521 → 506 / 509.
  - A Claude Code session through the test server: the oracle gains +7.8%, the ≥ 10 rule +1.0%.
  - The drafter sees the context, so it already drafts the copyable spans. Lookup wins only on rounds
    nobody can pick in advance.
  - Taking both needs tree verify (two branches), i.e. ~4 more verify rows per round (+25–30% round
    cost) for ≤ 7% more tokens on rewrite-type turns. Rejected; no device path.
  - This is not hardware-specific. Revisit only with a drafter that has no context features.

### Cost model re-measured; online cost estimation rejected (2026-12-04)

`SpecLoop` now times each round (wall time between consecutive reads: the round's GPU time, since the
CPU builds the next round meanwhile) by the drafts it verified, and plain steps outside shadow drafts.
The request log line shows "X ms/round (CPU build b, wait w)" and "Y ms/step"; `SpecLoop.times()`
compares them with `_cost`. That found two things.

- **Every "cool" spec_bench number included a GPU wake-up.** `PAUSE` slept 10–12 s without the server's
  keep-alive ticks and without wired memory. So the first command of each measured run waited
  0.25–0.45 s for the GPU (see "GPU power-down between requests"). That is 8–15% of a 256-token run.
  The bench now wires memory and ticks every 0.5 s while it pauses, as the server does.
  - code_write 256, greedy: plain 66.9 → 70.8 tok/s, dynamic K 105.3 → 115.6 tok/s.
  - The first round of a run: 350–370 ms → 60–125 ms.
  - Speedup ratios from before this date are roughly fair, since both sides paid the wake-up once. The
    absolute tok/s are low, and spec's more so, being shorter runs.
- **`COST` was 8–11% too high, with the right shape.**
  - Fixed K, re-measured (14.1 ms step): K=1 1.67, 2 1.99, 3 2.23, 4 2.50, 5 2.68, 6 3.00, 7 3.20.
  - Ratios to K=7: 0.52 0.62 0.70 0.78 0.84 0.94, against the old table's 0.53 0.63 0.71 0.78 0.86 0.93.
  - Dynamic rounds by drafts verified k = 0..7 (built at K=7, plain steps): 1.52 1.78 2.04 2.23 2.49
    2.66 2.97 3.14. The model said 1.84 2.04 2.34 2.60 2.82 3.05 3.28 3.48.
  - The dynamic choice takes the largest E(k) − λ·cost(k), with λ = tokens per modelled cost, so
    scaling every cost leaves it unchanged. The scale only moves the fallback: EXIT_V 0.95 meant
    leaving speculation at ~1.03 real tokens per plain step. (Later that day the dynamic exit became
    24 rounds at 0.85: "Fallback to plain steps, re-measured through the server".)
  - `COST` and `COST0` × 0.92, A/B with the fallback on (`KS=-7 FBS=1 DYN=1 TEMP=1 COSTSCALE=1,0.92`,
    384 tokens, seeds 0–4, tok/s):
    - prose: 73.1 72.3 72.7 78.5 69.9 → 73.0 73.5 76.4 77.1 68.7 (mean +0.6%; plain 71.2);
    - bash_tool: 78.1 87.9 78.5 90.4 97.4 → 78.0 97.9 94.3 90.5 97.3 (mean +5.9%; plain 71.6).
    - The scaled table stays in speculation more (bash_tool seed 2: 5 shadow drafts, not 12). Some
      pairs diverged after a near-tie (seed 2 at token 90), so part of the gain is different text.
      No pair lost more than 1.8%.
  - Prompts that rarely fell back in this bench (code_write, edit_tool) didn't see the scale. Through
    the server, with thinking, they did fall back (edit_tool: 153–297 plain steps per reply).
- **Heat changes the scale, not the shape**, so online estimation has nothing to correct.
  - code_write T=1 seed 1, cool vs after 40 s of matmuls (`HEAT=40`, both before the bench fix):
    plain step 14.45 → 16.11 ms (+11%); rounds by k = 1..7: +11 +13 +13 +17 +17 +15 +14%.
  - A per-request online estimate of the per-k cost (`rt`) would track the same ratios, and the
    choice ignores scale. It would also be noisy, with 1–30 rounds per k in a request.
  - What heat does move is the fallback's break-even. At +2–6% of the round time relative to a step,
    that is within the noise of the thresholds.

On a new Mac:
1. Re-measure `COST` with `tools/spec_bench.py` (FBS=0, fixed K; the "plain" column). Keep the GPU
   cool between runs (PAUSE), or the large K look worse. Use the dynamic run's "round time by drafts
   verified" line to check the shape, and A/B a uniform scale with `COSTSCALE` and the fallback on. Re-measure `MASKED_ROW` with
   `tools/mask_cost.py` (median step/row), then confirm a change end to end with spec_bench: on the
   M1 Max the measured 0.015 did no better than 0.03 (see "Row-loop kernels"). A GPU where a masked row costs much less would let kmax go
   above 7 (TMAX 8 in `kern_t.py`). Re-sweep `ATT_ROW_GROUPS` at teff 1 and 8 (it trades masked-row
   cost against full-T speed through occupancy), and check `MASKED_X` on and off.
2. Re-run the fallback simulation; the more ALU per byte the new GPU has, the cheaper a verify row and
   the larger the best K.
3. Re-sweep the drafter's attention splits (`attend`, S) chained, `_NTG`, and `HEAD_CFG` (shared with
   verify).
4. On an M2 or later (native bf16, more ALU), check whether the 8-row lm_head is still ALU-bound, and
   A/B `INK_DRAFT_VOCAB` (0 / 32768 / 49152) with spec_bench ("Draft vocab").
5. Re-sweep `draft.Q8_CFG` per projection (chained, the drafter's own weights, 8 rows) and A/B
   `INK_DRAFT_Q8=0` with spec_bench ("Drafter projections").

### Fallback to plain steps, re-measured through the server (`LEAVE_W`, `LEAVE_V`, 2026-12-04)

An independent review found that the fallback was costing speculation on code. Dynamic K left after
6 rounds (at least 4) made < 0.95 tokens per modelled cost. That window is shorter than acceptance's
bursts, and 0.95 sat at break-even: the model overstates low-k rounds (Dynamic K, "At depth"). Coming back takes two good shadow drafts, one per 12 plain steps.

**Method.**
- The test server with `POST /admin/spec`, rotating arms per request, with a plain reference
  (`{"draft": false}`) among them (see "Heat").
- OpenAI endpoint, thinking medium, T=1, seeds 0–2. A seed gives the same text in every arm until a
  near-tie (`gumbel_sample` is keyed by position).
- Prompts:
  - the `tools/cc_prompts.py` conversations (0.6–3.2k);
  - the fastink sources as a 61k system prompt, with:
    - a code question (replies of 100–200 tokens that end in a tool call);
    - a long design overview in prose;
    - the prose conversation's story.
- Up to 1536 tokens per reply.
- Variants were patched in at runtime by a test launcher.

tok/s over 3 seeds. One table per run, since heat differs between runs.

| Run 1 | plain | old exit (6 rounds, 0.95) | no fallback | 24 rounds, 0.95 |
|---|---|---|---|---|
| 61k code question | 56.2 | 79.9 | 89.0 | 89.0 |
| edit_tool (2.5k) | 66.4 | 84.1 | 91.8 | 92.4 |
| explain | 70.5 | 101.7 | 110.6 | 108.9 |
| 61k prose overview | 48.6 | 51.6 | 53.8 | 51.5 |
| story, 0.6k | 65.8 | 63.6 | 57.4 | 61.6 |

| Run 2 | plain | no fallback | 24, 0.95 | 24, 0.90 | 24, 0.85 (shipped) |
|---|---|---|---|---|---|
| 61k prose overview | 48.7 | 54.0 | 51.4 | 52.0 | 52.6 |
| story at 61k | 49.3 | 47.5 | 48.2 | 49.2 | 49.3 |
| story, 0.6k | 66.5 | 59.6 | 63.8 | 62.0 | 63.0 |

Run 3, the shipped code (`spec.py` constants, no runtime patch), the `cc_prompts` conversations, up to
1024 tokens:

| Run 3 | plain | default (24, 0.85) | no fallback |
|---|---|---|---|
| bash_tool | 72.6 | 93.5 | 83.0 |
| code_write | 65.2 | 102.8 | 80.3 |
| edit_tool | 67.3 | 94.3 | 96.1 |
| explain | 69.8 | 108.1 | 107.5 |
| prose | 64.5 | 66.8 | 66.7 |
| rewrite_file | 70.7 | 113.3 | 113.2 |

- In the 13 pairs that produced the same text, the default was within 1% of no fallback (geomean
  +0.4%, range −0.5% to +2.1%). It left speculation in 5 of 18 replies, 4 of them for 14–20 steps.
- code_write seed 0 and bash_tool seed 2 diverged at a near-tie, so their gaps (+33%, +27%) come from
  different text.
- Overall: 1.36× plain for the default and 1.28× for no fallback. Earlier that day, on the same
  prompts, the old exit made 1.26× and no fallback 1.30×.

**What the runs show.**
- **The old exit left code replies early.** On the 61k code question it ran 3.6–3.9 tokens per round
  and still took 18–39 plain steps out of 130–200 tokens (−11%). With a 24-round window it never left.
- **Prose at depth is worth speculating.** On the overview a round took 40.8 ms against a 20.1 ms
  plain step (2.03 steps) for 2.1–2.3 tokens: ~1.12× plain. The model put the round at ~2.2–2.4 steps,
  so the window kept dipping below 0.95 and the old exit spent 860–880 of 1536 tokens in plain steps.
- **Some fallback is still needed.** With none, the story lost 10% to plain at 0.6k and 4% at 61k
  (1.75 tokens per round at 1.95 and 1.76 steps). Text with even lower acceptance would lose more:
  dynamic K's floor is a k = 0 round, ~1.5 plain steps for one token (−33%).
- **24 rounds at 0.85:**
  - the same as no fallback on code and tool calls (it never leaves them);
  - −3% on the long overview;
  - +4–6% on stories, at plain decode's speed at 61k.
  - 0.85 in modelled units is ~0.93–0.95 real tokens per plain step at the low k that prose runs at.
- Claude Code never sends short-context prose: its system prompt is ~20k tokens. The 61k rows are what
  matters for it, and they put the shipped rule within 3% of the best arm on every case.

**Hardware dependence.** The break-even sits where tokens per round equal the round's cost in plain
steps. `LEAVE_V` is in modelled-cost units, so it moves with `COST`, and the modelled-vs-measured gap
at low k (masked rows, `MASKED_ROW`) sets how far below 1 it must sit. On a GPU where verify rows are
cheaper relative to a decode step, speculation wins on more text and a lower threshold may pay.

**On a new Mac:** after re-measuring `COST`, run the same A/B through the server. Arms:
- the default;
- `POST /admin/spec {"fallback": false}`;
- `{"draft": false}` as the plain reference.
Interleave them per request, on code replies and long prose at 20–100k context. `LEAVE_W` and
`LEAVE_V` are module constants in `spec.py`. `INK_SPEC_FALLBACK=0` turns the fallback off for a server.

### Sampling (`kern_t.gumbel_sample`, 2026-12-03)

GPU ms per part of a spec round (edit_tool, 2.5k context, `tools/round_prof.py`, chained):

| Part | ms |
|---|---|
| draft (K = 7, with confidences) | 2.61 |
| verify, T = 8 at teff 1 / 4 / 8 | 19.1 / 28.8 / 42.2 |
| server row sampler, T = 1, `mx.random.categorical` (8 rows) | 0.39 |
| same with top_p 0.95 (argsort over 201k) | 1.64 |
| drafter `add_context` (8 rows) | 0.27 |

- The sampler for plain temperature sampling (no top_p, no top_k) is now one kernel. Each row takes
  argmax(logits / T + G). G = −log(−log u), with u hashed from (request seed, the row's position,
  token). That is exact sampling from softmax(logits / T). The kernel skips rows past teff and runs
  in ~0.03 ms for 8 rows, so it saves ~0.36 ms per round (~1%). The chi-square of 200k draws over
  64 tokens is 48–79 at df 63, over 10 seeds and temperatures.
- A position gets the same noise in every pass that samples it. That's fine: a row after a round's
  first mismatch is never emitted and decides nothing. The plain steps in `SpecLoop._plain` use the
  same sampler (1 row). The request's `seed` drives it through `mx.random`.
- **Use 23 bits for u.** With 24 bits, `float(h >> 8) + 0.5` rounds to 2^24 for the top value. Then
  u = 1 and G = +inf: a uniformly random token in ~1.2% of 201k-token rows. That bug was in
  `tools/spec_bench.py`'s sampler until this commit.
- spec_bench at T=1 with the new sampler (edit_tool, 384 tokens, dynamic K): 104.8 / 110.3 tok/s for
  seeds 0 / 1, 4.04 / 4.18 tokens per round. Plain decode was 67.9 tok/s.
- top_p / top_k still go through MLX ops: 1.64 ms per round with top_p. Port them to the kernel if a
  client sends them.
- Not hardware-specific. The split (16 threadgroups of 1024 per row) was flat from 8 to 96 on the M1 Max.

## GPU power-down between requests (`--gpu-keepalive`, `KEEPALIVE_EVERY`, 2026-12-02)

When the GPU has been idle for a few seconds, M1 Max powers it down, and the next command waits
~200-230 ms for it to come back (a decode step: 19.5 ms awake, 213-248 ms after 8-10 s idle). The
idle time before power-down varied between runs: 1.5 s ticks failed to prevent it in one test, while
in another 4 s ticks prevented it and 6 s ticks didn't. Claude Code's gaps between requests (the client
running a tool, the user typing) are almost always longer than that, so every turn paid it.

The server's worker, while idle, runs a tiny kernel every `KEEPALIVE_EVERY` = 0.5 s for
`--gpu-keepalive` seconds (default 600) after the last request. The first step after a gap then costs
~30-40 ms more than a warm one (the clocks ramp back up over a few steps) instead of ~200+. Server
time to first token on a 4k follow-up after 4 s idle: 905 → 641 ms (median of 5). The ticks keep
the GPU powered but at low clocks; the power cost is small and stops after `--gpu-keepalive` s.

The ticks only work with wired memory (`--wired-gb`, on by default). Unwired, a decode step after
4 s idle still took 300–370 ms with a tick every 0.5 s, although the ticks kept the GPU awake (a tiny
kernel: 3 ms instead of 35 ms). The model's buffers had gone cold too, not only the GPU (2026-12-04).
A benchmark that idles must therefore do both, as `tools/spec_bench.py` now does. The penalty starts
between 1 and 2 s of idle (unwired: +30–75 ms over 0.25–1 s, +265–390 ms from 2 s on).

On a new Mac: `tools/gpu_wake.py 10 6,4,2,1,0.5` shows whether its GPU powers down, after how long,
and what waking costs. If it doesn't power down, use `--gpu-keepalive 0`.

## Client-side choices (Claude Code)

These don't depend on hardware, but they were chosen *because* this Mac is slow at long prefill:
- Thinking effort capped at medium (`--max-effort`).
- Hoisting Claude Code's environment message ahead of the first prompt so it gets checkpointed (commit 6f7970f).
- `CLAUDE_CODE_DISABLE_TERMINAL_TITLE=1`.

Considered and rejected: keeping the KV of the tokens the server generated, so the next request
(which re-sends the assistant turn) skips prefilling it. `anthropic_api.py` renders history without
thinking blocks (so a turn renders the same every time it is re-sent), so the re-rendered assistant
message doesn't match the generated tokens and the cache can't be reused past the start of the turn.
What the server does instead is prefill the re-rendered reply while the client is idle ("Prefilling
the reply ahead").

Auto mode (CLAUDE_CODE.md, "Auto mode"): Claude Code gives each classifier request 60 s, and the
classifier prompt (~34k tokens) takes ~65 s to prefill cold here (~500 tok/s). So the first check
after the prompt changes always times out once, and Claude Code falls back to other versions of the
prompt for the rest of the session. One of them differs ~220 tokens before the end of the system
prompt. The "near" checkpoint (`prefix_cache.NEAR_GRID`) lets it resume ~1.6k tokens back instead of
at 0: 4.2 s instead of another 60 s timeout, which denied the action (2026-12-04). A Mac that prefills
the 34k cold in under ~55 s wouldn't hit the timeout at all; the checkpoint costs ~170 MB per long
system prompt either way.

Not a hardware choice, but found in the same work: `--anthropic-effort` (the effort for
`/v1/messages` requests that send no `thinking` field) defaulted to medium until 2026-12-04. Claude
Code's main requests always set thinking, so only the classifier fallback hit it: it thought for
~1k tokens before a one-word answer (~28 s here). The default is now `none`, as on the Anthropic API.

On a much faster machine, the effort cap is the one to reconsider.

## Stock engines on this Mac: llama.cpp and mlx-vlm (2026-12-05)

The README's Speed section compares fastink with stock llama.cpp (build 12825, Unsloth's UD-Q4_K_M GGUF)
and stock mlx-vlm 0.8.1 (the same MLX checkpoint as fastink). The measurement method is listed there, and
the data is in `bench/2026-12-05-engines/`. This section keeps what the runs taught about this Mac.

**Memory is what ends the other engines' lines, not speed.** Peak wired memory was 25–26 GB for every
engine. fastink kept 2.8 GB or more available up to 200k and never grew swap. The others ran out of
headroom in different ways:
- **llama-server's RAM prompt cache** (`--cache-ram`, default 8192 MB) holds past prompts as host memory
  next to the 16.6 GB model and the KV cache that `-c` reserves at start. On 32 GB it swapped once a few
  long conversations were cached: at 24k after a run of shorter prompts, and at the second 48k prompt on
  a fresh server (watchdog stops at swap +3.4 and +3.0 GB). `--cache-ram 0` fixes this, and prefill,
  next-turn and decode speeds are the same with it. The server still reuses the conversation in its slot.
- **llama.cpp in a replayed session** (with `--cache-ram 0`, `-c 65536`) grew swap by 2 GB over turns
  8–15, 30k–55k. Available memory fell to 1.1 GB and compressed memory rose from 0.5 to 3.3 GB, while
  the engine's resident size and wired memory stayed flat. Single 60k prompts in the same run grew no
  swap, and memory came back once the session ended. The cause wasn't found. The charts count swap from
  a session's first turn, so this run stops at turn 12 (44k). With an 8-bit KV cache the same session
  finished at 55k without growing swap, and that run is the session chart's llama.cpp line (below).
- **llama.cpp at 96k** (`--cache-ram 0`, `-c 98304`) ran all three prompts, at the edge:
  - Reserving the 96k KV cache at start pushed 0.9 GB into swap before any request.
  - Each prompt then grew swap by 0.2–0.6 GB, and available memory fell to 1.1 GB, just above the
    watchdog's 1 GB.
  - Prefill was 59 tok/s (27 minutes per prompt) and decode 13 tok/s. fastink did the same prompts in
    4 minutes at 54 tok/s.
- **mlx-vlm's prefill step** (`--prefill-step-size`, default 2048) runs out of GPU memory (Metal
  "Insufficient Memory") between 10k and 12k tokens. After that the server answers every request with a
  500 until it is restarted. With step 512 it reached 60k (229 tok/s) and ran out at 96k.
- **mlx-vlm's prefix cache** (`APC_ENABLED=1`) on its own ran out of GPU memory at 16k. With step 512, it
  refused a session turn at 39k as over its prefill memory budget.

**A full disk turns swapping into kills.** The data volume had about 20 GB free. mlx-vlm's prefix cache
spills to disk (`APC_DISK_PATH`, default limit 20 GB) and wrote 15 GB. Then swap could not grow,
memorystatus killed llama-server twice ("killing largest compressed process"), and the watchdog and the
power telemetry died on ENOSPC. That first looked like a llama.cpp memory problem. Those runs were
discarded and re-run. From then on, `APC_DISK_MAX_GB=8` was set, the cache directory was deleted after
each run, and the watchdog also stopped a run if free disk fell under 4 GB. Before any memory-heavy run,
check `df -g /System/Volumes/Data`.

**llama.cpp settings that matter on M1 Max:**
- **Flash attention:** `llama-bench` with it off prefills 10–20% faster (207 against 188 tok/s at 2k;
  166 against 137 at 8k deep) but decodes more slowly at depth (20.6 against 22.4 tok/s at 8k). The
  server runs used `-fa on`.
- **DSpark drafter** (`--spec-type draft-dspark`, `--spec-draft-n-max 3`): 55% of drafts accepted,
  2.7 tokens per round (median), yet agent decode fell from 22.9 to 16.4 tok/s. So a draft-and-verify
  round costs about 3.7 plain steps here. fastink's verify pass ("Speculative decoding: the verify pass",
  above) is what makes speculation pay on this GPU.
- **`-c` reserves the whole KV cache at start**, so it was sized per run: 32768, 65536 or 98304.
- **8-bit KV cache** (`-ctk q8_0 -ctv q8_0`, with `--cache-ram 0 -c 65536`), as fastink's k8v8 cache:
  - Prefill was the same as with the default 16-bit cache: 125, 105 and 94 tok/s at 32k, 48k and 60k.
  - Decode was 7–8% slower: 17.1 against 18.6 tok/s at 60k.
  - Wired memory peaked at 25.0 GB against 26.1, and available memory stayed at 1.8 GB or more,
    against 1.1.
  - The replayed session ran all 15 turns to 55k without growing swap, where the 16-bit cache had
    grown it by 2 GB.
  - On 32 GB it is the better llama.cpp setting for long agent sessions.

**mlx-vlm without a prefix cache** re-prefills the whole conversation each turn: 13.5 s for a follow-up at
4k, against 1.6 s with `APC_ENABLED=1` and 0.5 s for fastink.

## Moving to a new Mac: checklist

1. Run `./serve.sh` and check the startup line `wired limit X GiB`. On any Mac other than an
   M1 Max with 32 GB, the server also prints a one-line note pointing here (`server.py`
   `TUNED_FOR`); update that tuple once the steps below are done.
2. Raise `--cache-gb` to fit memory: roughly the working set − 16 GB weights − 4 GB headroom − a few GB.
3. If the new GPU has native bf16 (M2+), re-run `tools/fp16_prefill.py` and pick the prefill dtype.
4. With ≥48 GB, try `--prefill-chunk 2048` with `tools/chunk_trace.py`.
5. Run the no-model checks in the README (`tools/band_attn_test.py`, `tools/prefill_ops_test.py`,
   `tools/prefill_moe_test.py`, `tools/prefix_cache_test.py`, `tools/kv_grow_test.py`): a new GPU
   generation can change Metal compiler behaviour.
   Re-sweep the decode kernels (table above), see where a step's GPU time goes with
   `tools/profile_decode.py`, and compare with `tools/decode_ab.py`;
   `tools/decode_attn_bw.py` shows how close global attention runs to the new Mac's read bandwidth.
   Re-sweep the prefill kernel's `WM`/`BK`/`NS_KEYS` with `tools/band_attn_test.py bench`.
   Re-sweep the prefill MoE kernel's `BM`/`NF`/`WN` with `tools/prefill_moe_test.py bench`, after
   `tools/mma_bench.py` (if ALU work overlaps MMAs on the new GPU, the rejected MoE variants in
   "Prefill MoE kernel" are worth retrying).
6. Re-run `tools/attn_ctx_sweep.py` for the attention split shapes, and `tools/tq_attn_test.py` with
   a few kps values for the verify pass's `tq_splits` and the T threshold in `Engine._layer_t`. If the new
   GPU has more registers per thread or a separate MMA unit, retry threadgroup-staged tiles there
   (rejected on M1 Max, see "T-query global attention"). Re-tune the verify experts with
   `tools/verify_experts_test.py` (`CMAX`, `GU_V_CFG`/`DN_V_CFG`, `V_MIN_T`; see "Verify experts").
   Re-sweep the verify projections' `QKV_CFG`/`O_CFG`/`HEAD_CFG` in `kern_t.py` (`KS` 4/8 for qkv and
   o_proj, `RT`) with `TEFF=1,4 tools/verify_prof.py 8`, and check `MASK=1 tools/verify_test.py`.
   `tools/mma_bench.py` part 3 compares half and float MMA operands: if half is faster there, retry
   half Q and P fragments in `attention_tq` ("T-query global attention").
7. Re-measure speculative decoding's `COST` and re-check its settings ("Speculative decoding: the
   loop", "On a new Mac"). Then A/B the fallback through the server with `/admin/spec` ("Fallback to
   plain steps, re-measured through the server").
8. Run `tools/gpu_wake.py` to check whether the GPU powers down when idle and set `KEEPALIVE_EVERY`
   or `--gpu-keepalive` from it ("GPU power-down between requests").
9. Time one auto-mode check with an empty cache (CLAUDE_CODE.md, "Auto mode"). If it no longer hits
   the 60 s timeout, update that section; see "Client-side choices".
10. Record a few days of real use with `--telemetry` and compare with the M1 Max's recording
   (`tools/telemetry_report.py`): how hot the GPU gets, how far its clock drops, and whether long
   sessions slow down ("Heat"). Check that the sampler's sources work there (`sampler.log` names any
   that don't); the SMC sensor keys differ between chips.
