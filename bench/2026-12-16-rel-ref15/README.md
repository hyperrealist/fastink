# rel-ref15: a stock reference past the depth stock generate fits (release item 15), 2026-12-16

Registered before any run of these scripts.

## Why

The release claims exact execution at 524,288 tokens against stock mlx-vlm 0.8.3 (greedy, BF16 K/V, the same oQ4e
weights). *[Note, 2026-12-17: this was the aim when the plan was written. v0.0.1 claims exactness at 8,192 and
32,768 tokens only; see Amendment 3, "Scope today".]* On this Mac, stock `generate` runs out of memory past about 32k. Its indexer tail adds about 16–19 KB per
token of context to every chunk (mtp0 smokes, Dec 9: a 25.95 GB peak at 32k, out of memory at 64k). So the usual
check, stock against ours with equal hashes, stops at 32k.

**The design is in the scratchpad plan; this is the short form.** *[Note, 2026-12-17: that plan was a private working
file and is not published. This README is the registered plan.]*

`ref_driver.py` runs stock's own modules **one layer at a time**:
- For each layer l = 0..39:
  - every prompt chunk, at generate_step's bounds (2,048 tokens, up to N − 1), goes through the layer's module
    `__call__` (stock's prefill path);
  - then the last prompt token and each teacher-forced generated token go through
    `Qwen4ExpBatchInvariantForward._layer` at T = 1 (stock's decode path, which generate_step's `_step` takes).
- The head (`_hyper_connection` of the mixer, then `_linear` of lm_head) runs last, over the T = 1 positions.
  logprobs = logits − logsumexp and token = argmax, as in stock `_step`.

Only one layer's weights and state are alive at a time. The residual between layers is a list of per-chunk bf16
arrays: 8.56 GB at 522,240 tokens.

**Inputs that stock derives from its own state are taken from stock:**
- generate_step's kwargs come from `get_input_embeddings` on the whole prompt.
- position_ids are captured by calling stock's `LanguageModel.__call__` in generate_step's order (every chunk with the
  prompt kwargs, the last token with them, then decode with none). It runs on stub caches that carry only the offset,
  with the inner model and `_batch_invariant_decode` replaced by recorders.
- Masks come from stock's builders. They are called on the first layer of each kind's own cache at the same pre-chunk
  state that stock builds them from. Anything other than None or a string stops the run.

What the driver changes is when arrays are evaluated and which layers are alive. No compiled function spans a layer
boundary, and the residual stays in its own dtype. So the arithmetic should be the same, and stage A tests exactly
that.

**What it gives.**
- The reference's logprobs at every generated position.
- *Token equality:* if the reference's argmax equals our token at every position, stock greedy generation would have
  produced our sequence. Teacher forcing with tokens equal to the argmax is free-running generation, by induction.
- *Bitwise equality:* our engine's logprob hash equals the reference's at every position (needs engine runs that
  record h16; stage C).

## Stage A: validate the driver against stock generate (this registration)

**Arms.**
- S is `stock_gen.py`: stock `load` + `stream_generate`, greedy, G = 256.
- L is `ref_driver.py`, teacher-forcing S's tokens.

**Prompt.** The first D tokens of e2a's 522,240-token prompt (the mlx-vlm source corpus,
`corpus[5000:5000 + 522,240]`, sha b6a472c9…). The full prompt's sha is checked in both arms.

**Depths and order.** D = 8,192 and 32,768. The order is S 8k, L 8k, S 32k, L 32k. L needs S's tokens, so the order
cannot be reversed. Each arm is its own process (`run.sh`: dropcache, the 25.2 GiB start gate, memwatch), with stock's
default MLX buffer limits and no fastq4 import.

**Predictions.**
- **A1.** L's logprob hash equals S's at all 256 positions at each depth (512/512). L's argmax equals S's token at
  all 256 positions at each depth.
  - *Refuted by* any difference. Then L is not a bitwise reference: find the first differing layer at 8k before using
    it. Meanwhile the fallback is token equality with margins, disclosed.
- **A2.** S at 32k completes. Its peak was 25.95 GB on Dec 9.
  - *If it runs out of memory,* both arms run at 24,576 instead, disclosed.
- **A3 (information, predicted).** L's MLX peak is at most 4 GB at 32k.
  - The scaling to 512k is extrapolated from the per-layer peaks: residual 16.4 KB/token, plus about 17.5 KB/token
    of indexer transient in the deepest chunks, plus about 2 GB fixed, which is about 21–23 GB at 522k.
  - L's time per layer is recorded.

**Dropped runs.** A crash or a memwatch stop is rerun once and reported. Nothing else is dropped.

**Analysis.** `cmp.py L_D.jsonl S_D.jsonl` at each depth. It reports hashes equal, tokens equal, the first difference
and the smallest reference margin.

## Next stages (registered separately, after stage A)

- **B.** Engine runs that record h16 of each step's logprobs on the same prompt prefixes: 128k, 256k, 384k, then 512k
  (e2a's tokens). Run through the release path where it can be hooked (the session's `lp_hook` on the plain path).
- **C.** The driver at those depths, teacher-forcing the engine's tokens. This is the comparison itself. The
  128k/256k/384k runs are also the driver's memory ladder before 512k. If the extrapolated peak at 512k exceeds
  about 24 GB, stock's indexer tail is replaced with fastq4/qsaidxpf.py's row blocks (the same ops on 128 query rows
  at a time). That substitution is checked against pure stock where both fit, and disclosed.

## Scope

A claim from this reference reads: "bitwise-equal logprobs (or equal tokens, with margins) against stock mlx-vlm
0.8.3 arithmetic, run layer by layer, at depth D on this prompt". Depths past 32k rest on stage A plus the argument
that the driver calls the same stock functions with the same shapes and offsets. That argument is not a measurement
past 32k, and the claim says so.

## Files

| File | What it is |
|---|---|
| `ref_driver.py` | the layer-streamed reference |
| `stock_gen.py` | stage A's stock arm |
| `run.sh` | one arm, one depth |
| `cmp.py` | the comparison |
| `raw/<run>/` | S_D.jsonl, L_D.jsonl, mem_*.jsonl, runlog.txt, *_cmp.json |

## Amendment 1 (2026-12-16, after the first stage A chain; before the L reruns)

**What ran (chain `raw/a1`, in the registered order).**
- S 8k: completed. 257 tokens, TTFT 28.3 s, MLX peak 24.34 GB, no swap.
- L 8k: stopped at the position capture, before any layer ran (exit 1, `AssertionError: ('bif', 1, 'module')`).
- S 32k: completed. 257 tokens, TTFT 95.4 s, MLX peak 25.27 GB, peak wired 26.0 GB, least available 1.8 GB, swap-outs
  unchanged. **A2 holds.**
- L 32k: stopped at the same assertion.
- cmp.py compared nothing (no L step rows).

**The cause: the driver's decode path was wrong for this model, not stock's.**
- The design assumed that stock's T = 1 calls go through `Qwen4ExpBatchInvariantForward`. They don't here.
- Qwen3_5 `LanguageModel.__call__` takes that path only when `_supports_batch_invariant_decode()` is true. For
  Qwen4-Exp, that needs `supports_optimized_affine_head(lm_head)`, which accepts 4, 5 or 8 bits. This checkpoint's
  lm_head is 6-bit affine (config `quantization["language_model.lm_head"]`), so the check is False. The driver's
  `loaded` row recorded `bif_supported: false`.
- So stock decodes every T = 1 call through `Qwen4ExpModel.__call__`: the same module path as the prompt chunks.
- The capture assertion (each call must reach the recorder the driver will replay) caught it before any arithmetic.

**Fix (ref_driver.py; the only change).**
- Capture: the last prompt token and the decode calls must reach the module recorder (`_call("module", 1, ...)`).
- Decode, per layer: the masks come from `Qwen4ExpModel.__call__`'s builders: `_create_qwen4_exp_attention_mask` for
  attention (was qwen3_5's) and `_create_qwen3_5_ssm_mask`. The call is `layer(h, inputs, mask=m, cache=c,
  position_ids=P)`, as in `Qwen4ExpModel.__call__` (was `BIF._layer`).
- Head: `hyper_connection_mixer(h)` (the module, as `Qwen4ExpModel.__call__` returns it), then
  `project_logits(., lm_head, 1)` (as Qwen3_5 `LanguageModel.__call__`), then `[:, -1, :]` and logprobs as stock
  `_step`. It was BIF's `_hyper_connection` and `_linear`.
- Nothing else changes: prompt, chunk bounds, positions, layer streaming, rows.

**Reruns.**
- L 8k and L 32k run again into `raw/a2`, teacher-forcing the tokens in `raw/a1/S_D.jsonl`. The S runs stand: the
  stock arm is unchanged.
- This is the drop rule's one rerun for a crash. The cause was found first, and the fix is above.
- The `raw/a1` L files (start, loaded and prompt rows only) are kept.

**Predictions.** A1 and A3 are unchanged. A2 is settled: it holds.

**Consequence for the design.** The `BatchInvariantForward` note in "Why" and the docstring described a path that stock
does not take for this checkpoint. Stages B and C use the module path, and so does the engine's exactness argument:
our gates compare against stock `generate`, which takes it.

## Amendment 2 (2026-12-16): stage A results; stages B and C registered (before any B or C run)

### Stage A results (chain `raw/a2`: L 8k, then L 32k, each teacher-forcing `raw/a1/S_D.jsonl`; both rc 0)

| # | Result | Verdict |
|---|---|---|
| A1 | 8k: logprob hashes equal 256/256, tokens equal 256/256. 32k: 256/256 and 256/256. No difference at any position | holds |
| A2 | (Amendment 1) S 32k completed, MLX peak 25.27 GB, no swap | holds |
| A3 | L's MLX peak 3.074 GB at 32k (2.288 at 8k), under 4 | holds |

- `cmp.py` output: `raw/a2/A_8192_cmp.json`, `raw/a2/A_32768_cmp.json`. Swap-outs 43,740 before and after both runs.
- L's time: 48.1 s at 8k, 118.7 s at 32k (S's TTFT was 28.3 and 95.4 s).
- **Ties.** The reference's smallest top-2 margin is exactly 0 at both depths: p 181 at 8k (ids 198 and 369), p 21 at
  32k (5423 and 18014). *[Note, 2026-12-17: these are the first ties only (`cmp.py` reports the first smallest
  margin). There are 8 in all: 8k p181 and p202, 32k p21, p51, p64, p67, p85 and p163, each taken as the lower id by
  both arms; see `../2026-12-17-rel-v001/README.md`, Exactness.]* Both arms took the lower id, as `argmax` does. A tie in bf16 logprobs is decided by
  arithmetic down to the last bit, so token equality "with margins" would be no evidence at those positions. The
  claim stays bitwise.
- Memory model for stage C, from the two L runs (computed): peak ≈ 2.03 GB + 32.0 KB per prompt token, so about 6.2,
  10.4, 14.6 and 18.7 GB at 131k, 262k, 393k and 522k. That is under the 24 GB at which the qsaidxpf substitution
  would be needed. The ladder checks it before 522k.

### Stage B: the release engine with logprob hashes (`eng_h16.py`, launcher `run_e.sh`)

- `fastink.server_q4.Worker(models/qwen4-ext-il, 524,288, the server's options, --elastic)` in-process, with the
  release environment (rel-e2 `run_b.sh`'s). One fresh greedy request of G = 256 tokens on the first D tokens of
  e2a's prompt (the same prefixes as stage A; sha checked).
- `spec_on = False` (plain decode), and each slot's `lp_hook` hashes every sampler call's logprobs. This forces a
  host copy per step, so the timings are not release timings.
- The elastic planner picks the gear from the memory it reads, as in release use. Expected (computed from
  `fastq4/elastic.py` at 5.6–6.4 GiB available after the load): R or O k 19 at 131k, O k 16–17 at 262k, k 13–14 at
  393k, k 10 at 522k. So both gears and three pool sizes are covered.
- `fastq4/elastic.py` has one change since e2b1: a continued conversation's rounded K/V plan is capped at the worker's
  `max_ctx` + 64 rows (rel-grid's README). These are fresh requests, which are never rounded, so it does not apply
  here.

### Stage C: the reference at those depths (`run.sh L D 256 bc <E_D.jsonl>`)

`ref_driver.py` at its Amendment 1 version, teacher-forcing the engine's tokens (the done row's `toks`).

### Order

First B at 8,192 and 32,768 (both resident, gear R): a smoke test of `eng_h16.py`. Each is compared with stage A's
reference run at its depth (`cmp.py raw/a2/L_D.jsonl raw/bc/E_D.jsonl C_D`; `cmp.py` writes its json next to the
reference, so these two land in `raw/a2`). That comparison is valid while the engine's tokens equal S's, which
`cmp.py` reports; on a token difference, C reruns L on the engine's tokens. Then B 131,072, then C 131,072; then B and
C at 262,144, at 393,216, and at 522,240. Each run is its own process with
dropcache, the 25.2 GiB gate and memwatch, and there is a 30 s pause between runs. Results go to `raw/bc`. The order
interleaves so a failure shows at the shallowest depth first. A comparison that fails does not stop the ladder: the
later depths run for information.

### Predictions

- **B1.** Every engine run completes with no swap (swap-outs unchanged) and with at least 1.2 GiB available
  (memwatch). *If not:* the reserve rule (RESERVE 2.0) and a rerun, disclosed.
- **B2.** At 522,240 the engine's 256 tokens equal e2a's first 256. Their SHA-256 over int64, computed from
  `rel-e2/raw/e2a/out.jsonl`, starts c0d08de6183685d3. A different gear and the plain path give the same tokens.
- **C1 (the claim).** At each depth the reference's logprob hash equals the engine's at all 256 positions, and the
  reference's argmax equals the engine's token at all 256 (1,536/1,536 of each over the six depths, 8k and 32k
  included).
  - *Refuted by* any difference. Then the bitwise claim does not hold at that depth. Report the first differing
    position, token equality and margins, and find the first differing layer before any release claim names that
    depth.
- **C2.** The reference's MLX peak is within ±15 % of the model above: 6.2, 10.4, 14.6, 18.7 GB.
  - *Stop rule:* if the 393k peak is over 21 GB, stop before C at 522k and register the qsaidxpf substitution.
- **C3.** No swap in any reference run.
- Information: engine prefill times against the prefill model (3.235 s per 2,048-token chunk resident, 3.890 in the
  pool gears, plus 4.816 µs × depth); reference times (estimated from stage A's per-layer times: about 6, 13, 23 and 38
  min).

### Analysis

`cmp.py raw/bc/L_D.jsonl raw/bc/E_D.jsonl C_D` at each depth, plus B2's token SHA check (`b2check` in the chain log).
Dropped runs: a crash or a memwatch stop is rerun once and reported.

## Amendment 3 (2026-12-17, after the first stage B runs; before the reruns)

**What happened.** The first stage B runs (`raw/bc`, E_8192 and E_32768) stopped after 3 tokens with the engine's own
error "gate timed out on step seq 10: its rows were wrong". The hook had recorded 3 steps. Position 0 matched the
reference (h16 and token). Position 1's logprobs were wrong: top logprob -1.5 with a 1.625 margin at 8k, where the
reference has 0.0 and 14.0.

**Cause.** The harness, not the engine. mlx-vlm builds step k+1 before it yields token k. The session's sampler, and
so `lp_hook`, runs while step k is being built. Step k's n-gram rows are gated on token k-1, and the host publishes
that row only when token k-1 is yielded. The hook forced step k's logprobs to the host at once. So the GPU gate
waited for a row the host could not publish until the hook returned. It timed out, and step k computed on the wrong
rows. The controller then refused to emit the next token, as designed. The release path has no hook, so it is not
affected. The error shows that the gate check catches a wrong row.

**Change (`eng_h16.py` only).** The hook keeps each call's `(lp, off)` lazy. When it is called for step k, it hashes
step k-1, whose row was published when token k-1 was yielded. After `submit` returns, the steps still pending are
hashed if their position is below the number of yielded tokens. The step built after the last token is never
forced. The hashed bytes and fields are unchanged.

**Second change, from the v0.0.1 release decisions of 2026-12-17.** The predictor data files are not distributed
in v0.0.1. The public default is `--predictor none` (pool gear: on-demand expert loads). So the engine arm runs with
`server_q4.NO_PREDICTOR` in place of the rt8_lmap assets. At 8k and 32k the planner starts and stays in R, all
resident, where no predictor runs. The run's `loaded` and `elastic` rows record the gear.

**Scope today.** The release asks for exactness at 8,192 and 32,768 only. The 131k-522k rungs of the ladder are
deferred, not dropped. Runs go to `raw/bc2`, and `cmp.py raw/a2/L_D.jsonl raw/bc2/E_D.jsonl C_D` compares each with
stage A's layer-streamed reference L. That comparison is valid while the engine's tokens equal stock S's, which
`cmp.py` reports. The `raw/bc` runs stay as recorded. They are three, not two: after E_8192 and E_32768 had failed, the chain had
already started E_131072 (`raw/bc/E_131072.jsonl`, `mem_E_131072.jsonl`). It loaded the model and wrote its prompt
and `pre` rows, and was stopped by hand about 37 s later, before any token, once the hook fault above was found. Not
used: it would have failed the same way, and 131k left the scope today.
