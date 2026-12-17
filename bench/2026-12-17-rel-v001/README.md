# rel-v001: v0.0.1 release validation (2026-12-17)

Validation of the v0.0.1 release candidate (engine freeze a14b7b7 plus the launcher files `serve_q4.sh` and
`scripts/q4_run.py`, a byte copy of `bench/2026-12-06-qwen4-speed/q4_run.py`). Written before any run. Each
configuration runs once. Each result is a clearly labelled preliminary measurement, not a distribution.

Configuration: the public path. `serve_q4.sh` (or `server_q4.Worker` in-process with the same options), `--elastic`,
`--max-ctx 524288`, two slots, `--predictor none` (the public default: the pool gear loads routed experts on demand,
LRU). Same machine as every earlier run: M1 Max, 32 GB, macOS 26.x, AC power. Environment `.venv-qwen4`
(requirements-qwen4.txt). Model: mlx-community/Qwen4-35B-A3B-oQ4e-mtp at revision 1818a053, prepared by
`scripts/prepare_qwen4.py` (the manifest is `scripts/qwen4_manifest.json`). Launcher rules: one model process,
dropcache, the 25.2 GiB start gate, memwatch (+0.5 GB swap stops a run).

## 1. Order (priority from the release directive)

1. `smoke.sh s1`: the public launcher on port 8091 and four HTTP requests (`client_smoke.py`). Three go to
   /v1/chat/completions: Q1, the same Q1 again, and Q2. One goes to /v1/messages with Q1. Then SIGTERM.
2. Exactness at 8,192 and 32,768 tokens: `rel-ref15/run_e.sh D 256 bc2`, compared by
   `rel-ref15/cmp.py raw/a2/L_D.jsonl raw/bc2/E_D.jsonl`. See rel-ref15 Amendment 3.
3. `longctx.py` at 131,072 (section 3).
4. `longctx.py` at about 522k: prompt plus reply at most 524,288 (section 3).
5. A same-day oMLX comparison only if time is spare. Not registered here; it would get its own amendment.

## 2. Predictions

### 2.1 Smoke

- **S1.** The server loads and serves. Each request returns non-empty text that answers the question. Q2 contains
  "391".
- **S2.** The repeated greedy Q1 gives the same text as the first. The second request takes the restore path, and
  rel-session shows that path is exact.
- **S3.** The OpenAI and Anthropic answers to Q1 are the same text, if both render the same chat (effort none).
  This is information, not a gate: the two dialects may render different templates.
- **S4.** No swap-outs. The server stops on SIGTERM.

### 2.2 Exactness (the claim's definition, from rel-ref15)

- **X1.** At each of 8,192 and 32,768:
  - the engine's bf16 logprob vector hashes (h16) equal the layer-streamed stock reference's at all 256 positions;
  - the engine's tokens equal the reference's argmax at all 256.
- **Scope.**
  - The prompt is a prefix of the mlx_vlm 0.8.3 corpus (e2a's construction), untemplated, greedy.
  - The engine runs on the plain decode path (spec off), in the R gear at these depths.
  - The reference is stock mlx-vlm 0.8.3 with bf16 KV, through the layer-streamed driver L. Stage A showed L equal
    to stock stream_generate at these depths.
- **Refuted by** any difference. Then the bitwise claim is withdrawn at that depth. The first differing position is
  reported, and the release documents only token-level results where they hold.

### 2.3 Long context (`longctx.py`)

Prompt: one user turn, templated by the server's chat dialect (OpenAI, effort none). It holds:

- a document built from mlx-vlm 0.8.3's own `.py` files (public, pinned; sorted, concatenated, cut to the target
  token count);
- a passphrase sentence inserted at 37 % of the document: an adjective, an animal and a 4-digit number, drawn with
  seed 17;
- a closing question: give the passphrase on the first line, then write a technical overview of about 300 words of
  what the code does and how it is organised.

Greedy, max_tokens 1,024 at 131k and 2,000 at 522k. Spec (MTP head) as the server sets it for fresh greedy requests.

| # | Quantity | 131k prediction | 522k prediction | Basis |
|---|---|---|---|---|
| L1 | Retrieval: the passphrase string in the reply | yes | yes | none at depth on this needle; prior long-context use |
| L2 | Gear | R (all resident), MTP head | pool, k about 10 | E0 (R at 128k), e2b1 (pool k 10 at 522k) |
| L3 | Prefill (TTFT) | 210-260 s | 1,300-1,450 s | E0 573 tok/s at 128k; e2a 1,367 s, e2b1 1,335.5 s |
| L4 | Decode tok/s | 55-68 | 22-30 (point 26) | E0 65.6 (MTP, 128k); e2b1 30.18 with rt8_lmap; E3-final rt8_lmap / none about 1.18 at share 0.3 (short contexts, so a guess at 522k) |
| L5 | Swap-outs over the run | 0 | 0 | e2a, e2b1 |
| L6 | Process SSD writes | < 10 MB | < 10 MB | e2a 8 KB (the inference loop writes nothing) |
| L7 | Process SSD reads | < 30 GB | 3.5-4.5 TB | R: the model once; pool: every chunk reads the routed experts it misses (e2a 3.98 TB) |
| L8 | Peak footprint (GB) | 24-27 | 24.5-26.5 | e2a 25.37 |

**Refuted.**
- L1 fails: report it as is. Retrieval is a demonstration, not an exactness claim.
- L5 fails: 522k is not a supported claim without swap. Say so, and give the largest depth that ran clean.
- L3 or L4 outside its range: report the number and explain it if possible. It is not a gate.

Recorded:
- the chat-template token count and the prompt SHA-256;
- the reply text and its token SHA-256;
- TTFT, decode rate, ITL percentiles, MLX peak;
- the process footprint peak and disk bytes read and written (proc_pid_rusage);
- vm_stat swap-outs before and after;
- the least available memory (memwatch);
- the elastic events, and offload2's run counters in the pool gear (hits, misses, reads, stall);
- the GPU name, the macOS and MLX versions, the git HEAD and the source hashes.

## 3. What is reused from before the freeze (historical, labelled as such)

- **E0 gear speeds** (289badc): exact in every gear at 8k and 128k. The freeze changed only the predictor default and
  the elastic install path. E0's R gear has no predictor, so its numbers hold for the release's R gear. Its pool-gear
  numbers used other predictor arms and are not reused as release numbers.
- **e2a / e2b1** (3c56a60, 4131aa0): 522k with rt8_lmap. Historical. The release figure at 522k is this run's
  (predictor none).
- **rel-session** (exact restore and live paths) and **rel-server** (server behaviour): code paths the freeze did
  not touch.

Runs not used: none so far.

## Amendment 1 (10:07 UTC, after s1 and s2, before s3)

- **s1** (10:05) did not run. `serve_q4.sh` started `scripts/q4_run.py -m fastink.server_q4`, but `runpy` put
  `scripts/` on `sys.path`, not the repository root, so `fastink` was not found. Fix: `serve_q4.sh` exports
  `PYTHONPATH` with the repository root. No engine file changed. s1's log is in `raw/s1/runlog.txt`.
- **s2** (10:06) ran the registered client. An OpenAI request without `reasoning_effort` renders the chat template's
  default (thinking at "high"). An Anthropic request takes the server's default effort ("none"). Q1 over OpenAI spent
  most of its 160 tokens thinking, and its content stopped mid-sentence. The client recorded only `content`, so S3
  compared a thinking reply with a non-thinking one.
- **Client change** (`client_smoke.py`): OpenAI requests send `reasoning_effort: "none"`, and `reasoning_content` is
  recorded too. **s3** runs this client. s2 stays as recorded, and both are reported.
- **Documentation item.** The OpenAI endpoint's default effort differs from the Anthropic endpoint's. This is
  disclosed in the release README. The server is frozen, so it is not changed for v0.0.1.

## Results (measured, 2026-12-17, one run per configuration)

### Smoke (`raw/s1`, `raw/s2`, `raw/s3`)

- **s1 did not run** (Amendment 1: the launcher could not import `fastink`). Fixed in the launcher; no engine change.
- **s2** (registered client): the server loaded (7.6 s) and served all four requests; Q2 answered "391"; the repeated
  Q1 gave the same text as the first. The OpenAI Q1 rendered the template's default thinking mode and stopped at its
  160-token limit; S3's comparison was therefore not like for like (Amendment 1).
- **s3** (amended client, `reasoning_effort: "none"`):
  - S1 SUPPORTED: four non-empty answers; Q2 is "391".
  - S2 split. The repeated Q1's text equals the first (108 tokens, SUPPORTED). It did **not** take the restore path:
    the server sent it to the idle second slot as a fresh prompt ("slot 1 fresh at 0", `cached_tokens` 0), so the
    registered "restore path" part is REFUTED. Q2 and the Anthropic Q1 did restore 13 shared tokens from slot 1. A
    repeated identical prompt not reusing its own cache is a performance issue, not a correctness one; it is listed as
    a known limitation (compare ANOMALIES X12).
  - S3: the OpenAI and Anthropic answers to Q1 are the same text (108 tokens).
  - S4 SUPPORTED: swap-outs 43,740 before and after (memwatch, 18 samples); the server stopped on SIGTERM (Python
    printed a leaked-semaphore warning at shutdown).
  - Decode 79.3-85.0 tok/s on these short prompts (gear R, MTP head; acceptance 0.75 on Q1), from the server log.

### Exactness (`../2026-12-16-rel-ref15/raw/a2/C_8192_cmp.json`, `C_32768_cmp.json`)

X1 SUPPORTED at both depths. Engine (`raw/bc2/E_*.jsonl`, release candidate in-process, gear R, plain greedy) against
the layer-streamed stock reference L (`raw/a2/L_*.jsonl`): h16 equal 256/256 and tokens equal 256/256 at 8,192 and
at 32,768; no first difference. Each reference has one exact top-2 tie (8k: position 181, ids 198 and 369; 32k:
position 21, ids 5423 and 18014); the engine resolved both as the reference did. Reference runs took 48.1 s and
118.7 s, with no swap-outs.

### Long context

| Run | Prompt (tokens) | Gear | TTFT | Prefill | Decode | ITL p50/p90/p99 | Footprint peak | SSD read / written | Swap-outs | Retrieval |
|---|---|---|---|---|---|---|---|---|---|---|
| l131 | 130,997 | R + MTP head | 247.6 s | 529 tok/s | 62.9 tok/s over 474 | 16.3 / 30.5 / 38.8 ms | 26.17 GB | 13.3 GB / 53 KB | 43,740 -> 43,740 | passphrase on line 1 |
| l522 | 522,225 | O, k = 11 (5,504 records, 53.75 %), no head | 1,387.6 s | 376 tok/s | 44.5 tok/s over 513 | 21.0 / 27.7 / 44.9 ms | 26.29 GB | 3.79 TB / 2.66 MB | 43,740 -> 43,740 | passphrase on line 1 |

l131 against its predictions: L1 yes; L2 R with the head; L3 247.6 s in 210-260; L4 62.9 in 55-68; L5 0; L6 53 KB;
L7 13.3 GB; L8 26.17 GB in 24-27. All inside. MTP acceptance 0.844. Token SHA-256 efd440a3...b31f. The reply stopped
on its own (474 tokens) after the passphrase and an overview.

l522 against its predictions:
- L1 yes (first line). L2 pool, k = 11 (predicted about 10; the planner saw 6.53 GiB available). L3 1,387.6 s in
  1,300-1,450. L5 0 swap-outs. L6 2.66 MB < 10 MB. L7 3.79 TB in 3.5-4.5. L8 26.29 GB in 24.5-26.5.
- **L4 missed, on the fast side: 44.5 tok/s against 22-30.** Not explained by a test. What differs from the runs the
  prediction came from (e2a, e2b1: 30.0-30.2 tok/s, historical): they decoded 2,048 tokens continuing the raw source
  code (untemplated) at k = 10; this run decodes an English overview after a templated question, at k = 11, with
  predictor none. e2b1 also ran 30.0 tok/s over its first 512 tokens, so decode length does not explain it. Counters
  here: 7.24 misses per token (3,715 over 513), 4.69 ms per token stalled on reads, 0 gate failures. Our hypothesis:
  the text sets the miss rate, and an English overview misses less than code continuation. Decode speed at 512k is
  therefore stated for this reply only, next to the earlier 30 tok/s on code.
- Least available memory 1.35 GiB (memwatch, 1,156 s into prefill), below the planner's 1.5 GiB reserve, with no
  swap-outs; compressed memory peaked at 2.47 GiB. The reserve is a plan, not a measured floor.
- The process wrote 2.66 MB during the request (proc_pid_rusage), against 53 KB at 131k. Not traced. The engine
  writes no K/V or cache file; these bytes are unattributed.
- The reply (513 tokens, finish "stop", token SHA-256 e57d8d13...71d2) gives the passphrase, then an overview of
  mlx-vlm's subsystems that names real modules of the corpus.
- The log has a library warning that the model "requires 373762 MB". It is a size estimate in the generate path, not
  memory in use (footprint peak above); where the figure comes from was not traced.

Runs not used: none. s1 did not run (Amendment 1) and is reported above.

### Clean install (ci1, 2026-12-17, after the release-candidate commit)

A fresh `git clone` of the public release branch (commit 12e1f4c) into an empty directory, a new `uv venv` with
`requirements-qwen4.txt` (mlx 0.32.5, mlx-vlm 0.8.3), `scripts/build_native.sh` (three helpers built), and `models`
as a symlink to the already-prepared model folder: the download and conversion were not rerun. `prepare_qwen4.py
verify`: 72 files, 0 problems (36.6 s). Then `smoke.sh ci1` from the clone:
- Loaded in 8.5 s (gear R, MTP head); all four requests answered; the four replies are character-for-character the
  same as s3's.
- The first request was slow: prefill 4.17 s for 50 tokens and decode 57.8 tok/s, against 0.39 s and 79.3 tok/s in
  s3. The repeat ran 77.9 tok/s, the Anthropic request 84.6. Not tested; our guess is a cold Metal shader cache for
  the new environment's paths. The 3-token Q2 timed 57.8 tok/s (59.4 in s3); 3 tokens are too few to time, and the
  79.3-85.0 range above leaves it out.
- Swap-outs 43,740 -> 43,740; least available memory 2.6 GB.

