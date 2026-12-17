# rel-v001: v0.0.1 release validation (2026-12-17)

Validation of the v0.0.1 release candidate (engine freeze a14b7b7 plus the launcher files `serve_q4.sh` and
`scripts/q4_run.py`, a byte copy of `bench/2026-12-06-qwen4-speed/q4_run.py`). Written before any run. Each
configuration runs once. Each result is a clearly labelled preliminary measurement, not a distribution.

*Commit hashes in this folder (a14b7b7, a6f48b4 and the others) are from the development repository, which is not
public. The files they name are in the public repository at the v0.0.1 release commit.*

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
at 32,768; no first difference. Ties: the references have 8 positions where the top two log-probabilities are
exactly equal, 2 at 8k (positions 181 and 202) and 6 at 32k (21, 51, 64, 67, 85, 163); at every one the engine
chose the same token as the reference, the lower id. *[Corrected 2026-12-17 after the fault-finding review: this
sentence first said one tie per depth, because `cmp.py` reports only the first smallest margin; the 8 were counted
from the raw L rows.]* Reference runs took 48.1 s and 118.7 s, with no swap-outs.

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

A fresh `git clone` of the release branch (commit 12e1f4c) into an empty directory, cloned from the local
repository, as the branch was not yet pushed, a new `uv venv` with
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


### Conversion from a fresh clone (ci2, 2026-12-17, after the fault-finding review)

The review found that `prepare_qwen4.py all` would stop at its interleave step: the script that step runs,
`bench/2026-12-07-q4-lookup/make_interleaved.py`, was not in the release candidate. The release branch now has it
(commit c2e580b; byte-identical to this repository's copy). ci2 ran the conversion from a clone:
- A fresh `git clone` of the release branch at c2e580b (from the local repository, as in ci1), a new `uv venv` with
  `requirements-qwen4.txt`, `scripts/build_native.sh` (three helpers built), and `models/qwen4-oq4e-mtp` as a symlink
  to the existing download: the 33 GB download was not rerun.
- `prepare_qwen4.py all`: the ext, interleave, experts and mtp steps ran from scratch and exited 0 (71 s wall). The
  interleave step's own check: 160,003,584 rows, 0 differ. The experts step's check: 2,048 random records equal to
  the shards.
- `prepare_qwen4.py verify`: 72 files, 2 problems, both `ple-store.json` (in `qwen4-ext` and `qwen4-ext-il`). That
  file records `source_root`, the relative path from the converted folder to the download. Through the test's
  symlink that path leads to the real download folder in another directory, not to the manifest's
  `../qwen4-oq4e-mtp`, which is what a download into `models/` gives. We did not test a real download into
  `models/`.
- The server was not started on ci2's converted files. ci1 ran it on the prepared files that `verify` matched 72/72.
- Raw logs: `raw/ci2/` (paths replaced by placeholders). The converted files (29 GB) were deleted afterwards.

## Amendment 2 (11:12 UTC, before the live runs): a repeated request goes back to its own slot

**Why.** s3's repeated Q1 went to the idle second slot as a fresh prompt (above). The user called this a serious
usability problem and asked for it to be investigated before the release.

**Diagnosis (code reading and s3's log; no new run).** `Worker._route` sends a request to the main (largest) slot only
if the request extends it (live) or if rolling it back keeps at least `MAIN_KEEP` = 0.5 of the slot's rows. Those rows
include the reply the slot just generated. In s3 the prompt was 50 tokens and the reply 108, so the slot held 158 rows.
The repeat's restore point was the generation-prompt snapshot at 45, below 79, so the request went to the other slot.
That slot was empty, so the request started fresh at 0. The other slot needs only a restore point above 0.

The rule therefore fails whenever the main conversation's last reply is longer than its prompt (minus the generation
prompt). That catches a retry, and also the next turn, which restores at the previous prompt's end. In practice it is
short conversations with long (for example thinking) replies. Long-context use, where the prompt is much longer than
the reply, was not affected. The time lost is the re-prefill of the prompt; by the condition, that prompt is shorter
than the reply. The bounced request also replaces whatever the second slot held.

**Change (server only; no `fastq4` file changes).** `fastink/server_q4.py` records, per slot, where its last request's
reply began: the generation-prompt mark, or else the prompt's length. `_route` now also sends a request to the main
slot when its restore point is at or past that position. Such a request holds all of the main slot's last prompt, so
rolling back discards only the last reply. A request that diverges inside that prompt is routed as before.

**Check U (offline, `route_check.py`, real `Session.plan` on stub slots, old rule against new).** The script, with
its expected values, was written and run at 11:09 UTC, before this text. It passes 8 of 8 cases:
- A (s3's repeat) and B (the next turn after a reply longer than its prompt): old rule slot 1, new rule slot 0.
- C, E, F, G (side requests, the side request's own repeat, an edited last message): slot 1 under both rules.
- D, H (agent next turn and agent retry, prompt much longer than reply): slot 0 under both rules.

**Live test `rt1` (gear R, `smoke.sh`'s launcher rules, `client_retry.py`, OpenAI API, greedy, effort none unless
stated).** Predictions:
- P1: T1 = Q1 runs fresh on slot 0. T2 = the same Q1 runs on slot 0 by restore at 45 (cached 45), and its text equals
  T1's and s3's.
- P2: T3 = the next turn (Q1, T1's answer, "Now in one sentence.") runs on slot 0, by restore at 45 or later, or live.
- P3: T4 = a side request (its own system prompt, 16 tokens) runs on slot 1.
- P4: T5 = T3 again runs on slot 0 by restore at T3's generation mark, and its text equals T3's.
- P5: T6 = a new question with reasoning_effort "low" and max_tokens 400 runs on slot 1, since it diverges early from
  slot 0. T7 = T6 again runs on T6's slot by restore at T6's generation mark, with text and reasoning equal to T6's.
  This is the long-reply case with thinking: the reply is longer than the prompt.
- P6 (descriptive, not a gate): T2's time to first token is below T1's. On the restore path the decode runs without
  the MTP head (in v1 the head runs only on fresh requests), at 60-78 tok/s against 75-88 for fresh requests.
- P7: no swap-outs; the server stops on SIGTERM.

**Regression `r3-v001` (`../2026-12-16-rel-server/run.sh`, S_GEAR=R).** rel-server's checks all hold: replies_equal,
paths_equal, main_slot_ok, cached_ok, seeded_equal, status_ok. Each request gets the same slot, path and cached count
as r2 (rel-server's gear R run).

**Decision rule.** If any of P1-P5, P7 or the regression fails, the change is reverted: the release keeps a14b7b7's
server, and the limitation is described as diagnosed here. What the change cannot affect:
- the exactness runs, which ran in-process without the server;
- l131 and l522, which each sent one request to an empty server, where `_route` returns before the new condition;
- the exactness of the restore path itself, which rel-session tested.

### Amendment 2 results (measured, 11:11-11:13 UTC; server commit a6f48b4)

**rt1** (`raw/rt1`): load 7.4 s, gear R with the MTP head. Each request's slot, path and reply:

| Request | Slot, path (cached) | Prefill s | Decode tok/s | Reply |
|---|---|---|---|---|
| T1 Q1 | 0 fresh (0) | 0.41 | 79.5 (MTP, accept 0.75) | 108 tokens; text equals s3's |
| T2 Q1 again | 0 restore at 45 (45) | 0.08 | 84.8 (plain) | text equals T1 |
| T3 next turn | 0 live at 159 (159) | 0.18 | 82.8 (plain) | 56 tokens |
| T4 side request | 1 fresh (0) | 0.58 | 58.5 (7 tokens) | "Traveling With Sourdough Starter" |
| T5 T3 again | 0 restore at 170 (170) | 0.08 | 83.5 (plain) | text equals T3 |
| T6 primes, thinking low | 1 fresh (0) | 0.34 | 100.2 (MTP, accept 0.97) | 400 tokens (length) |
| T7 T6 again | 1 restore at 33 (33) | 0.07 | 77.9 (plain) | text and reasoning equal T6 |

- P1, P3, P4, P5 hold. P2 holds through its "or live" branch: the next turn extended slot 0 exactly (live). Both
  rules route a live request the same way, so T3 did not exercise case B of check U. T2 and T7 did exercise the new
  condition. Under the old rule, T7 would have left slot 1: after T6 that slot was the larger one, the main slot,
  holding 437 rows, and 33 < 0.5 × 437. T7 would then have been prefilled on slot 0, replacing the conversation
  there. That is computed from the rule, not run.
- P6 (descriptive): time to first token fell, from a 0.41 s prefill to 0.08 s. The decode-speed part was wrong on
  the fast side: T2's plain decode ran 84.8 tok/s against the predicted 60-78, faster than T1's 79.5 with the MTP
  head. On this 108-token reply the head's acceptance, 0.75, is about at its break-even. The opposite case is T6/T7:
  with the head at acceptance 0.97 the fresh request decoded 100.2 tok/s, and its plain retry 77.9. **A retry of a
  long, predictable reply can therefore take longer in total than the first request** (T7 5.26 s against T6 4.37 s
  wall). That is the v1 rule that the head runs only on fresh requests, not this change; it goes into the
  limitations.
- P7 holds: swap-outs 43,740 -> 43,740; the server stopped on SIGTERM; least available memory 2.5 GB.
- Not a gate, but new evidence on the release candidate: T1/T2 and T6/T7 each pair an MTP-head decode with a plain
  decode of the same request, and the texts are equal (108 and 400 tokens, and T6/T7's reasoning too). That is
  text equality on two requests, not a token or log-prob comparison.

**Regression r3-v001** (`../2026-12-16-rel-server/raw/r3-v001`, not in the public repository yet; gear R, 11:12-11:13): rel-server's checks all hold
(replies_equal, paths_equal, main_slot_ok, cached_ok, seeded_equal, status_ok). All 24 requests got the same slot,
path, start, cached count, token count and reply hash as r2. Swap-outs 43,740 -> 43,740.

**Decision.** The change stays. Release server: a6f48b4. The other release results stand without rerunning:
- The exactness runs did not use the server.
- l131 and l522 each sent one request to an empty server (slot 0, fresh at 0, in their `res.pf`).
- ci1's smoke ran the old server; rt1 now covers the repeat on the new one.

### Clean install of the proposed release commit (ci3, 11:18-11:20 UTC)

A fresh clone of the public release branch at its proposed release commit (e2e6ea1, cloned from the local
repository), installed exactly as the README says: `uv venv --python 3.12`, `uv pip install -r
requirements-qwen4.txt`, `scripts/build_native.sh` (three helpers built). `models` is a symlink to the
already-prepared model folder. Then `prepare_qwen4.py verify` (72 files, 0 problems, 36.4 s), `smoke.sh ci3` and
`rt.sh rt-ci3`, both from the clone. Raw: `raw/ci3`, `raw/rt-ci3` (paths replaced by `<clone>`).
- Smoke ci3: loaded in 8.3 s (gear R, MTP head). All four replies are character-for-character equal to s3's.
  - The repeat now restores on slot 0 at 45 (cached 45, prefill 0.18 s). In s3 the old server prefilled it fresh on
    slot 1.
  - The Anthropic request also restores on slot 0 at 45.
  - The first request was slow again, as in ci1: prefill 4.09 s for 50 tokens and decode 57.6 tok/s. That is two of
    two fresh environments; the cause is still untested.
- Retry test rt-ci3: every request got the same slot, path and cached count as rt1, and all seven replies equal
  rt1's (T2 = T1, T5 = T3, T7 = T6 with reasoning).
  - Times: T1 prefill 0.40 s, 79.9 tok/s. T2 0.08 s, 83.4 tok/s. T6 99.8 tok/s with the head. T7 77.9 tok/s plain.
- Swap-outs 43,756 at the start and end of both server runs. The counter had moved from 43,740 to 43,756 between
  r3-v001 and ci3, while no model process ran (the install and dropcache ran then); not attributed. Least available
  memory 2.8 / 2.5 GB. No server left running.
