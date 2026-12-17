# PyPI package smoke (2026-12-17)

Pre-registered before any run (this file is committed before `run.sh` first starts a server).

## Question

Branch `pypi` (0f05173) packages fastink for PyPI and replaces both launchers: `serve_q4.sh` and `bin/fastink` now
run `python -m fastink serve`, and an installed package runs the `fastink` console script. Do the two new launch paths
serve the same replies, on the same slots and paths, as the released v0.0.1 launcher on this Mac?

## Arms

- **W (wheel).** The wheel built from 0f05173 (`fastink 0.0.2.dev9+g0f0517311`), installed in a clean uv environment
  (Python 3.12) without the lock file, as `uv tool install fastink` or `pip install fastink` would. The resolver chose
  newer versions than `requirements-qwen4.txt` of 19 packages (among them huggingface-hub 2.8.0 vs 2.6.0, mlx-audio
  0.6.12 vs 0.6.9, fastapi, uvicorn, regex) and does not install tiktoken. The pinned five (mlx, mlx-metal, mlx-vlm,
  transformers, tokenizers) are the tested versions. The launch is `fastink serve --port 8091`, with the working folder
  outside the checkout, `FASTINK_MODELS` set to the prepared models (the same folders as v0.0.1's runs) and
  `FASTINK_HOME` set to a scratch folder. The environment's `uv pip freeze` is in `raw/w-freeze.txt`.
- **C (checkout).** This repository at 0f05173, with `.venv-qwen4` made as the README says (`uv venv --python 3.12
  .venv-qwen4`, `uv pip install -r requirements-qwen4.txt`), launched by `serve_q4.sh --port 8091`.

**Runs, in this order.**

1. `verify`: W's `fastink prepare verify` with no server running.
2. `w-smoke`, then `w-retry`.
3. `c-smoke`, then `c-retry`.

Smoke uses rel-v001's `client_smoke.py` (four requests); retry uses its `client_retry.py` (seven requests).

**Launcher rules.** Each run uses rel-v001's rules: one model process, dropcache, the 25.2 GiB start gate, memwatch
(+0.5 GB swap stops it), SIGTERM at the end. The one change is the process pattern. v0.0.1's scripts matched
`fastink.server_q4`, which the new command lines no longer contain, so this run matches `fastink serve --port 8091`.

**Order.** The runs go in one order only, with no reversal. This is an equality check; no timing is compared between
arms.

## References (v0.0.1, `bench/2026-12-17-rel-v001/raw`)

- **Replies.** Smoke replies are compared with `ci3`; retry replies with `rt1`.
  - `ci3`'s texts equal `s3`'s. `s3`'s usage reports other cached counts, because its repeats ran before the retry
    fix. The self-test shows this: `compare.py` gives `ci3` against `ci3` 0 differences and `rt-ci3` against `rt1`
    0 differences.
- **Slots and paths.** The server log's slot, path and cached count per request are compared with `ci3` (smoke) and
  `rt1` (retry).

## Predictions

- **P1.** `verify`: 72 files, 0 problems, in 25-60 s (ci3: 36.4 s).
- **P2.** In both arms, every reply equals the reference: text, reasoning, finish reason and token counts (`usage`
  without its `timings`). That is 4 of 4 smoke replies and 7 of 7 retry replies, for 22 of 22 in all. Refuted by any
  difference.
- **P3.** Every request has the same prompt length, cached count, generated count, slot, path (fresh, restore or live)
  and gear as the reference: 22 of 22.
- **P4.** The server loads in 5-15 s with "R, MTP head" (ci3: 8.3 s).
- **P5.** No swap-outs during any server run (vm_stat Swapouts unchanged from start to end). Each server stops on
  SIGTERM within 30 s, and no server is left running.
- **P6.** W writes nothing into the checkout or the model folders. Its compiled helpers land only under
  `FASTINK_HOME/cache/native`.

**Information only, not gates.**

- **First-request prefill.** In both fresh environments so far (ci1, ci3) the first request took 4.1 s for 50 tokens,
  against 0.4 s in s3 and rt1; the cause is untested. W and C are fresh environments too, so I expect about 4 s
  again. A fast first request would also be reported.
- **Decode rate.** Tokens per second per request, next to the reference's.

## Analysis

`compare.py RUN REF_REPLIES REF_LOG` prints one line per request:

- equal or differs, field by field;
- the routing tuple (prompt, cached, generated, finish, slot, path, at, gear) for both runs;
- the prefill time and decode rate, as information.

## Runs not used, and what the result decides

**Runs not used.** A run that crashes, swaps or fails the memory gate is reported, then repeated once.

**Decision.** If P2 or P3 fails in either arm, there is no tag and no PyPI upload until it is explained.

- W fails and C passes: the cause is the unpinned dependencies. The fix is to pin more, or to tell users to install
  with `-c requirements-qwen4.txt`.
- C fails: the cause is the launcher or the code change.

## Amendment 1 (16:04 UTC, before any server had started)

The first `w-smoke` attempt (15:51-16:02 UTC) did not start a server. After the cache drop, 23.8 GB was available,
under the 25.2 GB gate, and run.sh stopped after its 600 s wait. Two causes:

- `models` in this checkout is a symlink to the folder the v0.0.1 runs used, and `dropcache.py`'s walk does not follow
  symlinks.
- `verify`, run just before, had read all 72 model files.

By hand, dropping the model files' page cache raised available memory from 23.5 to 25.0 GB. Dropping this session's
transcript, the rest of the private working tree and the wheel environment took it to 25.7 GB. The transcript's first
and last lines still parse.

`run.sh` now also drops the model files, and any paths in `EXTRA_DROP`, before the gate. These runs set `EXTRA_DROP` to
those three paths. The gate stays at 25.2 GB. The server's loader (`stack.load`) drops the model pages again as it
loads, so the server starts as it did in the v0.0.1 runs. Nothing else in the plan changes. The failed attempt counts
as the gate failure that the plan's "Runs not used" allows to repeat once.

## Amendment 2 (16:12 UTC): the wheel lacked tiktoken

**The run.** The repeated `w-smoke` (16:04-16:09 UTC) passed the gate at 25.7 GB. The server then exited while loading:
the model's tokenizer code (`tokenization_qwen4.py` in the model folder) imports tiktoken, and the wheel did not declare
it. `requirements-qwen4.txt` has it, so the checkout never showed the problem. The client's four requests were refused.
That is a packaging defect, and P2, P3 and P4 fail for wheel 0f05173. Its log is `raw/w-smoke`; its environment is
`raw/w-freeze.txt`. The environment printout before the runs already showed that tiktoken was missing; I did not follow
it up then.

**The fix.** Commit 578b384 pins `tiktoken==0.14.0` with the other tokenizer packages. CI's dist job now checks that the
wheel's clean install has every package of `requirements-qwen4.txt`. A unit test holds `pyproject.toml`'s pins to the
lock file. This is the plan's own remedy for "W fails": pin more.

**Arm W2 replaces W.** W2 is the wheel built from 578b384 (`fastink 0.0.2.dev12+g578b38468`), installed in a new clean
environment (`raw/w2-freeze.txt`), with a new, empty `FASTINK_HOME` scratch folder.

- That environment has all 70 packages of `requirements-qwen4.txt`.
- Its packages other than fastink and tiktoken are the same versions as W's.
- Everything else about the arm, the order and the predictions stays: `w2-smoke`, `w2-retry`, then `c-smoke` and
  `c-retry`. C runs the checkout at 578b384; the fix changed only packaging, docs and a test.

`run.sh` now stops waiting for the server once its process has exited.

## Amendment 3 (16:15 UTC, before the checkout arm): the stop check matched memwatch's pgrep

After `w2-retry`, run.sh printed "SERVER STILL RUNNING" and listed `pgrep -f fastink serve --port 8091`.

- That is memwatch's poll, which uses the same pattern. No server was left: nothing matched a moment later, and
  memwatch's last sample shows wired memory back at 1.8 GB.
- The stop check in run.sh now lists the server's own command lines (the console script, or `python -m fastink serve`),
  not pgrep's. It also prints how long the stop took.
- This change affects only reporting, not what runs. `w2-smoke`'s "server stopped" line came from the old check, which
  can only err in the other direction, toward a false "still running".

## Results (2026-12-17, 15:51-16:17 UTC, M1 Max 32 GB, on AC power)

**Every run, in order.** Raw files are in `raw/`, with paths replaced by `<repo>`, `<models>`, `<scratch>` and `<home>`.
Each run folder has `launcher.txt` (run.sh's own output: gate reading, swap-out counts, stop check, files written),
`runlog.txt` (server and client logs), `mem.jsonl` (memwatch) and `client.jsonl` (replies).

1. `verify` (15:51): 72 files, 0 problems, exit code 0, 37 s.
2. `w-smoke`, first attempt (15:51-16:02): the gate refused at 23.8 GB, so no server started (Amendment 1). Its
   launcher output is `raw/w-smoke/launcher-attempt1.txt`; the second attempt reused the folder.
3. `w-smoke`, second attempt (16:04-16:09), wheel 0f05173: the gate passed at 25.7 GB. The server exited while loading
   with `ImportError: ... tiktoken`, and the client's requests were refused (Amendment 2).
4. `w2-smoke` (16:12), wheel 578b384: gate 25.4 GB; loaded in 8.3 s with gear R and the MTP head. 4 of 4 replies and 4
   of 4 routes equal `ci3`'s.
5. `w2-retry` (16:13): gate 26.2 GB; loaded in 7.4 s. 7 of 7 replies and 7 of 7 routes equal `rt1`'s.
6. `c-smoke` (16:15): gate 26.6 GB; loaded in 7.9 s. 4 of 4 replies and 4 of 4 routes equal `ci3`'s.
7. `c-retry` (16:16): gate 26.5 GB; loaded in 7.4 s. 7 of 7 replies and 7 of 7 routes equal `rt1`'s.

**Predictions.**

- **P1 holds:** 72 files, 0 problems, in 37 s.
- **P2.** For wheel 0f05173 (arm W) it is refuted: the server served no replies, and `w-retry` was not run. For the
  fixed wheel (W2) and the checkout (C) it holds: 22 of 22 replies equal (text, reasoning, finish reason, token counts).
- **P3.** Refuted for W, as for P2. It holds for W2 and C: 22 of 22 routing tuples equal (prompt, cached, generated,
  finish, slot, path, cached-at, gear).
- **P4.** Refuted for W (no load). It holds for W2 and C: 7.4-8.3 s, gear R with the MTP head, in all four runs.
- **P5 holds.**
  - The swap-out count was 43,756 at every start and every end.
  - Each server was gone by memwatch's next one-second sample after SIGTERM.
  - No server process was left after the last run.
  - After `w2-retry`, run.sh printed "SERVER STILL RUNNING". That was a false alarm: the check matched memwatch's own
    pgrep (Amendment 3).
- **P6 holds for W2.** In `w2-smoke`, the only file written was the compiled helper
  `<FASTINK_HOME>/cache/native/_rowread-c246dc4045c2a1c8.dylib`. `w2-retry` reused it and wrote nothing. No run wrote
  into the checkout or the model folders. Outside that scope, macOS's shared Metal shader cache (in the per-user cache
  folder) changed during the runs, as it does for any MLX process.

**Information only.**

- **First-request prefill.** In the first server process of each new environment, the first request took 4.11 s (W2)
  and 4.13 s (C). The second process in the same environment took 0.44 s (W2) and 0.41 s (C). v0.0.1's clone shows the
  same: `ci3` 4.09 s, then `rt-ci3` 0.40 s, and `ci1` took 4.17 s.
  - So a new environment pays about 3.7 s once, on its first request, and whatever causes it persists across
    processes.
  - The macOS Metal shader cache is one folder shared by all environments, so it does not explain the cost on its own.
    The cause is untested.
- **Decode rates.** The 18 replies of 56 to 400 tokens decoded within -0.9 % to +2.8 % of the reference rates. The
  3-token reply was -20.5 % (W2) and +25.9 % (C); the 7-token reply -21.9 % (W2) and -0.2 % (C). Rates over a few
  tokens are noisy.

**Decision.** The fixed wheel and the checkout launcher serve the same replies, on the same slots and paths, as
v0.0.1, on these 11 requests on this Mac. Wheel 0f05173 must not be published. It never left this machine.

- The pre-registered remedy, pinning more, fixed W.
- CI now checks that the wheel's clean install has every package of the lock file.
- That CI step has run only locally, on the W2 environment; GitHub has not run it.

A tag and a PyPI upload still wait for the maintainer.
