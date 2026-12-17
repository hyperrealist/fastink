# fastink

<!-- fastink-glass:start -->
<p align="center">
  <a href="tools/glass/README.md">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="tools/glass/chalk.png">
      <img src="tools/glass/ink.png" width="196" height="196" alt="FastInk logogram, an open ring of ink drawn from 320 expert selections">
    </picture>
  </a>
  <br>
  <em>“What is intelligence?”</em><br>
  This mark traces the 320 expert selections behind the first token of the answer, <code>Int</code>.<br>
  <a href="tools/glass/README.md">Reproduce the logogram</a>
</p>
<!-- fastink-glass:end -->

fastink is an ongoing investigation into how much intelligence we can fit into consumer hardware. The engine is one
outcome of that investigation. The experiments, including the ones that went nowhere, are another: see
[research/](research/README.md).

**v0.0.1 (2026-12-17) is an engineering preview.** It runs
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (the oQ4e 4-bit MLX conversion) on one 32 GB M1 Max
MacBook Pro, with:

- **Up to 524,288 tokens of context** with the K/V cache in BF16. No added quantization of weights or K/V, no K/V on
  disk, and no swap in the runs below.
- **Exact output, in the tested configuration.** With all experts resident and plain greedy decoding, on one
  untemplated prompt each at 8,192 and 32,768 tokens, the engine's log-probability vectors at 256 generated positions
  hash equal to stock mlx-vlm 0.8.3's, and the tokens agree. Other configurations are not claimed for this release
  (details and limits under [Exactness](#exactness)).
- **Elastic expert residency.** All 10,240 routed experts stay in memory while they fit. When a long conversation's
  K/V needs the room, the engine keeps a pool of experts in memory and reads the rest from the SSD on demand. It
  writes no K/V or cache to disk (the process wrote 53 KB and 2.7 MB during the two long runs below; those bytes are
  not traced).
- **An OpenAI- and Anthropic-compatible server** (`/v1/chat/completions`, `/v1/messages`), text only.

It is one person's research engine, tested on one machine. Expect rough edges.

## Results on the release candidate

One run per configuration on 2026-12-17 (the exactness check's stock and reference runs on 2026-12-16): preliminary
measurements, not distributions. Machine: MacBook Pro, M1 Max
(32-core GPU), 32 GB, macOS 26.7.3, on AC power. Engine commit `a14b7b7` (the freeze) plus the launcher files, and
one later fix to the server's choice of cache slot (`a6f48b4`, tested by the retry run below; it cannot change the
other rows: the exactness runs did not use the server, and the long runs sent one request each to an empty server).
Commit hashes here and under `bench/` are from the development repository, which is not public; the files they name
are in this repository.
Expert predictor `none` (what you get). Raw data, scripts and the plan written before the runs:
[bench/2026-12-17-rel-v001](bench/2026-12-17-rel-v001/README.md) and
[bench/2026-12-16-rel-ref15](bench/2026-12-16-rel-ref15/README.md).

| Run | Prompt | Result |
|---|---|---|
| Smoke (server, HTTP) | 50 tokens, chat | 108-token reply at 79-85 tok/s (58 tok/s on the first request after a fresh install); the repeated request and the Anthropic endpoint give the same text (this server version prefilled the repeat again; fixed, next row) |
| Retry (server, HTTP, after the fix) | 37-175 tokens, chat | an identical repeat reuses its cache: 45 of 50 tokens cached, prefill 0.08 s against 0.41 s, same text; a thinking request's repeat stays on its slot (same text and reasoning, 400 tokens); a side request takes the second slot; no swap |
| Exactness 8k | 8,192 tokens | 256/256 log-prob vectors and tokens equal to stock |
| Exactness 32k | 32,768 tokens | 256/256 log-prob vectors and tokens equal to stock |
| Long context 128k | 130,997 tokens | gear R with MTP head; passphrase on the first line; time to first token 247.6 s (529 tok/s); decode 62.9 tok/s over 474 tokens; peak footprint 26.2 GB; SSD read 13.3 GB, written 53 KB; no swap |
| Long context 512k | 522,225 tokens | gear O (pool of 54 % of the experts), no MTP head; passphrase on the first line; time to first token 1,387.6 s (376 tok/s); decode 44.5 tok/s over 513 tokens; peak footprint 26.3 GB; SSD read 3.79 TB, written 2.7 MB; no swap |

The long-context runs ask for a passphrase hidden at 37 % of a document (mlx-vlm's own source code), then for a
technical overview of the code; the replies are in the raw data. Decode speed in the table is the client's count: tokens after
the first, over the time since the first token arrived. Computed the server's way (completion tokens over the time
after the first token) from the same rows it is 62.57 and 44.10 tok/s, 0.5-0.9 % lower.

At 512k, decode speed depends on the text, because the text sets how many experts miss the pool. The 44.5 tok/s
above is for this English reply (7.2 misses per token). We had predicted 22-30 tok/s. The prediction came from
earlier runs on an older commit that continued raw source code with a smaller pool and the learned expert predictor
`rt8_lmap`, which is not distributed; they decoded at 30 tok/s. This run beat its prediction, and we have not tested
why. One run of one text gives no range: continuing source code at this depth with the shipped `none` predictor may
well run below 30 tok/s. In the 512k run the least available memory fell to 1.35 GiB,
below the planner's 1.5 GiB reserve, without swapping: the reserve is a plan, not a guarantee.

## Requirements

- **A Mac with Apple Silicon and 32 GB of memory.** Tested only on an M1 Max with 32 GB. The memory planner reads the
  memory actually available, so other 32 GB Macs should work, and larger ones should keep everything resident to
  longer contexts; neither is tested. 16 GB Macs cannot hold the experts and the attention state at once and are not
  supported.
- **macOS 14 or newer** (MLX's wheels). Developed and tested on macOS 26.
- **Python 3.12**, [uv](https://docs.astral.sh/uv/) (or pip), and the Xcode command line tools (`clang`) for three
  small C helpers.
- **Disk:** about 100 GB free on the internal SSD for the model folders (a 35 GB download plus 31 GB written once by
  the preparation step; each step checks for room first). The expert and n-gram reads are latency-bound; an external
  disk is untested.
- **The model:** [mlx-community/Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp)
  at revision `1818a053`, Apache-2.0. Its tokenizer and chat rendering run Python code shipped in the model
  repository (`trust_remote_code`), as with any loader of this model.

## Install

```sh
uv tool install --python 3.12 fastink          # or, in a Python 3.12 environment: pip install fastink
```

This installs the `fastink` command. mlx, mlx-metal, mlx-vlm, transformers, tokenizers and tiktoken are pinned to the
tested versions: fastink replaces parts of mlx-vlm 0.8.3's Qwen4 code at run time and reads its module attributes, so
mlx-vlm must be 0.8.3 exactly. To get every other package at its tested version too, constrain the install with the
release's lock file, `requirements-qwen4.txt` (from this repository at the release's tag):

```sh
uv tool install --python 3.12 fastink -c requirements-qwen4.txt
```

From a checkout, for development and to rerun the benchmarks:

```sh
git clone https://github.com/hyperrealist/fastink && cd fastink
uv venv --python 3.12 .venv-qwen4
uv pip install --python .venv-qwen4/bin/python -r requirements-qwen4.txt
zsh scripts/build_native.sh          # the three C helpers (the engine also builds them on first use)
```

`requirements-qwen4.txt` pins every package of the tested environment. `bin/fastink` runs the same commands as the
installed `fastink` from the checkout.

## Prepare the model

```sh
fastink prepare all       # download + four one-off conversion steps (CPU only)
fastink prepare verify    # every file against the release's manifest (fastq4/qwen4_manifest.json)
```

The folders go to `~/.fastink/models` for an installed package and to `models/` in a checkout
(`.venv-qwen4/bin/python scripts/prepare_qwen4.py all` there); set `FASTINK_MODELS` to keep them somewhere else, and
set it the same way when you run the server. The steps only copy bytes; nothing is requantized. They lay the per-layer
n-gram table out as one row per record (12.8 GB, read row by row while decoding), repack the routed experts as one
contiguous record per expert (18.1 GB, read on demand in the pool gear) and split off the model's own MTP layer.
`verify` checks the SHA-256 and size of all 72 files against the manifest. An interrupted step runs again next time
(the download resumes). See the docstring of [fastq4/prepare.py](fastq4/prepare.py).

## Run

```sh
fastink serve                                  # http://127.0.0.1:8080; loaded in 7.6 s in the smoke test
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is 17*23?"}],
  "reasoning_effort": "none", "temperature": 0, "max_tokens": 200}'
```

`fastink serve` is `./serve_q4.sh` in a checkout: the server with `--elastic --max-ctx 524288`; later options win
(`fastink serve --port 9000 --max-ctx 131072`), and `fastink serve --help` lists them. `--model` takes a prepared
folder; the MTP head and the repacked experts are read from the folders beside it.

- **Thinking.** On `/v1/chat/completions` a request without `reasoning_effort` gets the chat template's default,
  thinking at high effort. On `/v1/messages` the server's default is no thinking (`--anthropic-effort none`).
  `--max-effort` (default `medium`) caps the effort a request asks for.
- **Sampling.** `temperature` 0 is greedy. A fresh greedy request decodes with the model's MTP head, which is built
  to give the same tokens as plain decoding (checked on earlier commits, not on the release candidate; see
  Exactness). Unset parameters take the model's defaults (1.0, top_p 0.95, top_k 20).
- **Conversations.** Two cache slots. A request that extends a cached conversation only prefills the new tokens;
  one that shares a prefix rolls back to an in-memory snapshot (a retry rolls back to the start of the reply). Side
  requests that share little with the main conversation go to the second slot. Nothing is written to disk.
- **Security.** Nothing is authenticated; the server listens on 127.0.0.1. See [SECURITY.md](SECURITY.md).

## Reproduce a benchmark

The long-context demonstration builds its prompt from mlx-vlm 0.8.3's own source files, which the pinned environment
installs, so the same model and environment give the same prompt (its SHA-256 is recorded). It runs the server's
worker in-process with the options `fastink serve` uses:

```sh
.venv-qwen4/bin/python scripts/q4_run.py bench/2026-12-17-rel-v001/longctx.py \
    --tokens 131072 --gen 1024 --out /tmp/l131.jsonl
```

The last row holds the reply, the retrieval check, time to first token, prefill and decode rates, peak memory, the
process's SSD bytes read and written, swap-outs and the expert pool's counters. The release runs used
`bench/2026-12-17-rel-v001/run_long.sh`, which adds the page-cache drop, a start gate on available memory, a
memory watchdog that stops the run if swap grows, and a power and clock sampler. Close other large programs first.

The exactness check is [bench/2026-12-16-rel-ref15](bench/2026-12-16-rel-ref15/README.md): `run.sh` builds the
stock reference (layer by layer: 2.3 GB peak at 8k, 3.1 GB at 32k), `run_e.sh` runs the engine, and `cmp.py` compares them.

## Memory gears

The planner ([fastq4/elastic.py](fastq4/elastic.py)) picks a gear before each request from the memory macOS reports
available, keeping 1.5 GiB in reserve:

- **R:** every routed expert resident (18.1 GB) plus the MTP head. Fastest. Used while the request's K/V fits next to
  them; about 130k tokens on this machine. The 131k run came close to that edge: its least available memory was
  1.52 GiB, 0.02 GiB above the reserve.
- **O(k):** the routed experts live in a pool of 512·k − 128 records (k = 1 to 20; k = 10 holds half of them).
  Misses are read from the SSD with `pread`. The pool shrinks as the conversation's K/V grows, down to k = 6 (30 %),
  and a request that would not fit even then is refused with a "prompt is too long" error instead of swapping. Going
  back from O to R needs a restart.

Every gear is built to compute the same tokens, so residency should change speed only; v0.0.1's own exactness test
covers gear R (see [Exactness](#exactness)). The n-gram table stays on the SSD in every gear.
Options: `--max-ctx` (K/V rows across both slots, default 524,288 in `fastink serve`), `--share` (a fixed pool instead
of the planner), `--slots`, `--cache-mb`, `--port`. Environment variables that tune the planner are documented in
`fastq4/elastic.py`.

## How it works

fastink patches mlx-vlm 0.8.3's Qwen4 model at run time; no library file is changed.

- **Decode:** fused Metal kernels for the hyper-connections, the router, the MoE experts, the Gated DeltaNet layers,
  the n-gram (PLE) layer, and Qwen Sparse Attention's indexer, selection and attention, each checked bit-exact
  against stock one-token decode when it was added (earlier commits; the release candidate's own test is under
  Exactness).
- **N-gram embedding:** the host reads each step's table rows from the SSD while the GPU runs the step.
- **Prefill:** 2,048-token chunks through stock's arithmetic, with K/V written in place into preallocated buffers,
  split sparse-attention kernels and routed-expert gather kernels, each bit-identical to stock at the same chunking
  when it was added (earlier commits).
- **MTP:** the model's own multi-token-prediction head proposes one token per round; a verify pass built to be exact
  (tested on earlier commits) accepts or rolls back, and the loop switches to plain decoding when acceptance drops.
- **Experts:** `fastq4/offload2.py` and its C helper keep the pool, read misses and track residency.

Module-by-module notes are in each file's docstring. [fastq4/stack.py](fastq4/stack.py) installs the default stack.

## Exactness

What is claimed, and only this:

- **Tested:** at 8,192 and 32,768 prompt tokens (an untemplated prefix of mlx-vlm 0.8.3's source code, greedy), the
  engine's full BF16 log-probability vector (248,320 values) at each of 256 generated positions has the same
  SHA-256 prefix (the first 64 bits) as stock mlx-vlm 0.8.3 with BF16 K/V on the same weights, and all 256 tokens agree. The reference has 8 positions
  where the top two log-probabilities are exactly equal (2 at 8k, 6 at 32k); the engine chose the same token at all
  8.
- **Engine configuration:** the plain decode path (MTP off) in gear R, the release's environment variables.
- **Reference:** stock mlx-vlm 0.8.3 run layer by layer ([ref_driver.py](bench/2026-12-16-rel-ref15/ref_driver.py))
  so that it fits past 32k. At 8k and 32k this driver matched stock `stream_generate` in all 256 log-prob hashes and
  tokens (stage A in that README).

Not claimed for v0.0.1, because it was not tested on the release candidate: equality at other depths, in the pool
gear, on the MTP path's log-probs, for chat-templated prompts or sampled decoding, or for the 128k and 512k
demonstrations above. Earlier engine versions were checked in those settings (token equality of the MTP path, the
pool gear at 8k and 128k, token equality to 216k); that history is in [research/](research/README.md), labelled as
such. "Exact" never means equal to the unquantized model: the weights are the 4-bit oQ4e checkpoint.

## Known limitations

- **One machine.** Every number comes from one M1 Max with 32 GB. Other Macs are untested.
- **Text only.** The vision tower is not loaded; image inputs are not supported in v0.0.1.
- **The expert predictor is not distributed.** The pool gear loads experts on demand (least recently used). A learned
  predictor (`--predictor rt8_lmap`) was faster in earlier tests but its data files are not part of this release.
- **Long context is for one conversation at a time.** Past about 490k tokens, a request on the second slot (a title,
  a classifier call) makes the planner drop the long conversation's cache, which then has to be prefilled again: the
  time is lost, and exactness at that depth is not tested.
- **A request served from a snapshot decodes without the MTP head.** In v1 the head runs only on fresh requests.
  A retry, or a turn that rolls back, skips the prefill but decodes plain. On short replies that can be faster
  (84.8 against 79.5 tok/s in the retry test). On a reply the head predicts well it is slower (77.9 against 100.2),
  so a retry of a long, predictable reply took longer in total than the first request (5.3 s against 4.4 s).
- **Prefill is slow at depth.** The 522k prompt took 23 minutes to prefill in the pool gear, reading 3.8 TB of
  experts from the SSD (reads, not writes).
- **The thinking default differs between endpoints** (see Run).
- **The install test did not repeat the download.** A fresh clone with a new environment installed, built and passed
  the smoke and retry tests with the same replies, using prepared model files (twice: on the release candidate, and
  on the release's code at e2e6ea1 in this repository). A second fresh clone then reran the four
  conversion steps on the existing download (all succeeded; the interleaved table matched in all 160,003,584 rows,
  2,048 sampled expert records matched). Its manifest check passed 70 of 72 files: the 2 were one recorded source
  path, which pointed through the test's symlink to the download. The server was not run on those converted files,
  and a download from scratch into `models/` is untested.
- **The first request after a fresh install is slow** (4.1-4.2 s to prefill 50 tokens, 58 tok/s, against 0.4 s and
  78-85 tok/s afterwards; seen in both fresh installs). We guess a cold Metal shader cache; not tested.
- **Docstrings cite bench folders that are not all published yet.** The release's own runs are; earlier runs will
  follow with the research notebook.

## Logogram

For every token it generates, each of the model's 40 layers routes the token through 8 of its 256 experts.
`fastink logogram` records those choices for one prompt and draws them as ink on backlit glass.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logogram/gallery-dark.png">
    <img alt="Four rings of ink, one per token, alike in shape and different in their eddies" src="docs/logogram/gallery-light.png" width="800">
  </picture>
  <br>
  <sub>The 1st, 9th, 17th and 25th tokens of the same answer (evenly spaced, not picked for looks).</sub>
</p>

- **The ring is the model's depth.** Layer 0 starts at the forked nib left of the gap; the last layer ends right
  of it.
- **The eddies are the chosen experts**, placed by expert number within their layer's arc and sized by routing
  weight.
- **The stroke swells** where a layer puts its weight on few experts.
- **The grain is seeded by the routing**, so the same choices always give the same picture.

The overall silhouette, heavy on the left and a hairline at the upper right, is a fixed hand-drawn envelope: the
routing changes the width by about 15-20 % and places the eddies. Tokens of one answer look like relatives; compare
the eddies, not the outline.

```sh
fastink logogram "What is intelligence?" -o logo.png                  # run the model, then draw
fastink logogram --from docs/logogram/example-fingerprint.json -o logo.png   # redraw a capture, no model
fastink logogram --from fingerprint.json --theme both --transparent -o logo.png
fastink logogram --from fingerprint.json --style smoke -o logo.svg    # vector look, standard library only
```

Drawing uses numpy, scipy and Pillow (installed with fastink; `pip install numpy scipy pillow` for a bare python3)
and takes about 2 s for a 1200-pixel image on the M1 Max. The images hold no prompt or token text; unless `--bare`, a PNG
carries one comment with the renderer version, the token index and the routing seed (a hash of the routing). How
to read it, the fingerprint format, determinism and privacy: [docs/logogram.md](docs/logogram.md).

The mark at the top of this page is token 0 at 2400 px, reduced to 480. [tools/glass/](tools/glass/README.md) holds
the standalone renderer it was drawn with (the same arithmetic as `--style glass`), its routing data as CSV and the
full-size exports.

## Research notebook

[research/](research/README.md) documents the process: what worked, what did not, and what is still open, with
verdicts (SUPPORTED, REFUTED, INCONCLUSIVE, ONGOING) scoped to the evidence. Methods for every measurement are in
[METHOD.md](METHOD.md).

## Roadmap

Deferred, not abandoned:

- the expert predictor's data files, once its benefit is confirmed on held-out prompts;
- a faster long-context prefill: BF16 scratch for the dense 8-bit projections (bit-identical for 8 of 9 shapes in
  a first test, about 24 % faster on those matmuls) and larger MoE batches (exact only when routing stays per
  2,048-token slice);
- prompt-cache checkpoints on disk for long system prompts, and agent-client optimizations ported from the Inkling
  engine;
- a broader context grid, other Macs, memory-pressure tests, and comparisons with other engines at their best
  settings;
- vision.

## The Inkling 2 Mini engine

fastink's first engine, for Inkling 2 Mini with DFlash2 speculative decoding, is still here:
[docs/inkling.md](docs/inkling.md), `serve.sh`, `requirements.txt`, and [fastink/README.md](fastink/README.md).

## Acknowledgements and license

- **Qwen4-35B-A3B** by the Qwen team, Apache-2.0; the oQ4e MLX conversion by mlx-community with
  [oMLX](https://github.com/jundot/omlx)'s oQ quantizer. Weights are not included in this repository.
- **[MLX](https://github.com/ml-explore/mlx) and [mlx-vlm](https://github.com/Blaizzy/mlx-vlm)**, both MIT. fastink
  runs on mlx-vlm's Qwen4 implementation and replaces parts of it.
- Dependencies and their licenses: [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md).

fastink is not affiliated with Alibaba, Apple, Thinking Machines or Anthropic. MIT, see [LICENSE](LICENSE).
