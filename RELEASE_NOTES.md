# fastink v0.0.2 (2026-12-17): on PyPI

v0.0.1's engine, packaged. `uv tool install fastink` or `pip install fastink` installs a `fastink` command that
prepares the model folders and runs the server. The engine and the server are v0.0.1's code, apart from where they
find the model folders and build their C helpers; the new install path served the same replies as v0.0.1 (below).

## Install

```sh
uv tool install --python 3.12 fastink      # or: pip install fastink (Python 3.12)
fastink prepare all                         # download (35 GB) + one-off conversion steps, CPU only
fastink prepare verify                      # every file against the release's manifest
fastink serve                               # http://127.0.0.1:8080/v1 and /v1/messages
```

A Mac with Apple Silicon and 32 GB of memory (tested only on an M1 Max), macOS 14 or newer, Python 3.12, the Xcode
command line tools, and about 100 GB free on the internal SSD.

## What changed

- **The `fastink` command:** `serve` (the server with `--elastic --max-ctx 524288`, as `serve_q4.sh` runs it in a
  checkout; later options win), `prepare all`, `prepare verify`, `logogram` and `--version`.
- **Model folders** go to `~/.fastink/models` when installed (`FASTINK_MODELS` or `FASTINK_HOME` to change it). A
  checkout keeps using its own `models` folder. The three C helpers build into `~/.fastink/cache/native` on first use.
- **Fixed:** the MTP head and the repacked experts are read from beside the `--model` folder, and a missing head names
  the folder to prepare (#1). `--model` is a local folder or a name in the models folder, never a Hugging Face Hub
  lookup (#2).
- **Pinned:** mlx, mlx-metal, mlx-vlm, transformers, tokenizers and tiktoken, at the tested versions. The other
  dependencies have lower bounds; `requirements-qwen4.txt` remains the full tested environment (`-c` it to install
  every package at its tested version).
- **Logogram:** `fastink logogram` records the model's expert routing for one prompt and draws it as ink on glass
  (`docs/logogram.md`). The README header is one such drawing, with a standalone renderer in `tools/glass`.
- **CI:** tests on macOS; the wheel is built and installed in a clean environment, which must contain every package of
  the tested one; a version tag publishes to PyPI by trusted publishing and creates the GitHub release. The workflows are
  adapted from Diamond Light Source's Python copier template.

## Tested

One MacBook Pro, M1 Max (32-core GPU), 32 GB, AC power, on v0.0.1's prepared model folders. Raw data, scripts and the
plan written before the runs: `bench/2026-12-17-pypi`.

- **Same replies as v0.0.1.** Two launchers served v0.0.1's smoke and retry clients (11 requests each). The first was
  the installed wheel, in a fresh environment without the lock file, so 19 unpinned packages were newer than the tested
  environment. The second was the checkout's `serve_q4.sh`. All 22 replies equalled v0.0.1's release runs (text,
  reasoning, finish reason, token counts), and so did their slots and cache paths.
- `prepare verify`: 72 files, 0 problems. The server loaded in 7.4-8.3 s. No swap-outs. Apart from macOS's shared Metal
  shader cache, the only file written was the wheel's compiled C helper, on its first run.
- **Found and fixed before release:** the first wheel did not install tiktoken, which the model's tokenizer code
  imports, so `fastink serve` failed at load. tiktoken is now pinned. That wheel was never uploaded.
- The wheel tested was built from `578b384`; later commits change only documentation, images and bench files. The
  wheel on PyPI is built by CI from the tagged commit, so it is not the same file.

## Known limitations

v0.0.1's [known limitations](https://github.com/hyperrealist/fastink/releases/tag/v0.0.1) still hold. In particular:

- Tested on one machine only, with Python 3.12 only. Text only.
- The first request in a new environment is slow: 4.1 s of prefill for 50 tokens, against 0.4 s from the second
  server process on. Seen in all four new environments so far (two in this test, two for v0.0.1). Cause untested.
- `fastink prepare all` from a fresh download, and the server on freshly converted files, are untested; this test used
  v0.0.1's prepared folders.
