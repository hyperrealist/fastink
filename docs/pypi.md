# fastink

fastink is a research inference engine for Apple Silicon, built on MLX and mlx-vlm with custom Metal kernels. It
runs [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (mlx-community's oQ4e 4-bit MLX conversion) on one
32 GB Mac behind an OpenAI- and Anthropic-compatible server on localhost, text only, with up to 524,288 tokens of
context and the K/V cache in BF16.

It is one person's research engine, tested on one machine (MacBook Pro, M1 Max, 32 GB). Expect rough edges. The
measurements, their limits and the research notebook are in the repository:
[github.com/hyperrealist/fastink](https://github.com/hyperrealist/fastink).

## Requirements

- A Mac with Apple Silicon and 32 GB of memory (tested only on an M1 Max with 32 GB; 16 GB Macs are not supported),
  macOS 14 or newer.
- Python 3.12 and the Xcode command line tools (`clang`, for three small C helpers built on first use).
- About 100 GB free on the internal SSD for the model folders.

## Install, prepare, run

```sh
uv tool install --python 3.12 fastink      # or: pip install fastink (Python 3.12)
fastink prepare all                         # download (35 GB) + one-off conversion steps, CPU only
fastink prepare verify                      # every file against the release's manifest
fastink serve                               # http://127.0.0.1:8080/v1 and /v1/messages
```

The model folders go to `~/.fastink/models` (`FASTINK_MODELS` to change it). mlx, mlx-metal, mlx-vlm, transformers,
tokenizers and tiktoken are pinned to the tested versions; fastink replaces parts of mlx-vlm 0.8.3's Qwen4 code at run
time. The full tested environment is
[requirements-qwen4.txt](https://github.com/hyperrealist/fastink/blob/main/requirements-qwen4.txt) (`-c` it to install
with every package at its tested version).

The model's tokenizer and chat rendering run Python code shipped in the model repository (`trust_remote_code`), as
with any loader of this model. The server is not authenticated and listens on 127.0.0.1 only; see
[SECURITY.md](https://github.com/hyperrealist/fastink/blob/main/SECURITY.md).

## Documentation

- [README](https://github.com/hyperrealist/fastink#readme): results with their scope, memory gears, how it works,
  known limits.
- [Release notes](https://github.com/hyperrealist/fastink/releases).
- [Logogram](https://github.com/hyperrealist/fastink/blob/main/docs/logogram.md): `fastink logogram` draws the
  model's expert routing for one prompt.

MIT licensed; the model is Apache-2.0 and is downloaded from Hugging Face, not distributed here
([third-party notices](https://github.com/hyperrealist/fastink/blob/main/THIRD_PARTY_NOTICES.md)).
