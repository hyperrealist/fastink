# fastink

A decode engine and server for [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
(4-bit MLX) on Apple Silicon. It serves the OpenAI chat API and the Anthropic Messages API, so
Claude Code can run on the local model.

- **Decode** runs in hand-written Metal kernels: about 10 fused kernels per layer visit, with the
  whole step encoded into one command buffer.
- **Speculative decoding** uses the DFlash2 drafter. The GPU picks how many drafts each round
  verifies, and the loop falls back to plain steps when drafts stop landing. The full model checks
  every draft before it is used.
- **A prefix cache** is built for agent traffic. Several conversations stay in memory, system-prompt
  checkpoints are kept on disk, and a prompt that extends a cached one only prefills the new part.

## Speed

Decode tok/s, measured through the server on an M1 Max with 32 GB. Each cell is the mean over 3 seeds
at temperature 1 (the server default), with thinking effort medium and replies up to 1024 tokens. The
prompts are Claude Code-like conversations of 0.6–3.2k tokens (`tools/cc_prompts.py`).

| Conversation | Plain decode | With speculation |
|---|---|---|
| bash_tool | 72.6 | 93.5 |
| code_write | 65.2 | 102.8 |
| edit_tool | 67.3 | 94.3 |
| explain | 69.8 | 108.1 |
| prose | 64.5 | 66.8 |
| rewrite_file | 70.7 | 113.3 |

Overall that's 1.36× plain decode. These numbers come from one machine.
[fastink/HARDWARE.md](fastink/HARDWARE.md) lists what was tuned to it, and how to re-check each
setting on another Mac.

## Requirements

- **Mac:** Apple Silicon. fastink was developed and tuned on an M1 Max with 32 GB. The 4-bit model
  is 16 GB, so Macs with less memory are untested. Other chips should run it, but the tuned
  constants may not be their best.
- **macOS:** 14 or newer, since MLX 0.32.5 has no wheels for older versions. fastink was developed
  on macOS 26.
- **Python and libraries:** Python 3.12 and the versions in `requirements.txt`. mlx-vlm must be
  0.8.1 exactly.

## Setup

```sh
uv venv --python 3.12 .venv               # or: python3.12 -m venv .venv
uv pip install -r requirements.txt        # or: .venv/bin/pip install -r requirements.txt

# The model (16 GB) and the drafter (0.9 GB), at the revisions fastink was tested with:
.venv/bin/hf download lmstudio-community/Inkling-2-Mini-MLX-4bit \
    --revision af9152e595415dd13dce300f88fcadbc845fb659 --local-dir models/mlx4
.venv/bin/hf download incoai/Inkling-2-Mini-DFlash2 \
    --revision 4f9088ea66c21f2b99ed657d1941c306b03e84d2 --local-dir models/dflash2

./serve.sh                                # http://127.0.0.1:8080
```

`./serve.sh --spec-k 0` runs without the drafter. That saves ~0.75 GB of memory.

## Docs

- **[fastink/README.md](fastink/README.md):** server options, endpoints, design, and the test
  scripts.
- **[fastink/CLAUDE_CODE.md](fastink/CLAUDE_CODE.md):** using fastink with Claude Code.
- **[fastink/HARDWARE.md](fastink/HARDWARE.md):** every hardware-specific choice, the measurements
  behind it, and what was tried and rejected.
- **[fastink/MODEL.md](fastink/MODEL.md):** what the kernels assume about the checkpoint.
- **[SECURITY.md](SECURITY.md):** nothing is authenticated. The server listens on 127.0.0.1 by
  default.
- **`tools/`:** the tests, plus the benchmarks behind HARDWARE.md. Run them from the repo root with
  `PYTHONPATH=.`. Some of them use mlx-vlm's sources as test text, read from
  `.venv/lib/python3.12/site-packages`, so keep the venv at `.venv`.

## Acknowledgements

- **Inkling 2 Mini:** by Thinking Machines, Apache-2.0. The 4-bit MLX conversion is by the LM
  Studio community. The weights are not included in this repo.
- **DFlash2 drafter:** `incoai/Inkling-2-Mini-DFlash2`, Apache-2.0, from
  [DFlash](https://github.com/z-lab/dflash).
- **[MLX](https://github.com/ml-explore/mlx) and [mlx-vlm](https://github.com/Blaizzy/mlx-vlm):**
  both MIT. fastink loads the model and runs prefill through mlx-vlm, and replaces parts of it with
  its own kernels.
- **Kryzern's Ember:** a CUDA engine. fastink's drafter follows how its DFlash2 drafter works.
- **FR-Spec:** the idea behind the frequency-ranked draft vocabulary.

fastink is not affiliated with Thinking Machines, Anthropic, Apple or LM Studio.

## License

MIT, see [LICENSE](LICENSE). The model weights have their own license (Apache-2.0).
