# Model-specific assumptions (Inkling 2 Mini, 4-bit MLX)

fastink is not a general Inkling 2 runtime. Its Metal kernels hard-code the shapes of one
checkpoint, `models/mlx4` (Inkling 2 Mini, `inkling2_loop`, 4-bit). This file lists what they
assume, so that a new checkpoint (a larger Inkling, a different quantization) is either checked
quickly or known to need kernel work. For hardware-specific choices see [HARDWARE.md](HARDWARE.md).

## Checked when the engine loads

`engine.py` `_check_model` and the row check in `Engine.__init__` refuse a model that differs
in any of these, with a message naming the field. Without them, a mismatch would produce wrong
tokens rather than an error.

| Assumption | Value | Hard-coded in |
|---|---|---|
| Hidden size | 2304 | `kern.py` `D`, `engine.py` `D` |
| Attention heads, global and sliding (q, kv, head dim) | 24, 8, 128 (GQA group 3) | `kern.py` prep/attention slots (`[0,24)` q, `[24,32)` k, `[32,40)` v, `[40,64)` r), conv state 8 × 128 = 1024 channels; `band_attn.py` `D = 128` |
| Relative-position bias: `d_rel`, `rel_extent` | 16, 1024 | `kern.py` attention (`rr[16]`, `bias[1024]`), `band_attn.py` |
| Sliding window | 1024 | `kern.py` attention `WIN` |
| Loop core layers | 6–18 | `engine.py` `CORE0`, `CORE1` (prelude replay and message bank) |
| Experts per token, route scale | 8, 8.0 | `kern.py` router (top-8, `* 8.f`), `experts` (`K = 8`) |
| Fused q/r/gate/sink/k/v projection rows | sliding: k at 6552, v at 7576; global: k 6552, k conv weights 7576, v 7608, v conv weights 8632 | `engine.py` `offs`, `b1`/`b2`; `kern.py` `GATE_OFF` 3456, `SINK_OFF` 6528 |
| Attention projections' quantization | affine, 4-bit, group size 64 | `engine.py` (assert), `kern.py` qmv |
| Expert weights' quantization | nvfp4 or mxfp8 | `engine.py` (assert), `kern.py` / `moe_kernels.py` expert kernels; `prefill_moe.py` (other formats, or mxfp8 scale bytes more than 28 apart, fall back to stock prefill) |

These follow from the model's config and weights, and the kernels' launch shapes are derived
from them. Changing one means editing the kernel source, not a parameter.

## Not checked

- **Global KV cache format** (`prefill_attn.py` `QSinkCache`): 8 kv heads × 128, int8 K/V
  with per-row scales. It follows the head shape above.
- **Chat template tokens.** The prefix cache places checkpoints after `<|end_message|>` and
  finds the first user turn by `<|message_user|>` (`server.py` `set_tokens`).
  `anthropic_api.py` and `server.py` parse `<|message_model|>`, `<|content_thinking|>`,
  `<|content_text|>` and `<|content_invoke_tool_json|>`. A template change breaks prefix reuse
  (prompts still run, uncached) and tool-call parsing.
- **Dynamic K's acceptance tables** (`spec.ACC_EDGES`, `ACC_T1`, `ACC_GREEDY`). They map the
  drafter's confidence to the chance the target accepts a draft. They were calibrated for this model with
  the DFlash2 drafter in `models/dflash2`, on Claude Code-like prompts. With a different checkpoint or
  drafter, re-run `tools/dynk_calib.py` (~15 min) and paste its tables. Wrong tables keep the output exact
  but pick too few or too many drafts per round.
- **mlx-vlm internals.** `prefill_attn.py` replaces the attention `__call__` of mlx-vlm's
  `inkling2` model, and the engine reads its module attributes (`k_sconv`, `controllers`,
  `message_queries`, ...). An mlx-vlm upgrade that renames these fails at load, but one that
  changes what the stock attention computes would only show as a wrong result.
  After upgrading mlx-vlm, run the model checks in the README.

## Adopting a different checkpoint

1. Start the server. If `_check_model` refuses the model, the message lists which kernels are
   affected (table above).
2. Same shapes, different weights (e.g. a fine-tune): run `tools/test_engine.py` (engine
   decode vs mlx-vlm decode, teacher-forced) and `tools/band_e2e.py` (fused prefill attention
   vs the MLX-op path). Top-1 tokens should agree and logit differences stay at fp16 noise.
3. Different shapes: the decode kernels in `kern.py`, the expert kernels and `band_attn.py`
   need new constants and re-tuning (HARDWARE.md). The prefill path (mlx-vlm plus
   `prefill_attn.py`) is the reference to check them against.
