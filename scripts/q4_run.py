"""Launcher: run a script or module from mlx-vlm 0.8.3 with two fixes it needs for this checkpoint.

usage: .venv-qwen4/bin/python bench/2026-12-06-qwen4-speed/q4_run.py (SCRIPT | -m MODULE) [ARGS...]

The model's tokenizer (tokenization_qwen4.py, byte-identical to Qwen's) imports xgrammar inside one method,
init_xgrammar, which only grammar-constrained decoding (SGLang) calls. transformers scans every import in a
remote-code file and refuses to load it when one is missing. This skips that one name instead of installing
xgrammar (and its torch dependency) into the reference environment. Nothing in the generation path changes.

Second: mlx-vlm loads this checkpoint (config model_type `qwen4_moe`) with its `qwen4_moe` module, which reuses
the `qwen4_exp` model classes (models/qwen4_moe/__init__.py imports them) but names the text config
`qwen4_moe_text`. The MTP drafter's target check (Qwen4ExpMTPDraftModel.validate_target_compatibility) only
accepts names starting with `qwen4_exp`, so speculation is refused as shipped. This lets the check accept
`qwen4_moe_text` too and keeps its other check (the hyper-connection count must match). The classes are the
same, so the drafter runs as it would on a `qwen4_exp` checkpoint; acceptance rates are recorded to show it.
"""
import runpy
import sys

import transformers.dynamic_module_utils as dmu

_get_imports = dmu.get_imports
dmu.get_imports = lambda filename: [i for i in _get_imports(filename) if i != "xgrammar"]

from mlx_vlm.speculative.drafters.qwen4_exp_mtp.qwen4_exp_mtp import Qwen4ExpMTPDraftModel

_validate = Qwen4ExpMTPDraftModel.validate_target_compatibility


def _validate_also_qwen4_moe(self, target_model):
    target = getattr(target_model, "language_model", target_model)
    args = getattr(target, "args", None)
    if str(getattr(args, "model_type", "")) == "qwen4_moe_text":
        if getattr(args, "hc_count", None) != self.args.hc_count:
            raise ValueError("Qwen4-Exp target and MTP hc_count do not match.")
        return
    return _validate(self, target_model)


Qwen4ExpMTPDraftModel.validate_target_compatibility = _validate_also_qwen4_moe

if sys.argv[1] == "-m":
    mod = sys.argv[2]
    sys.argv = [mod] + sys.argv[3:]
    runpy.run_module(mod, run_name="__main__", alter_sys=True)
else:
    path = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(path, run_name="__main__")
