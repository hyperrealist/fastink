"""Two fixes mlx-vlm 0.8.3 needs for the Qwen4-35B-A3B oQ4e checkpoint, applied at run time (no library file changed).

apply() is idempotent; `fastink serve`, `fastink logogram` (capture) and scripts/q4_run.py call it before the model is
loaded.

First: the model's tokenizer (tokenization_qwen4.py, byte-identical to Qwen's) imports xgrammar inside one method,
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
MARK = "_fastink_compat"


def applied():
    import transformers.dynamic_module_utils as dmu
    return bool(getattr(dmu.get_imports, MARK, False))


def apply():
    import transformers.dynamic_module_utils as dmu
    if getattr(dmu.get_imports, MARK, False):
        return
    _get_imports = dmu.get_imports

    def get_imports(filename):
        return [i for i in _get_imports(filename) if i != "xgrammar"]

    setattr(get_imports, MARK, True)
    dmu.get_imports = get_imports

    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.qwen4_exp_mtp import Qwen4ExpMTPDraftModel
    _validate = Qwen4ExpMTPDraftModel.validate_target_compatibility

    def validate_also_qwen4_moe(self, target_model):
        target = getattr(target_model, "language_model", target_model)
        args = getattr(target, "args", None)
        if str(getattr(args, "model_type", "")) == "qwen4_moe_text":
            if getattr(args, "hc_count", None) != self.args.hc_count:
                raise ValueError("Qwen4-Exp target and MTP hc_count do not match.")
            return
        return _validate(self, target_model)

    Qwen4ExpMTPDraftModel.validate_target_compatibility = validate_also_qwen4_moe
