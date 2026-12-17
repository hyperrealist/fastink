"""No vision tower in memory until an image needs it: 0.89 GB freed for text-only work, the tower restored on first use.

Qwen4's Model (mlx-vlm 0.8.3 qwen4_exp) builds and loads a 27-block vision tower (0.89 GB of parameters,
bench/2026-12-07-q4-ctx weights_split.out) for text-only work as well. The text path never touches it: in the
qwen3_5 Model's get_input_embeddings only the pixel-values branch reads self.vision_tower (its patch embedding's
dtype, then the call).

detach(model) puts a VisionStub (an empty nn.Module) in the tower's place, so the tower's arrays are freed and the
model's parameter tree no longer counts them. The first attribute read or call on the stub restores the tower:
mlx-vlm's own load_model runs again lazily on the same folder (a second, unevaluated model object), only its vision
tower's parameters are evaluated (read from the safetensors), and that tower replaces the stub; the rest of the
second model is dropped unevaluated. The restored tower is built and loaded by the same code from the same files, so
its parameters are the ones detach freed; check_embedpf.py compares them bit for bit and runs both towers on the same
input. STATS counts detaches and restores; a text-only run must end with restores 0.

usage: from fastq4 import novision; novision.detach(model, model_path)     # after load, before the first prompt
"""
import threading
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

STATS = {"detached": 0, "restored": 0, "freed_bytes": 0}
_lock = threading.Lock()


def _default_loader(path, kwargs):
    def load():
        from mlx_vlm.utils import get_model_path, load_model
        return load_model(get_model_path(str(path)), True, **kwargs)
    return load


class VisionStub(nn.Module):
    """Stands where the vision tower was. Holds no arrays; the first use restores the tower and forwards to it."""

    def __init__(self, restore):
        super().__init__()
        object.__setattr__(self, "_fq_restore", restore)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "_fq_restore")(), name)

    def __call__(self, *args, **kwargs):
        return object.__getattribute__(self, "_fq_restore")()(*args, **kwargs)


def detach(model, model_path, loader=None, **load_kwargs):
    """Free model.vision_tower until first use. load_kwargs go to mlx_vlm.utils.load_model on restore, as they went
    to load() (strict=True and trust_remote_code=True by default, as the benches load)."""
    tower = model["vision_tower"]
    if isinstance(tower, VisionStub):
        return
    load_kwargs = {"strict": True, "trust_remote_code": True, **load_kwargs}
    load = loader or _default_loader(Path(model_path), load_kwargs)
    freed = sum(a.nbytes for _, a in _flat(tower.parameters()))

    def restore():
        with _lock:
            cur = model["vision_tower"]
            if not isinstance(cur, VisionStub):
                return cur
            other = load()
            vt = other["vision_tower"]
            mx.eval(vt.parameters())
            del other
            model.vision_tower = vt
            STATS["restored"] += 1
            return vt

    model.vision_tower = VisionStub(restore)
    del tower
    mx.clear_cache()
    STATS["detached"] += 1
    STATS["freed_bytes"] += freed


def _flat(tree, prefix=""):
    if isinstance(tree, mx.array):
        yield prefix, tree
    elif isinstance(tree, dict):
        for k, v in tree.items():
            yield from _flat(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(tree, (list, tuple)):
        for i, v in enumerate(tree):
            yield from _flat(v, f"{prefix}.{i}" if prefix else str(i))
