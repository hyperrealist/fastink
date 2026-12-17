"""Per-chunk prompt embeddings for text prompts: the same chunk inputs as stock, without the whole prompt's embedding
buffer in memory.

Stock generate_step (mlx-vlm 0.8.3 generate/ar.py) calls model.get_input_embeddings once for the whole prompt. For
text (no pixel values) Qwen4's (qwen3_5 Model.get_input_embeddings) returns embed_tokens(input_ids) together with
the mrope position_ids and rope_deltas of the whole prompt. The chunk loop passes inputs_embeds[:, :n] to each pass
and keeps inputs_embeds[:, n:], a view of the same buffer, so the whole prompt's embeddings (2,048 bf16 values, 4.1
KB per token: 0.82 GB at 200k) stay in memory until the last token (bench/2026-12-07-q4-ctx, "Where the memory goes").

Here, when generate_step itself asks for a text prompt's embeddings, get_input_embeddings returns stock's
position_ids and rope_deltas (computed by stock on the whole prompt, unchanged) and, in place of inputs_embeds, a
ChunkEmbeds. A ChunkEmbeds holds token ids (4 B per token). It answers .shape, and the two-axis slices the chunk loop
takes ([:, :n], [:, n:]), with ChunkEmbeds of the sliced ids. A wrapper on the language model's __call__ turns a
ChunkEmbeds into embed_tokens(its ids) just before the pass, so a chunk's embeddings exist only during its pass. The
embedding is a row lookup with per-row dequantization, so embed_tokens(ids[:, a:b]) is embed_tokens(ids)[:, a:b]
bit for bit; check_embedpf.py checks this on the model's own table, over a whole 200k-token prompt.

While stock's get_input_embeddings runs for a prompt that will be chunked, CHUNKING is True: its whole-prompt
embed_tokens(input_ids) is dropped unevaluated, and a table kept off the GPU (fastq4/embedhost.py), which cannot look
rows up lazily, returns a placeholder for that call instead of reading every row of the prompt on the host.

Anything else asked of a ChunkEmbeds (another attribute or index) is answered from the whole prompt's embeddings,
computed then, as stock would have them; STATS["fallback"] counts these. Other callers of get_input_embeddings
(batch generation, the server's prompt cache) get stock's result.

usage: from fastq4 import embedpf; embedpf.install(model)     # after the other fastq4 installs
"""
import inspect
import sys

from mlx_vlm.generate import ar

STATS = {"chunked": 0, "stock": 0, "passes": 0, "slices": 0, "fallback": 0}
CHUNKING = False   # see the module docstring
# generate_step is wrapped by @on_generation_stream (functools.wraps); the frame that calls get_input_embeddings
# runs the inner function's code
_GEN_CODE = inspect.unwrap(ar.generate_step).__code__
_orig_gie = None
_orig_call = None
_cls_model = None
_cls_lm = None
_had_own = False


class ChunkEmbeds:
    __slots__ = ("embed", "ids", "shape")

    def __init__(self, embed, ids, hidden):
        self.embed = embed
        self.ids = ids
        self.shape = (*ids.shape, hidden)

    @property
    def ndim(self):
        return 3

    def __getitem__(self, idx):
        if isinstance(idx, tuple) and len(idx) == 2 and all(isinstance(s, slice) for s in idx):
            STATS["slices"] += 1
            return ChunkEmbeds(self.embed, self.ids[idx], self.shape[2])
        STATS["fallback"] += 1
        return self.materialize()[idx]

    def materialize(self):
        return self.embed(self.ids)

    def __getattr__(self, name):
        STATS["fallback"] += 1
        return getattr(self.materialize(), name)


def get_input_embeddings(self, input_ids=None, pixel_values=None, **kwargs):
    global CHUNKING
    chunk = not (pixel_values is not None or kwargs.get("pixel_values_videos") is not None or input_ids is None
                 or input_ids.ndim != 2 or sys._getframe(1).f_code is not _GEN_CODE)
    CHUNKING = chunk
    try:
        out = _orig_gie(self, input_ids, pixel_values, **kwargs)
    finally:
        CHUNKING = False
    if not chunk:
        STATS["stock"] += 1
        return out
    embeds = out.inputs_embeds          # lazy and never evaluated: dropped here
    STATS["chunked"] += 1
    out.inputs_embeds = ChunkEmbeds(self.language_model.model.embed_tokens, input_ids, embeds.shape[2])
    return out


def _lm_call(self, inputs, inputs_embeds=None, mask=None, cache=None, **kwargs):
    if isinstance(inputs_embeds, ChunkEmbeds):
        STATS["passes"] += 1
        inputs_embeds = inputs_embeds.materialize()
    return _orig_call(self, inputs, inputs_embeds, mask, cache, **kwargs)


def install(model):
    global _orig_gie, _orig_call, _cls_model, _cls_lm, _had_own
    if _orig_gie is not None:
        raise RuntimeError("already installed")
    if inspect.unwrap(ar.generate_step).__code__ is not _GEN_CODE:
        raise RuntimeError("mlx_vlm.generate.ar.generate_step was replaced")
    _cls_model, _cls_lm = type(model), type(model.language_model)
    _had_own = "get_input_embeddings" in _cls_model.__dict__
    _orig_gie = _cls_model.get_input_embeddings
    _orig_call = _cls_lm.__call__
    _cls_model.get_input_embeddings = get_input_embeddings
    _cls_lm.__call__ = _lm_call


def uninstall():
    global _orig_gie, _orig_call
    if _orig_gie is None:
        return
    if _cls_model.__dict__.get("get_input_embeddings") is get_input_embeddings:
        if _had_own:
            _cls_model.get_input_embeddings = _orig_gie
        else:
            del _cls_model.get_input_embeddings
    if _cls_lm.__call__ is _lm_call:
        _cls_lm.__call__ = _orig_call
    _orig_gie = _orig_call = None
