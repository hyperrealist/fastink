"""Keep the QSA indexer's state evaluated in dense decode steps: tie it into the step's own graph (ANOMALIES X5).

The bug. In a one-token decode step with at most block_topk complete indexer blocks (fewer than 2,052 keys at
block_topk 512, compress ratio 4), stock mlx-vlm's `select_from_projected` appends the step's raw indexer key and
position to the cache (`update_indexer`, two concatenations) and returns None before it uses them: the step's output
does not depend on the appends, so evaluating the output leaves them lazy. Stock decode evaluates the cache state
every 50 tokens (`ar.DEFAULT_CACHE_EVAL_INTERVAL`), which bounds the chain. fastq4's gated decode must turn that
interval off (fastq4/generate.py), so the chain grows by one concatenation per layer per step until the first step
past the switch reads it and evaluates all of it inside that step: +5.45 GB for a 590-token prompt
(bench/2026-12-12-q4-fctl drops_chain.py, M100k), out of memory at MLX_MAX_OPS_PER_BUFFER=100000 and a gate
timeout at 1000.

The fix. After a QSA attention call of at most MAX_T rows, the output is returned through
`mx.depends(output, [cache.index_keys, cache.index_position_ids])`, so evaluating the step evaluates that step's
appends. The values are stock's (the same stock ops build them; only the time they are evaluated changes), and the
output is the same array value. Not tied:
- calls with more than MAX_T rows (prefill chunks): prefill evaluates its chunks;
- a cache whose indexer state fastq4/qsaidx.py owns (sparse steps it covers): its writes are already in the step's
  graph through the selection;
- arrays that are not mx.array (None before the first append).
Sparse steps that stock serves already read the state; the tie adds nothing there but a graph node.

Cost: in dense steps the step now runs the indexer projection (index_qk_proj) and the two concatenations that the
bug skipped (stock's own work; a full copy of up to 2,051 x 128 bf16 keys per layer). Measured in
bench/2026-12-14-q4-idxtie.

usage: from fastq4 import idxtie; idxtie.install()      (idempotent; set_enabled(False) turns it off)
"""
import mlx.core as mx
from mlx_vlm.models.qwen4_exp import language as LANG

MAX_T = 4
STATS = {"tied": 0, "owned": 0, "untied": 0}
_state = {"on": False, "prev": None}


def _call(self, x, mask=None, cache=None, position_ids=None, position_embeddings=None):
    out = _state["prev"](self, x, mask=mask, cache=cache, position_ids=position_ids,
                         position_embeddings=position_embeddings)
    if not _state["on"] or cache is None or x.ndim != 3 or x.shape[1] > MAX_T:
        return out
    own = cache.__dict__.get("_fq_ix")
    if own is not None and own.get("ik") is getattr(cache, "index_keys", None):
        STATS["owned"] += 1
        return out
    deps = [a for a in (getattr(cache, "index_keys", None), getattr(cache, "index_position_ids", None))
            if isinstance(a, mx.array)]
    if not deps:
        STATS["untied"] += 1
        return out
    STATS["tied"] += 1
    return mx.depends(out, deps)


def install():
    """Wrap Qwen4ExpAttention.__call__ (idempotent); tie on."""
    if _state["prev"] is None:
        _state["prev"] = LANG.Qwen4ExpAttention.__call__
        LANG.Qwen4ExpAttention.__call__ = _call
    _state["on"] = True


def set_enabled(on):
    _state["on"] = bool(on)


def enabled():
    return _state["on"] and _state["prev"] is not None


def reset_stats():
    for k in STATS:
        STATS[k] = 0


def uninstall():
    if _state["prev"] is not None:
        LANG.Qwen4ExpAttention.__call__ = _state["prev"]
        _state["prev"] = None
    _state["on"] = False
