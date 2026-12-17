"""QSA prefill attention with fastq4/qsapf.py's SKIP kernel (PF = 0, SKIP = 1) only for chunks that start before the
indexer's budget, i.e. where the selected-block lists carry -1 padding; every other chunk goes to the kernel
installed before (fastq4/qsa.py's in the engine). Meant to be bit-exact against stock mlx-vlm 0.8.3.

Why only those chunks: bench/2026-12-07-q4-qsapf Stage 0 measured pf0s1 at 1.23-1.24x fastq4/qsa.py's kernel at
past 0 (about half of the selected slots are padding there) and inconclusive at past 2,048 and 30,000 (0.95-1.15x,
rounds disagree). In Qwen4 the budget is 2,048 positions (512 blocks of 4), so a chunk whose first query sits at
position < 2,048 has padded slots; with 2,048-token chunks that is the first chunk of every prompt.

The decision uses only shapes (no evaluation): past = keys.shape[2] - queries.shape[2] (prefill keys come back sliced
to the cache offset, which is past + chunk length), padded if past < topk_blocks * block_size. A wrong guess costs
only speed: both kernels are exact on every input (qsapf Stage 0, P1).

`install()` after fastq4/qsa.py's install. Decode (one query) does not reach this function.
"""
from mlx_vlm.models.qwen4_exp import qsa_kernel as QK

from fastq4 import qsapf

STATS = {"skip": 0, "other": 0}
_prev = None


def sparse_attention(queries, keys, values, block_indices, query_ends, *, scale, block_size, **kw):
    past = keys.shape[2] - queries.shape[2]
    if past < block_indices.shape[-1] * block_size:
        STATS["skip"] += 1
        return qsapf.sparse_attention(queries, keys, values, block_indices, query_ends, scale=scale,
                                      block_size=block_size, pf=0, skip=1, **kw)
    STATS["other"] += 1
    return _prev(queries, keys, values, block_indices, query_ends, scale=scale, block_size=block_size, **kw)


def install():
    global _prev
    if _prev is None:
        _prev = QK.qsa_sparse_attention
    QK.qsa_sparse_attention = sparse_attention


def uninstall():
    global _prev
    if _prev is not None:
        QK.qsa_sparse_attention = _prev
        _prev = None


def stats():
    return dict(STATS, installed=_prev is not None)
