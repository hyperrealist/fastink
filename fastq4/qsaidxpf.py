"""QSA indexer selection for prompt chunks in row blocks: the same selected blocks as stock without the whole chunk's
score matrix in memory.

Stock (mlx-vlm 0.8.3 Qwen4ExpQSAIndexer.select_from_projected), for a chunk of T query tokens against N complete
4-token blocks, builds the scores of every query against every block at once: (1, 4 heads, T, N) float32 from the
matmul, a second array of that size from the relu, then (1, T, N) arrays for the head sum, the scale, the mask and
argpartition. At 2,048-token chunks that is 8.2 KB per token of context for each 4-head array, the main part of the
16-19 KB per token chunk transient that stops prefill at 57k (bench/2026-12-07-q4-ctx). At 200k it is about 4.2 GB
per QSA layer call (MLX peak, random-data micro, 2026-12-08).

Here the same ops run on R query rows at a time (R = 128, or 64 when 128 rows would make two blocks in flight exceed
BUDGET bytes, at about 86 B per row and block), and their selected_blocks are concatenated along the query axis.
Every op of the tail is per query row (the matmul's rows, the head sum, the mask, argpartition along the block
axis), so each row's result is stock's. Measured on random data (micro, 2026-12-08, development): selected_blocks
equal to stock's, order included, for R = 64 to 1,000 at 13 shapes (T 2 to 2,048, N 0 to 14,336, past 0 to 55,296,
N < block_topk included); R = 1 changes the order within a row (another matmul kernel), never the set, and is
not used. check_qsaidxpf.py repeats this through the whole function and caches against stock.

Memory. MLX allocates an op's output when the op is encoded, and frees it when its command buffer completes, so
building all blocks lazily keeps their arrays alive together (no gain, micro). Each block but the last is therefore
committed with mx.async_eval, and then the previous block is waited for, so at most two blocks are in flight
(fastq4/prefill.py's EARLY also evaluates inside a pass). Micro at N = 50,000 (200k context): peak 0.56 GB at R = 128
against 4.2 GB for stock, and 96 against 167-186 ms.

Where it runs (2026-12-08, bench/2026-12-08-q4-pfwin, exploratory screens, whole engine, 2,048-token chunks). The
committed blocks cost time over part of the context range: +170 to +430 ms per chunk against the engine without them
from about 14k to 39k of context (N about 3,600 to 10,200), nothing measurable from 41k to 51k (N 10,750 to 12,800,
the deepest measured). The cause is the waits, not the row blocks: the same blocks all lazy, or committed with no
wait, are as fast as stock; waiting for the block 2 or 4 back instead of the one before costs as much or more, and
also after 41k; 512-row blocks cost more, from about 6k. Not understood. Stock's tail adds about 16 KB per token of
context to the chunk peak (it reaches MLX's 26.3 GB limit at about 86k, against 135k here). So stock's tail runs up to
MIN_BLOCKS blocks (12,288 = 49,152 tokens of context), where the chunk peak is still about 1.5 GB under the limit, and
the committed blocks above it. SYNC and LAG are the screens' knobs (diagnostics).

Covered: more than one query token, batch 1, no qsaidx-owned buffers in the cache (else qsaidx's own detach runs
first, as before its stock fallback), more than MIN_BLOCKS complete blocks, and a full score matrix (4 x T x N x 4 B)
above MIN_MATRIX bytes. One-token
calls go to the function installed before this one (qsaidx's decode path, or stock). Everything before the scores is
stock's code, copied: the q layer norm, update_indexer, RoPE, the pooled block keys and their cache.

usage: from fastq4 import qsaidxpf; qsaidxpf.install()     # after qsaidx.install(); STATS counts calls and blocks
"""
import math
from types import SimpleNamespace

import mlx.core as mx
from mlx_vlm.models.qwen4_exp import language as LANG

ROWS = 128            # query rows per block (multiples of 64: stock's matmul values and order, micro)
MIN_ROWS = 64
GRAIN = 64            # rows_for rounds down to a multiple of this (16, 32 and 48 rows: bit-identical too, micro 2026-12-08)
BUDGET = 256e6        # bytes for two blocks in flight, about 86 B per (row, block)
MIN_MATRIX = 32e6     # below this full 4-head score matrix size, stock's single-matrix tail
MIN_BLOCKS = 12288    # at or below this many complete blocks (49,152 tokens of context), stock's single-matrix tail
SYNC = True           # commit each block and wait for the one before (False: all blocks lazy, no memory gain; diagnostics)
LAG = 1               # after committing block i, wait for block i - LAG (0: commit without waiting; diagnostics)
STATS = {"blocked": 0, "blocks": 0, "single": 0, "prev": 0}
SPILL = None          # fastq4/idxtail.py sets its spill(cache, upto) here
ONE = False           # wait for each committed block before building the next: one block in flight (same ops; spikes run)

_stock = LANG.Qwen4ExpQSAIndexer.select_from_projected
_prev = None


def rows_for(n_blocks):
    r = int(BUDGET / (86 * max(n_blocks, 1))) // GRAIN * GRAIN
    return max(MIN_ROWS, min(ROWS, r))


def select_from_projected(self, qk, cache, position_ids):
    batch, seq_len, _ = qk.shape
    if seq_len == 1 or batch != 1:
        STATS["prev"] += 1
        return _prev(self, qk, cache, position_ids)
    if cache is not None and cache.__dict__.get("_fq_ix") is not None:
        from fastq4 import qsaidx
        qsaidx._detach(cache, qk)
    tb = 0
    if cache is not None and cache.__dict__.get("_fq_tail") is not None:
        from fastq4 import idxtail
        if idxtail.need_all(cache) or getattr(cache, "left_padding", None) is not None:
            idxtail.materialize(cache)
        tb = idxtail.base(cache)        # rows [0, tb) are on the host; the selection below reads none of them

    # ---- stock, copied (mlx-vlm 0.8.3 language.py, select_from_projected up to the scores)
    past_len = cache.offset if cache is not None else 0
    past_index_len = getattr(cache, "index_offset", past_len)
    if position_ids is None:
        position_ids = self._default_position_ids(batch, past_len, seq_len)

    qk = qk.reshape(batch, seq_len, self.n_heads + self.kv_heads, self.head_dim)
    query = qk[:, :, : self.n_heads]
    raw_keys = qk[:, :, self.n_heads :].squeeze(2)
    query = self.q_layernorm(query).transpose(0, 2, 1, 3)

    if cache is not None:
        raw_keys, full_position_ids = cache.update_indexer(raw_keys, position_ids)
    else:
        full_position_ids = position_ids

    key_len = tb + raw_keys.shape[1]
    max_complete_blocks = key_len // self.compress_ratio
    if seq_len == 1 and max_complete_blocks <= self.block_topk:
        return None

    query = self._apply_rope(query, position_ids)
    left_padding = getattr(cache, "left_padding", None)
    padding_info = LANG._qwen3_5_left_padding_info(cache)
    zero_padding = padding_info is None or padding_info[1] == 0
    if not isinstance(left_padding, mx.array) or left_padding.ndim == 0:
        left_padding = mx.zeros((batch,), dtype=mx.int32)
    else:
        left_padding = left_padding[:batch].astype(mx.int32)

    block_ids = mx.arange(max_complete_blocks, dtype=mx.int32)
    block_starts = left_padding[:, None] + block_ids[None] * self.compress_ratio
    cached_block_keys = getattr(cache, "index_block_keys", None)
    cached_block_ratio = getattr(cache, "index_block_ratio", None)
    can_reuse_blocks = (
        zero_padding
        and isinstance(cached_block_keys, mx.array)
        and cached_block_keys.ndim == 4
        and cached_block_keys.shape[0] == batch
        and cached_block_keys.shape[1] == 1
        and cached_block_keys.shape[-1] == self.head_dim
        and cached_block_keys.shape[2] <= max_complete_blocks
        and cached_block_ratio == self.compress_ratio
    )
    first_new_block = cached_block_keys.shape[2] if can_reuse_blocks else 0
    new_block_ids = mx.arange(first_new_block, max_complete_blocks, dtype=mx.int32)
    if tb and (not zero_padding or first_new_block * self.compress_ratio < tb):
        # stock would read rows that are on the host: put them back (this chunk's keys are already appended)
        from fastq4 import idxtail
        idxtail.materialize(cache)
        raw_keys, full_position_ids, tb = cache.index_keys, cache.index_position_ids, 0
    if zero_padding:
        new_token_start = first_new_block * self.compress_ratio
        complete_key_len = max_complete_blocks * self.compress_ratio
        pooled_keys = raw_keys[:, new_token_start - tb:complete_key_len - tb].reshape(
            batch,
            max_complete_blocks - first_new_block,
            self.compress_ratio,
            self.head_dim,
        )
    else:
        block_token_indices = (
            block_starts[..., None]
            + mx.arange(self.compress_ratio, dtype=mx.int32)[None, None]
        )
        safe_token_indices = mx.minimum(block_token_indices, key_len - 1)
        flat_token_indices = safe_token_indices.reshape(batch, -1)
        flat_token_indices = mx.broadcast_to(
            flat_token_indices[..., None],
            (*flat_token_indices.shape, self.head_dim),
        )
        pooled_keys = mx.take_along_axis(raw_keys, flat_token_indices, axis=1)
        pooled_keys = pooled_keys.reshape(
            batch, max_complete_blocks, self.compress_ratio, self.head_dim
        )
    if max_complete_blocks > first_new_block:
        pooled_keys = mx.expand_dims(
            self.k_layernorm(
                mx.mean(pooled_keys.astype(mx.float32), axis=2).astype(
                    raw_keys.dtype
                )
            ),
            axis=1,
        )
        if zero_padding:
            block_position_ids = full_position_ids[
                ..., new_block_ids * self.compress_ratio - tb if tb else new_block_ids * self.compress_ratio
            ]
        elif full_position_ids.ndim == 3:
            safe_block_starts = mx.minimum(block_starts, key_len - 1)
            position_indices = mx.broadcast_to(
                safe_block_starts[None],
                (full_position_ids.shape[0], *safe_block_starts.shape),
            )
            block_position_ids = mx.take_along_axis(
                full_position_ids, position_indices, axis=2
            )
        else:
            safe_block_starts = mx.minimum(block_starts, key_len - 1)
            block_position_ids = mx.take_along_axis(
                full_position_ids, safe_block_starts, axis=1
            )
        pooled_keys = self._apply_rope(pooled_keys, block_position_ids)
        if can_reuse_blocks and first_new_block > 0:
            pooled_keys = mx.concatenate([cached_block_keys, pooled_keys], axis=2)
    else:
        pooled_keys = (
            cached_block_keys
            if cached_block_keys is not None
            else mx.zeros((batch, 1, 0, self.head_dim), dtype=raw_keys.dtype)
        )

    if zero_padding and cache is not None:
        cache.index_block_keys = pooled_keys
        cache.index_block_ratio = self.compress_ratio
        if SPILL is not None:
            SPILL(cache, complete_key_len)
    elif cache is not None:
        clear_index_blocks = getattr(cache, "clear_index_blocks", None)
        if callable(clear_index_blocks):
            clear_index_blocks()
    # ---- end of the copy

    q32 = query.astype(mx.float32)
    keys_t = pooled_keys.astype(mx.float32).transpose(0, 1, 3, 2)
    query_ends = past_index_len + mx.arange(seq_len, dtype=mx.int32) + 1
    visible_counts = mx.maximum(query_ends[None] - left_padding[:, None], 0)
    complete_counts = visible_counts // self.compress_ratio

    n_blocks = max_complete_blocks
    rows = rows_for(n_blocks)
    if seq_len <= rows or n_blocks <= MIN_BLOCKS or 4.0 * self.n_heads * seq_len * n_blocks <= MIN_MATRIX:
        STATS["single"] += 1
        spans = [(0, seq_len)]
    else:
        STATS["blocked"] += 1
        spans = [(r0, min(seq_len, r0 + rows)) for r0 in range(0, seq_len, rows)]
    outs = []
    for r0, r1 in spans:
        cc = complete_counts[:, r0:r1] if len(spans) > 1 else complete_counts
        q = q32[:, :, r0:r1] if len(spans) > 1 else q32
        # stock's tail on these rows, op for op
        scores = q @ keys_t
        scores = mx.sum(mx.maximum(scores, 0), axis=1)
        scores = scores / math.sqrt(self.head_dim)
        valid_blocks = block_ids[None, None] < cc[..., None]
        scores = mx.where(valid_blocks, scores, -mx.inf)
        if max_complete_blocks < self.block_topk:
            scores = mx.pad(
                scores,
                [(0, 0), (0, 0), (0, self.block_topk - max_complete_blocks)],
                constant_values=-mx.inf,
            )
        selected = mx.argpartition(scores, kth=-self.block_topk, axis=-1)[
            ..., -self.block_topk :
        ].astype(mx.int32)
        selected = mx.where(selected < cc[..., None], selected, -1)
        if SYNC and r1 < seq_len and ONE:
            mx.eval(selected)
        elif SYNC and r1 < seq_len:   # all blocks but the last: commit, then wait for the one LAG blocks before
            mx.async_eval(selected)
            if LAG and len(outs) >= LAG:
                mx.eval(outs[-LAG])
        outs.append(selected)
        STATS["blocks"] += 1
    selected_blocks = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)

    return SimpleNamespace(
        selected_blocks=selected_blocks,
        query_ends=mx.broadcast_to(query_ends[None], (batch, seq_len)),
        complete_counts=complete_counts,
        left_padding=left_padding,
        key_len=key_len,
        zero_padding=zero_padding,
    )


def install():
    global _prev
    cur = LANG.Qwen4ExpQSAIndexer.select_from_projected
    if cur is not select_from_projected:
        _prev = cur
        LANG.Qwen4ExpQSAIndexer.select_from_projected = select_from_projected


def uninstall():
    if _prev is not None:
        LANG.Qwen4ExpQSAIndexer.select_from_projected = _prev
