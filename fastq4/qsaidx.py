"""QSA indexer decode step (one token, batch 1) without the per-step copies, with the same values as stock.

Stock (mlx-vlm 0.8.3 Qwen4ExpQSAIndexer.select_from_projected) in decode, per attention layer and step:
- QSAKVCache.update_indexer concatenates the new raw indexer key onto all earlier ones (1, N, 128): N rows read
  and written every step (8 MB at 32k tokens);
- every 4th step it concatenates the new pooled block key onto all cached block keys (1, 1, N/4, 128);
- the block scores cast all block keys to float32 every step (N/4 x 128 read, x 2 written).

Here:
- the raw keys live in a buffer with spare rows; a kernel writes the new row in place;
- the block keys live in a buffer with spare rows, plus a float32 mirror of them (bf16 to f32 is exact), both
  written in place when a block completes; the scores read the mirror;
- the 4 raw rows of a completed block come from the same kernel that writes the newest one (3 rows from the
  buffer, written by earlier steps, and the new key), so pooling sees the same values as stock, laid out the same.
Everything else is stock's code and op order: q layer norm, RoPE, the pooling mean, k layer norm, the f32 matmul,
relu-sum, the validity mask and argpartition. cache.index_keys and cache.index_block_keys stay views of the right
length, so state, trim and stock prefill keep working.

Ordering (as fastq4/kvplace.py): MLX does not see the in-place writes, so every kernel that reads an owned buffer
also takes an input computed from this step's live data: the write kernels take the new key and the query and
pass the query through as float32 (stock casts it too), and the scores matmul consumes that. Copies into new
buffers take the new key as an extra input. Before stock code gets a cache whose buffers we own, `_detach` swaps
in such copies. The views put on the cache carry the write kernels in their graph (mx.depends), so evaluating only
the cache, with the step's output dropped (mlx-vlm's prefill loop on a 1-token chunk), still runs them (2026-12-09).

Covered: QSAKVCache, batch 1, one token, no left padding, the cache holding raw keys and block keys from earlier
steps (block keys complete up to the previous step), more than block_topk complete blocks (below that stock
returns None and attention is dense), offsets consistent. Anything else runs stock.

Limits (as fastq4/kvplace.py). cache.index_keys and cache.index_block_keys are views of owned buffers, and MLX
treats them as ready as soon as the buffer was first made. mx.eval on them (mlx-vlm's periodic eval of the cache
state) reads nothing and is safe. Reading them on the CPU, or copying them with an op that takes no live input
(QSAKVCache.extract, filter, to_batch, a prompt cache saved to disk), while a step may still be in flight needs
mx.synchronize() first. Trim is safe: it makes new views, so the next step copies into new buffers.

FUSED_SELECT (default on since bench/2026-12-07-q4-qsasel part 2: exact, decode at 32k 0.9% faster): everything after
the scores matmul (relu, head sum, scale, mask, argpartition, cast, the -1 fill) runs as one kernel, fastq4/qsasel.py,
with the same result bit for bit (check_qsasel.py); query_ends and complete_counts are then made from Python ints (same values, shapes, dtypes), once per
step: the 10 layers of a step share the two arrays (nothing downstream writes them).

SELECT2: fastq4/qsasel2.py in place of qsasel.select (same contract, bit for bit, check_qsasel2.py 1,155 cases): one
kernel up to 8,192 blocks, two kernels above (where qsasel runs stock's ops), up to SEL2_MAX blocks. Faster than
qsasel / stock's ops at 8 of 10 block counts and slower at none (bench/2026-12-10-q4-sel2). On by default since the
engine gate (bench/2026-12-10-q4-sel2gate: 32 of 32 runs exact, code 2k to 128k); qsaidx.SELECT2 = False gives qsasel
and stock's ops as before.

SCORES2 (default since its engine gate, bench/2026-12-10-q4-scores: 32 of 32 runs exact, code 2k to 128k; decode
1.043x at 128k, 1.017x at 32k, the rest within noise): the block scores from fastq4/qsascore.py, which reads the bf16
block buffer and issues the f32 matmul's own MMA chain (the same bits as the matmul on the mirror: check_qsascore.py,
183 cases, 2026-12-10), and no f32 mirror: it is neither allocated nor written (1.28 KB per token over the 10 QSA
layers, 0.159 GiB at 128k). A covered step with SCORES2 off after steps with it on rebuilds the buffers (the mirror is
then missing). A forked cache (mtpgen.fork) whose prefill ran with SCORES2 off keeps the mirror in its snapshot.

usage: from fastq4 import qsaidx; qsaidx.install()     # STATS counts covered steps, copies, stock calls
"""
import math
from types import SimpleNamespace

import mlx.core as mx
from mlx_vlm.models.qwen4_exp import language as LANG

from fastq4 import qsascore, qsasel, qsasel2

MARGIN = 2048          # spare raw-key rows (block rows: MARGIN // compress_ratio)
FUSED_SELECT = True    # the selection tail as one kernel (fastq4/qsasel.py)
SELECT2 = True         # qsasel2 in place of qsasel, and of stock's ops above 8,192 blocks, up to SEL2_MAX blocks
SEL2_MAX = 73728       # the largest block count check_qsasel2 covers (part 3); stock above
SCORES2 = True         # the scores from qsascore (bf16 block buffer, no f32 mirror) in place of the mirror matmul
STATS = {"covered": 0, "own": 0, "stock": 0, "detach": 0, "fused": 0, "scores2": 0}
_STEP_ARR = {}         # (past_index_len, complete count) -> the query_ends and complete_counts arrays

_orig_select = LANG.Qwen4ExpQSAIndexer.select_from_projected
_K = {}

_COPY_SRC = r"""
    const uint d = thread_position_in_grid.x, r = thread_position_in_grid.y, h = thread_position_in_grid.z;
    const int n = n_in[0];
    const size_t cap = n_in[1];
    if (n < 0) { out[0] = static_cast<TO>(static_cast<float>(dep[0])); return; }   // never: binds `dep`
    const int64_t hs = NDIM == 4 ? src_strides[1] : 0;
    out[((size_t)h * cap + r) * D + d] = (int)r < n
        ? static_cast<TO>(src[(int64_t)h * hs + (int64_t)r * src_strides[NDIM - 2] + (int64_t)d * src_strides[NDIM - 1]])
        : static_cast<TO>(0.0f);
"""

# write the new raw key into row p of the raw-key buffer; q32 = float(q)
_W1_SRC = r"""
    const uint i = thread_position_in_grid.x;
    const int p = pos_in[0];
    if (i < NQ) { q32[i] = static_cast<float>(q[i]); return; }
    const uint j = i - NQ;
    if (j < D) {
        device T* kb = const_cast<device T*>(ikbuf);
        kb[(size_t)p * D + j] = knew[j];
    }
"""
# as _W1_SRC, and rows = raw rows p-CR+1 .. p (the completed block), the last one the new key
_W1B_SRC = r"""
    const uint i = thread_position_in_grid.x;
    const int p = pos_in[0];
    if (i < NQ) { q32[i] = static_cast<float>(q[i]); return; }
    const uint j = i - NQ;
    if (j < D) {
        device T* kb = const_cast<device T*>(ikbuf);
        kb[(size_t)p * D + j] = knew[j];
        rows[(CR - 1) * D + j] = knew[j];
    } else if (j < CR * D) {
        rows[j - D] = ikbuf[(size_t)(p - (CR - 1)) * D + (j - D)];
    }
"""
# write the new block key into row b of the block buffer (and of its f32 mirror: w2); pass q32 through
_W2N_SRC = r"""
    const uint i = thread_position_in_grid.x;
    if (i < NQ) { q32o[i] = q32[i]; return; }
    const uint j = i - NQ;
    if (j < D) {
        const int b = pos_in[0];
        device T* bb = const_cast<device T*>(bbuf);
        bb[(size_t)b * D + j] = pooled[j];
    }
"""
_W2_SRC = r"""
    const uint i = thread_position_in_grid.x;
    if (i < NQ) { q32o[i] = q32[i]; return; }
    const uint j = i - NQ;
    if (j < D) {
        const int b = pos_in[0];
        device T* bb = const_cast<device T*>(bbuf);
        bb[(size_t)b * D + j] = pooled[j];
        device float* mm = const_cast<device float*>(mirror);
        mm[(size_t)b * D + j] = static_cast<float>(pooled[j]);
    }
"""


def _kernel(name):
    if name not in _K:
        spec = {
            "copy": (["src", "n_in", "dep"], ["out"], _COPY_SRC, False),
            "w1": (["q", "knew", "ikbuf", "pos_in"], ["q32"], _W1_SRC, True),
            "w1b": (["q", "knew", "ikbuf", "pos_in"], ["q32", "rows"], _W1B_SRC, True),
            "w2": (["q32", "pooled", "bbuf", "mirror", "pos_in"], ["q32o"], _W2_SRC, True),
            "w2n": (["q32", "pooled", "bbuf", "pos_in"], ["q32o"], _W2N_SRC, True),
        }[name]
        _K[name] = mx.fast.metal_kernel(name=f"fastq4_qsaidx_{name}", input_names=spec[0], output_names=spec[1],
                                        source=spec[2], ensure_row_contiguous=spec[3])
    return _K[name]


def _rup(x, m):
    return (x + m - 1) // m * m


def copy_rows(src, n, cap, dep, dtype=None):
    """New buffer src.shape[:-2] + (cap, D) of `dtype`: rows [0, n) of src (axis -2), zeros after; after `dep`."""
    dtype = dtype or src.dtype
    d = src.shape[-1]
    heads = src.shape[1] if src.ndim == 4 else 1
    return _kernel("copy")(
        inputs=[src, mx.array([n, cap], dtype=mx.int32), dep],
        template=[("TO", dtype), ("NDIM", src.ndim), ("D", d)],
        grid=(d, cap, heads), threadgroup=(min(d, 256), 1, 1),
        output_shapes=[(*src.shape[:-2], cap, d)], output_dtypes=[dtype])[0]


def _w1(q, knew, ikbuf, p, block, cr):
    nq, d = q.size, knew.shape[-1]
    total = nq + (cr * d if block else d)
    return _kernel("w1b" if block else "w1")(
        inputs=[q, knew, ikbuf, mx.array([p], dtype=mx.int32)],
        template=[("T", ikbuf.dtype), ("NQ", nq), ("D", d)] + ([("CR", cr)] if block else []),
        grid=(_rup(total, 256), 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[q.shape] + ([(1, cr, d)] if block else []),
        output_dtypes=[mx.float32] + ([ikbuf.dtype] if block else []))


def _w2(q32, pooled, bbuf, mirror, b):
    nq, d = q32.size, pooled.shape[-1]
    return _kernel("w2" if mirror is not None else "w2n")(
        inputs=[q32, pooled, bbuf] + ([mirror] if mirror is not None else []) + [mx.array([b], dtype=mx.int32)],
        template=[("T", bbuf.dtype), ("NQ", nq), ("D", d)],
        grid=(_rup(nq + d, 256), 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[q32.shape], output_dtypes=[mx.float32])[0]


def _tbase(cache):
    """Leading indexer rows not in cache.index_keys (fastq4/idxtail.py), 0 without it."""
    r = cache.__dict__.get("_fq_tail")
    return 0 if r is None else r["base"]


def _stock(self, qk, cache, position_ids):
    if cache is not None and cache.__dict__.get("_fq_tail") is not None:
        from fastq4 import idxtail
        idxtail.materialize(cache)          # stock reads every row from 0
    STATS["stock"] += 1
    return _orig_select(self, qk, cache, position_ids)


def _owned(cache):
    own = cache.__dict__.get("_fq_ix")
    if own is None:
        return None
    if own["ik"] is cache.index_keys and own["bk"] is cache.index_block_keys:
        return own
    return None


def _detach(cache, dep):
    own = cache.__dict__.get("_fq_ix")
    if own is None:
        return
    cache._fq_ix = None
    if own["ik"] is cache.index_keys:
        cache.index_keys = copy_rows(own["ik"], own["ik"].shape[1], own["ik"].shape[1], dep)
    if own["bk"] is cache.index_block_keys:
        cache.index_block_keys = copy_rows(own["bk"], own["bk"].shape[2], own["bk"].shape[2], dep)
    STATS["detach"] += 1


def _covered(self, qk, cache, position_ids):
    if type(cache) is not LANG.QSAKVCache or qk.ndim != 3 or qk.shape[0] != 1 or qk.shape[1] != 1:
        return False
    ik, bk = cache.index_keys, cache.index_block_keys
    if not (isinstance(ik, mx.array) and isinstance(bk, mx.array)):
        return False
    hd, cr = self.head_dim, self.compress_ratio
    if ik.ndim != 3 or ik.shape[0] != 1 or ik.shape[2] != hd or ik.dtype != qk.dtype:
        return False
    if bk.ndim != 4 or bk.shape[:2] != (1, 1) or bk.shape[3] != hd or bk.dtype != qk.dtype:
        return False
    if cache.index_block_ratio != cr or getattr(cache, "left_padding", None) is not None:
        return False
    if LANG._qwen3_5_left_padding_info(cache) is not None:      # as stock calls it (refreshes cache metadata)
        return False
    tb = _tbase(cache)
    if not isinstance(cache.offset, int) or cache.offset != tb + ik.shape[1]:
        return False
    if getattr(cache, "index_offset", cache.offset) != cache.offset:
        return False
    if position_ids is not None and (not isinstance(position_ids, mx.array) or position_ids.shape[-1] != 1):
        return False
    n = tb + ik.shape[1] + 1
    mcb = n // cr
    # block keys complete up to the previous step: all mcb blocks, or all but the one this key completes
    return mcb > self.block_topk and (bk.shape[2] == mcb or (bk.shape[2] == mcb - 1 and n == mcb * cr))


def select_from_projected(self, qk, cache, position_ids):
    if not _covered(self, qk, cache, position_ids):
        if cache is not None and cache.__dict__.get("_fq_ix") is not None:
            _detach(cache, qk)
        return _stock(self, qk, cache, position_ids)

    nh, kh, hd, cr, topk = self.n_heads, self.kv_heads, self.head_dim, self.compress_ratio, self.block_topk
    past_len = cache.offset
    past_index_len = getattr(cache, "index_offset", past_len)
    if position_ids is None:
        position_ids = self._default_position_ids(1, past_len, 1)

    qk = qk.reshape(1, 1, nh + kh, hd)
    query = qk[:, :, :nh]
    raw_new = qk[:, :, nh:].squeeze(2)                       # (1, 1, hd)
    query = self.q_layernorm(query).transpose(0, 2, 1, 3)

    full_position_ids = LANG._append_indexer_positions(cache.index_position_ids, position_ids)
    tb = _tbase(cache)                                       # rows [0, tb) are on the host (idxtail)
    n = tb + cache.index_keys.shape[1] + 1
    mcb = n // cr
    nb = cache.index_block_keys.shape[2]
    query = self._apply_rope(query, position_ids)

    own = _owned(cache)
    if own is not None and own["mirror"] is None and not SCORES2:
        own = None                                           # made under SCORES2: no mirror to read
    if own is None or own["ikbuf"].shape[1] < n - tb or own["bbuf"].shape[2] < mcb:
        capk = _rup(n - tb + MARGIN, 256)
        capb = _rup(mcb + MARGIN // cr, 64)
        ik, bk = cache.index_keys, cache.index_block_keys
        own = {"ikbuf": copy_rows(ik, n - 1 - tb, capk, raw_new), "bbuf": copy_rows(bk, nb, capb, raw_new),
               "mirror": None if SCORES2 else copy_rows(bk, nb, capb, raw_new, mx.float32)}
        STATS["own"] += 1
    elif SCORES2:
        own["mirror"] = None                                 # not written from here on: a later step without
                                                             # SCORES2 rebuilds (above)

    block = mcb > nb
    out = _w1(query, raw_new, own["ikbuf"], n - 1 - tb, block, cr)   # tb is a multiple of cr
    q32 = out[0]
    if block:
        pooled_keys = out[1].reshape(1, 1, cr, hd)
        pooled_keys = mx.expand_dims(
            self.k_layernorm(mx.mean(pooled_keys.astype(mx.float32), axis=2).astype(raw_new.dtype)), axis=1)
        new_block_ids = mx.arange(nb, mcb, dtype=mx.int32)
        block_position_ids = full_position_ids[..., new_block_ids * cr - tb if tb else new_block_ids * cr]
        pooled_keys = self._apply_rope(pooled_keys, block_position_ids)
        if pooled_keys.dtype != own["bbuf"].dtype or pooled_keys.shape != (1, 1, 1, hd):
            # not what stock would store in the bf16 block buffer: let stock do this step (nothing ran yet)
            _detach(cache, qk)
            return _stock(self, qk.reshape(1, 1, -1), cache, position_ids)
        q32 = _w2(q32, pooled_keys, own["bbuf"], own["mirror"], nb)

    cache.index_position_ids = full_position_ids
    # views with the write(s) in their graph (q32 is the last write kernel's output; w2 writes bbuf and the mirror):
    # a caller that drops the step's output and evaluates only the cache still runs them (kvplace.py, "Dropped")
    cache.index_keys, cache.index_block_keys = mx.depends([own["ikbuf"][:, :n - tb], own["bbuf"][:, :, :mcb]], [q32])
    cache.index_block_ratio = cr
    own["ik"], own["bk"] = cache.index_keys, cache.index_block_keys
    cache._fq_ix = own
    STATS["covered"] += 1

    # stock from here, with the f32 mirror (or qsascore on the bf16 block buffer) in place of
    # pooled_keys.astype(mx.float32); both read an owned buffer and take q32, so they run after this step's writes
    left_padding = mx.zeros((1,), dtype=mx.int32)
    block_ids = mx.arange(mcb, dtype=mx.int32)
    if own["mirror"] is not None:
        scores = q32 @ own["mirror"][:, :, :mcb].transpose(0, 1, 3, 2)
    elif 2 <= nh <= 8 and mcb > hd:                          # qsascore's checked range (covered: mcb > 512)
        scores = qsascore.scores(q32, own["bbuf"][:, :, :mcb])
        STATS["scores2"] += 1
    else:                                                    # stock's expression on the view that carries q32
        scores = q32 @ cache.index_block_keys.astype(mx.float32).transpose(0, 1, 3, 2)
    if FUSED_SELECT and (mcb <= SEL2_MAX if SELECT2 else mcb < 65536):
        cc = max(past_index_len + 1, 0) // cr
        STATS["fused"] += 1
        arrs = _STEP_ARR.get((past_index_len, cc))     # the layers of a step share these (read only downstream)
        if arrs is None:
            if len(_STEP_ARR) > 64:
                _STEP_ARR.clear()
            arrs = _STEP_ARR[(past_index_len, cc)] = (mx.array([[past_index_len + 1]], dtype=mx.int32),
                                                      mx.array([[cc]], dtype=mx.int32))
        return SimpleNamespace(
            selected_blocks=(qsasel2 if SELECT2 else qsasel).select(scores, cc, topk, hd),
            query_ends=arrs[0],
            complete_counts=arrs[1],
            left_padding=left_padding,
            key_len=n,
            zero_padding=True,
        )
    scores = mx.sum(mx.maximum(scores, 0), axis=1)
    scores = scores / math.sqrt(hd)

    query_ends = past_index_len + mx.arange(1, dtype=mx.int32) + 1
    visible_counts = mx.maximum(query_ends[None] - left_padding[:, None], 0)
    complete_counts = visible_counts // cr
    valid_blocks = block_ids[None, None] < complete_counts[..., None]
    scores = mx.where(valid_blocks, scores, -mx.inf)
    selected_blocks = mx.argpartition(scores, kth=-topk, axis=-1)[..., -topk:].astype(mx.int32)
    selected_blocks = mx.where(selected_blocks < complete_counts[..., None], selected_blocks, -1)
    return SimpleNamespace(
        selected_blocks=selected_blocks,
        query_ends=mx.broadcast_to(query_ends[None], (1, 1)),
        complete_counts=complete_counts,
        left_padding=left_padding,
        key_len=n,
        zero_padding=True,
    )


def install():
    LANG.Qwen4ExpQSAIndexer.select_from_projected = select_from_projected


def uninstall():
    LANG.Qwen4ExpQSAIndexer.select_from_projected = _orig_select
