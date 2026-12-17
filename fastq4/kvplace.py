"""In-place K/V append for Qwen4 decode (one token, batch 1), with the same values as stock.

Stock (mlx-vlm 0.8.3 KVCache.update_and_fetch) writes each new K and V row with a slice assignment. MLX does
that in place only when nothing else holds the buffer (array::is_donatable in MLX 0.32.5). In a pipelined decode
the previous step is still on the GPU when the next one is encoded, and MLX keeps every input of an encoded
command buffer alive until it completes (backend/metal/eval.cpp, the completion handler's `buffers`). The
previous step's attention read a view of the cache buffer, so the assignment cannot donate and copies each
attention layer's whole K and V buffers on every step (10 x 64 MB at 32k tokens), if that reading of the source
is right: bench/2026-12-07-q4-attn/donate.py measures it.

Here a small kernel writes the row straight into the cache's buffer (const_cast, as fastink's decode kernels do)
and passes the step's queries through unchanged. The attention consumes those queries, so MLX puts a barrier
(or a fence, across command buffers) between the write and every read of the buffer in this step. A later
step's reads come after its own queries, which depend on this step through the gate (fastq4/generate.py) or the
sampled token.

The rule that keeps this safe: MLX does not know about the untracked write, so every kernel that reads the buffer
must also take an input computed from this step's live data (queries, new keys). A kernel that reads only the
buffer (a stock concatenate or slice copy) could run before the previous step's write lands when command buffers
overlap; so before stock code gets an owned cache, `_detach` swaps in copies made by a kernel with such an input.

Dropped outputs (2026-12-09). The write hangs off the queries, so a caller that drops the step's output and evaluates
only the cache would never run it: mlx-vlm's prefill loop does exactly that, and it makes a 1-token chunk when a
prompt is 2048k + 2 tokens long (min(step, remaining - 1) = 1); Qwen4's last layer is a QSA layer whose output only
the dropped logits use, so its row stayed zero. After the write, cache.keys / cache.values are therefore
mx.depends(buffers, queries' copy): the same buffers (no copy, no kernel) with the write in their graph, as
fastq4/kvprealloc.py does for chunks.

Ownership. The kernel writes only into a buffer this module allocated, at the row right after the last one it
wrote, so a view someone kept (cache.state, a prompt cache) never sees a write:
- the first eligible step on a cache, a cache whose arrays were replaced (stock update, state setter, trim to a
  view), an offset that moved (trim), or a full buffer: copy rows [0, offset) into a new buffer with MARGIN rows
  of room. The copy is a kernel that also takes the new keys as an input, so it runs after earlier in-place
  writes (MLX tracks only that input, not the untracked writes);
- otherwise write in place.

Covered: Qwen4ExpAttention._prepare_projected_qkv with a QSAKVCache, batch 1, one token, matching dtypes.
Anything else (prefill, speculative verify, batches) runs stock. Both decode branches of Qwen4ExpAttention
(the QSA dispatch and the dense parent path for short contexts) go through _prepare_projected_qkv.

usage: from fastq4 import kvplace; kvplace.install()     # STATS counts in-place writes, copies, stock calls
"""
import mlx.core as mx
from mlx_vlm.models.qwen4_exp import language as LANG

MARGIN = 2048
STEP = 256
STATS = {"inplace": 0, "own": 0, "stock": 0, "detach": 0}

_orig_prep = LANG.Qwen4ExpAttention._prepare_projected_qkv
_orig_uaf = LANG.QSAKVCache.update_and_fetch
_K = {}

_W_SRC = r"""
    const uint i = thread_position_in_grid.x;
    if (i < NQ) { q_out[i] = q[i]; return; }
    const int pos = pos_in[0];
    const size_t cap = kbuf_shape[2];
    const uint j = i - NQ;
    if (j < NKV) {
        device TK* kb = const_cast<device TK*>(kbuf);
        kb[((size_t)(j / D) * cap + pos) * D + j % D] = knew[j];
    } else if (j < 2 * NKV) {
        const uint jj = j - NKV;
        device TK* vb = const_cast<device TK*>(vbuf);
        vb[((size_t)(jj / D) * cap + pos) * D + jj % D] = vnew[jj];
    }
"""

_C_SRC = r"""
    const uint d = thread_position_in_grid.x, r = thread_position_in_grid.y, h = thread_position_in_grid.z;
    const int n = n_in[0];
    const size_t cap = n_in[1];
    if (n < 0) { out[0] = static_cast<T>(static_cast<float>(dep[0])); return; }   // never: binds `dep`
    out[((size_t)h * cap + r) * D + d] = (int)r < n
        ? src[(int64_t)h * src_strides[1] + (int64_t)r * src_strides[2] + (int64_t)d * src_strides[3]] : T(0);
"""


def _kernel(name):
    if name not in _K:
        if name == "w":
            _K[name] = mx.fast.metal_kernel(
                name="fastq4_kvplace_write", input_names=["q", "knew", "vnew", "kbuf", "vbuf", "pos_in"],
                output_names=["q_out"], source=_W_SRC, ensure_row_contiguous=True)
        else:
            _K[name] = mx.fast.metal_kernel(
                name="fastq4_kvplace_copy", input_names=["src", "n_in", "dep"], output_names=["out"],
                source=_C_SRC, ensure_row_contiguous=False)
    return _K[name]


def write(q, knew, vnew, kbuf, vbuf, pos):
    """Write knew / vnew (1, HK, 1, D) into row `pos` of kbuf / vbuf (1, HK, cap, D), in place; return a copy of
    q made by the same kernel. kbuf and vbuf must be row-contiguous (else MLX would hand the kernel a copy)."""
    hq, d = q.shape[1], q.shape[3]
    hk = knew.shape[1]
    nq, nkv = hq * q.shape[2] * d, hk * d
    total = nq + 2 * nkv
    return _kernel("w")(
        inputs=[q, knew, vnew, kbuf, vbuf, mx.array([pos], dtype=mx.int32)],
        template=[("TK", kbuf.dtype), ("NQ", nq), ("NKV", nkv), ("D", d)],
        grid=((total + 255) // 256 * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[q.shape], output_dtypes=[q.dtype])[0]


def copy_rows(src, n, cap, dep):
    """A new (1, HK, cap, D) buffer: rows [0, n) of src, zeros after. Ordered after `dep`."""
    _, hk, _, d = src.shape
    return _kernel("c")(
        inputs=[src, mx.array([n, cap], dtype=mx.int32), dep],
        template=[("T", src.dtype), ("D", d)],
        grid=(d, cap, hk), threadgroup=(min(d, 256), 1, 1),
        output_shapes=[(1, hk, cap, d)], output_dtypes=[src.dtype])[0]


def _eligible(cache, keys, values):
    k, v = cache.keys, cache.values
    return (k is not None and v is not None and isinstance(cache.offset, int) and cache.offset > 0
            and keys.ndim == 4 and keys.shape[0] == 1 and keys.shape[2] == 1 and values.shape[:3] == keys.shape[:3]
            and k.ndim == 4 and k.shape[0] == 1 and k.shape[1] == keys.shape[1] and k.shape[3] == keys.shape[3]
            and v.shape[:3] == k.shape[:3] and v.shape[3] == values.shape[3]
            and k.dtype == keys.dtype and v.dtype == values.dtype and cache.offset <= k.shape[2])


def _detach(self, keys):
    """Before stock code touches a buffer this module owns: give the cache copies made after `keys` (a live input
    of this step), so no kernel reads rows written untracked without being ordered after them."""
    own = self.__dict__.get("_fq_own")
    if own is None:
        return
    self._fq_own = None
    if own[0] is self.keys and own[1] is self.values and keys is not None and isinstance(self.offset, int):
        self.keys = copy_rows(self.keys, self.offset, self.keys.shape[2], keys)
        self.values = copy_rows(self.values, self.offset, self.values.shape[2], keys)
        STATS["detach"] += 1


def _update_and_fetch(self, keys, values):
    if not self.__dict__.get("_fq_defer", False):
        _detach(self, keys)
        return _orig_uaf(self, keys, values)
    if not _eligible(self, keys, values):
        STATS["stock"] += 1
        _detach(self, keys)
        return _orig_uaf(self, keys, values)
    prev = self.offset
    own = self.__dict__.get("_fq_own")
    if not (own is not None and own[0] is self.keys and own[1] is self.values and own[2] == prev
            and prev + 1 <= self.keys.shape[2]):
        cap = (prev + 1 + MARGIN + STEP - 1) // STEP * STEP
        self.keys = copy_rows(self.keys, prev, cap, keys)
        self.values = copy_rows(self.values, prev, cap, values)
        STATS["own"] += 1
    self.offset = prev + 1
    self._fq_own = (self.keys, self.values, prev + 1)
    self._fq_pending = (keys, values, prev)
    STATS["inplace"] += 1
    return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]


def _prepare_projected_qkv(self, q_proj_output, keys, values, cache, position_ids, position_embeddings, mask):
    if (type(cache) is not LANG.QSAKVCache or q_proj_output.ndim != 3 or q_proj_output.shape[0] != 1
            or q_proj_output.shape[1] != 1):
        return _orig_prep(self, q_proj_output, keys, values, cache, position_ids, position_embeddings, mask)
    cache._fq_defer = True
    cache._fq_pending = None
    try:
        out = _orig_prep(self, q_proj_output, keys, values, cache, position_ids, position_embeddings, mask)
    finally:
        cache._fq_defer = False
    pend = cache._fq_pending
    cache._fq_pending = None
    if pend is None:
        return out
    queries, k, v, gate, mask = out
    kn, vn, pos = pend
    qo = write(queries, kn, vn, cache.keys, cache.values, pos)
    # the same buffers, with the write in their graph: a caller that drops this step's output and evaluates only
    # the cache (mlx-vlm's prefill loop on a 1-token chunk, a drafter's cache-only step) still runs the write
    kd, vd = mx.depends([cache.keys, cache.values], [qo])
    cache.keys, cache.values = kd, vd
    cache._fq_own = (kd, vd, cache._fq_own[2])
    return qo, k, v, gate, mask


def install():
    LANG.Qwen4ExpAttention._prepare_projected_qkv = _prepare_projected_qkv
    LANG.QSAKVCache.update_and_fetch = _update_and_fetch


def uninstall():
    LANG.Qwen4ExpAttention._prepare_projected_qkv = _orig_prep
    LANG.QSAKVCache.update_and_fetch = _orig_uaf
