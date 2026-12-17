"""K/V cache for Qwen4 prompt chunks (prefill, batch 1) written in place into one preallocated buffer per attention
layer, with the same values as stock and without stock's per-chunk copies. Meant to be bit-exact against stock
mlx-vlm 0.8.3.

Stock (mlx-vlm 0.8.3 KVCache.update_and_fetch, step 256) grows the cache for every 2,048-token chunk: it makes a zero
block, concatenates the whole cache with it into a new buffer, and writes the chunk into that. The old buffer stays
allocated until the command buffer that read it completes, so each attention layer briefly holds its K and V twice
(2 KB per token of context per layer, bf16, 2 KV heads x 256). bench/2026-12-08-q4-mem measured a chunk transient of
1.55-1.69 GB + 1.8-4.8 KB per token; the per-token part fits one to two layers' old buffers in flight. The prefill
attention wrappers (fastq4/qsa.py's and fastq4/qsapf.py's, like stock's) call mx.contiguous on keys and values,
which copies them whenever they are a view with room after them.

Here:
- the first chunk on a cache allocates K and V buffers (1, HK, cap, D) with a kernel (kvplace.copy_rows: rows [0,
  offset) copied from the cache if it already has some, zeros after);
- every chunk is written into rows [offset, offset + n) by a kernel whose output is a one-element token; the
  chunk's queries are copied by a kernel that takes the token (as fastq4/kvplace.py's write passes them through
  for one row), so the attention, which consumes those queries, runs after the write. update_and_fetch returns
  views of rows [0, offset), as stock does. Afterwards cache.keys / cache.values are mx.depends(buffers, token):
  the same buffers (no copy) with the write in their graph. mlx-vlm's prefill loop evaluates only the caches'
  state, and Qwen4's last layer is a QSA layer whose chunk output nothing else uses, so without this its writes
  would never run (the queries' copy is not needed for that, so the last layer's query projection stays as dead
  in prefill as in stock);
- the prefill attention reads those views in place: fastq4/qsa.py's and fastq4/qsapf.py's kernels (fastq4/qsalen.py's
  run-time-length versions when that is installed) with the K and V base pointers taken from the inputs' strides
  instead of key_length * D_SIZE. For a row-contiguous input the two are the same address; nothing else in the
  kernels changes. The views are recognised by identity: update_and_fetch leaves them on the cache, and a wrapper
  of LANG.dispatch_qsa_attention shows that cache to the attention and drops them after the call. Any other input
  goes to the function installed before, unchanged;
- after the chunk, cache._fq_own = (keys, values, offset), the tuple fastq4/kvplace.py checks, so decode writes into
  the same buffer in place instead of copying the cache at its first step (when the buffer has room).

Capacity: plan(n) before a prompt sets the rows to allocate (prompt + tokens to generate); the buffer gets max(n,
needed) + MARGIN rows, rounded up to STEP. With no plan, or a plan too small, a full buffer is replaced by one at
least twice as large (one copy, as stock's growth). plan(n, first=f) with f < n allocates only max(f, chunk) +
MARGIN rows on the first chunk and, when that is full, grows once (one copy) straight to the plan. For Qwen4 with
fastq4.qsaidxpf, first=49152 (its MIN_BLOCKS context): below it stock's indexer tail makes a chunk's transient grow
about 18 KB per token of context (1.48 GB at context 47,104; bench/2026-12-08-q4-ctxB smoke, measured), so holding
the whole planned buffer there (4.15 GB for 200k) would make those chunks the prompt's peak. The index keys and their positions stay stock's (about 0.27 KB
per token per layer).

Ordering rule (fastq4/kvplace.py's): MLX does not see the in-place writes (MLX inserts a barrier before a dispatch
only when it reads a buffer an earlier dispatch wrote as an output), so every kernel that reads the buffer must also
take an output of the write or of a later kernel: the attention takes the copied queries, a growth copy takes the
last write's token. Writes of successive chunks are chained through cache.keys (each write takes the previous
depends output). Stock code that gets the cache later goes through kvplace's _detach, which copies the buffer after
a live input.

Covered: Qwen4ExpAttention._prepare_projected_qkv with a QSAKVCache, batch 1, more than one token, an int offset,
matching dtypes. Anything else goes to the function installed before (kvplace for one token, stock otherwise).

check: fastq4/check_kvprealloc.py (bitwise against the engine without this module and against stock).
usage: from fastq4 import kvprealloc; kvprealloc.install()   # after the qsa, qsapf, qsaskip, qsalen, kvplace installs
       kvprealloc.plan(prompt_tokens + max_tokens)           # per prompt; STATS counts chunks, allocations, calls
"""
import mlx.core as mx
from mlx_vlm.models.qwen4_exp import language as LANG
from mlx_vlm.models.qwen4_exp import qsa_kernel as QK

from fastq4 import kvplace, qsa, qsapf

MARGIN = 2048
STEP = 256
PLAN = None
FIRST = None     # rows of the first allocation when smaller than PLAN (plan(n, first)); None: all of PLAN at once
STATS = {"chunks": 0, "alloc": 0, "grow": 0, "stock": 0, "strided_qsa": 0, "strided_qsapf": 0, "other": 0}

_prev = {}
_K = {}
_CUR = [None]    # the cache of the attention call in progress (set by `dispatch`)
_HDR = "#include <metal_simdgroup>\nusing namespace metal;\n"
_NAMES = ["queries", "keys", "values", "block_indices", "query_ends", "scale", "k_size"]

_W_SRC = r"""
    const uint i = thread_position_in_grid.x;
    const int pos = args[0];
    const int n = args[1];
    const uint nkv = (uint)(HK * n * D);
    const size_t cap = kbuf_shape[2];
    if (i == 0) { tok[0] = pos + n; }
    uint j = i;
    if (j < nkv) {
        const uint h = j / (uint)(n * D), r = (j / D) % (uint)n, d = j % D;
        device TK* kb = const_cast<device TK*>(kbuf);
        kb[((size_t)h * cap + (size_t)(pos + r)) * D + d] = knew[j];
    } else if (j < 2 * nkv) {
        j -= nkv;
        const uint h = j / (uint)(n * D), r = (j / D) % (uint)n, d = j % D;
        device TK* vb = const_cast<device TK*>(vbuf);
        vb[((size_t)h * cap + (size_t)(pos + r)) * D + d] = vnew[j];
    }
"""

# the queries, copied by a kernel that takes the write's token (read, so MLX binds it: tok is never negative)
_P_SRC = r"""
    const uint i = thread_position_in_grid.x;
    if (i < N) { q_out[i] = tok[0] < 0 ? q[0] : q[i]; }
"""

_K_OLD = "keys + ((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length) * D_SIZE"
_K_NEW = "keys + ((int64_t)batch_idx * keys_strides[0] + (int64_t)kv_head_idx * keys_strides[1])"
_V_OLD = "values + ((batch_idx * NUM_KV_HEADS + kv_head_idx) * key_length) * D_SIZE"
_V_NEW = "values + ((int64_t)batch_idx * values_strides[0] + (int64_t)kv_head_idx * values_strides[1])"


def strided_source(src):
    """A QSA prefill kernel's source with the K and V base pointers from the inputs' strides."""
    assert src.count(_K_OLD) == 1 and src.count(_V_OLD) == 1, "kernel source changed"
    return src.replace(_K_OLD, _K_NEW).replace(_V_OLD, _V_NEW)


# ---- the chunk write -------------------------------------------------------------------------------------------

def write_chunk(q, knew, vnew, kbuf, vbuf, pos):
    """Write knew / vnew (1, HK, n, D) into rows [pos, pos + n) of kbuf / vbuf (1, HK, cap, D), in place. Returns
    (q_out, tok): tok (int32, 1 element) is the write kernel's output, q_out a copy of q (1, HQ, n, D) by a kernel
    that takes tok, so whatever consumes q_out runs after the write. kbuf and vbuf must be row-contiguous (else MLX
    would hand the kernel a copy). The write does not take q: a cache state that depends on tok (see
    _prepare_projected_qkv) does not make the queries' projection live."""
    if "w" not in _K:
        _K["w"] = mx.fast.metal_kernel(
            name="fastq4_kvprealloc_write", input_names=["knew", "vnew", "kbuf", "vbuf", "args"],
            output_names=["tok"], source=_W_SRC, ensure_row_contiguous=True)
        _K["p"] = mx.fast.metal_kernel(
            name="fastq4_kvprealloc_pass", input_names=["q", "tok"], output_names=["q_out"], source=_P_SRC,
            ensure_row_contiguous=True)
    n, d = knew.shape[2], knew.shape[3]
    hk = knew.shape[1]
    total = 2 * hk * n * d
    tok = _K["w"](
        inputs=[knew, vnew, kbuf, vbuf, mx.array([pos, n], dtype=mx.int32)],
        template=[("TK", kbuf.dtype), ("HK", hk), ("D", d)],
        grid=((total + 255) // 256 * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(1,)], output_dtypes=[mx.int32])[0]
    nq = q.size
    q_out = _K["p"](
        inputs=[q, tok], template=[("N", nq)],
        grid=((nq + 255) // 256 * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[q.shape], output_dtypes=[q.dtype])[0]
    return q_out, tok


# ---- strided attention kernels -----------------------------------------------------------------------------------

def _qsa_kernel(dtype, d_size, selected_length, block_size, topk_blocks, q_heads, kv_heads, hpg, heads_inner, qtg):
    """fastq4/qsa.py's kernel (qsalen's run-time-length dispatch when installed), strided."""
    from fastq4 import qsalen
    rt = qsa._kernel is qsalen._qsa_kernel
    br = qsalen.BRANCH
    key = ("qsa", rt, br, dtype, d_size, selected_length, block_size, topk_blocks, q_heads, kv_heads, hpg,
           heads_inner, qtg)
    if key not in _K:
        name = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unk")
        sfx = (f"{name}_d{d_size}_s{selected_length}_b{block_size}_k{topk_blocks}_qh{q_heads}_kh{kv_heads}_g{hpg}"
               f"_hi{heads_inner}_qt{qtg}")
        src = strided_source(qsa._SOURCE)
        tpl = mx.fast.metal_kernel(name=f"fastq4_kvprealloc_qsa_{sfx}", input_names=_NAMES, output_names=["out"],
                                   header=_HDR, source=src, ensure_row_contiguous=False)
        if rt:
            raw = mx.fast.metal_kernel(name=f"fastq4_kvprealloc_qsa_rq{'b' if br else ''}_{sfx}",
                                       input_names=_NAMES, output_names=["out"], header=_HDR,
                                       source=qsalen._source(src, br), ensure_row_contiguous=False)
            _K[key] = qsalen._Runtime(raw, tpl)
        else:
            _K[key] = tpl
    return _K[key]


def _qsapf_kernel():
    """fastq4/qsapf.py's kernel (qsalen's run-time-length dispatch when installed), strided."""
    from fastq4 import qsalen
    rt = isinstance(qsapf._KERNEL, qsalen._Runtime)
    br = qsalen.BRANCH
    key = ("qsapf", rt, br)
    if key not in _K:
        src = strided_source(qsapf._SOURCE)
        tpl = mx.fast.metal_kernel(name="fastq4_kvprealloc_qsapf", input_names=_NAMES, output_names=["out"],
                                   header=_HDR, source=src, ensure_row_contiguous=False)
        if rt:
            raw = mx.fast.metal_kernel(name=f"fastq4_kvprealloc_qsapf_rq{'b' if br else ''}", input_names=_NAMES,
                                       output_names=["out"], header=_HDR, source=qsalen._source(src, br),
                                       ensure_row_contiguous=False)
            _K[key] = qsalen._Runtime(raw, tpl)
        else:
            _K[key] = tpl
    return _K[key]


def _is_view(keys, values):
    c = _CUR[0]
    kv = c.__dict__.get("_fq_views") if c is not None else None
    return kv is not None and keys is kv[0] and values is kv[1]


def _prepare(queries, keys, values, block_indices, query_ends, scale, block_size, allow_sparse_decode, _plan):
    """The two wrappers' common checks and input preparation, as in qsa.py / qsapf.py, minus the K/V copies."""
    plan = _plan or QK.select_qsa_execution_plan(
        queries, keys, values, block_indices, query_ends, block_size=block_size, causal=True,
        allow_sparse_decode=allow_sparse_decode)
    if plan is not QK.QSAExecutionPlan.INDEXED_SPARSE_PREFILL:
        raise ValueError(f"The indexed QSA kernel was called for an incompatible execution plan: {plan.value}.")
    queries = mx.contiguous(queries)
    block_indices = mx.contiguous(mx.sort(block_indices.astype(mx.int32), axis=-1))
    query_ends = mx.contiguous(query_ends.astype(mx.int32))
    scale_array, key_length_array = QK._qsa_sparse_attention_scalars(float(scale), int(keys.shape[2]))
    return [queries, keys, values, block_indices, query_ends, scale_array, key_length_array]


def qsa_attention(queries, keys, values, block_indices, query_ends, *, scale, block_size, allow_sparse_decode=False,
                  _plan=None, hpg=None, heads_inner=None, qtg=None):
    """fastq4/qsa.py's sparse_attention, reading K and V views of this module's buffers in place."""
    if not _is_view(keys, values):
        STATS["other"] += 1
        return _prev["qsa"](queries, keys, values, block_indices, query_ends, scale=scale, block_size=block_size,
                            allow_sparse_decode=allow_sparse_decode, _plan=_plan, hpg=hpg, heads_inner=heads_inner,
                            qtg=qtg)
    hpg = hpg or qsa.HPG
    heads_inner = qsa.HEADS_INNER if heads_inner is None else int(heads_inner)
    qtg = qsa.QTG if qtg is None else int(qtg)
    batch, q_heads, query_length, d_size = queries.shape
    kv_heads = keys.shape[1]
    topk_blocks = block_indices.shape[-1]
    selected_length = topk_blocks * block_size
    gqa = q_heads // kv_heads
    if gqa % hpg:
        raise ValueError(f"heads per group {hpg} must divide the GQA factor {gqa}")
    inputs = _prepare(queries, keys, values, block_indices, query_ends, scale, block_size, allow_sparse_decode, _plan)
    kernel = _qsa_kernel(queries.dtype, int(d_size), int(selected_length), int(block_size), int(topk_blocks),
                         int(q_heads), int(kv_heads), int(hpg), heads_inner, qtg)
    qsa.STATS["calls"] += 1
    STATS["strided_qsa"] += 1
    return kernel(
        inputs=inputs,
        template=[
            ("T", queries.dtype),
            ("D_SIZE", int(d_size)),
            ("Q_LEN", int(query_length)),
            ("NUM_Q_HEADS", int(q_heads)),
            ("NUM_KV_HEADS", int(kv_heads)),
            ("GQA_FACTOR", int(gqa)),
            ("BLOCK_SIZE", int(block_size)),
            ("TOPK_BLOCKS", int(topk_blocks)),
            ("SELECTED_LENGTH", int(selected_length)),
            ("HPG", int(hpg)),
            ("HEADS_INNER", heads_inner),
            ("QTG", qtg),
        ],
        grid=(1024, batch * (q_heads // hpg) * query_length, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )[0]


def qsapf_attention(queries, keys, values, block_indices, query_ends, *, scale, block_size,
                    allow_sparse_decode=False, _plan=None, pf=None, skip=None, heads_inner=None):
    """fastq4/qsapf.py's sparse_attention, reading K and V views of this module's buffers in place."""
    if not _is_view(keys, values):
        STATS["other"] += 1
        return _prev["qsapf"](queries, keys, values, block_indices, query_ends, scale=scale, block_size=block_size,
                              allow_sparse_decode=allow_sparse_decode, _plan=_plan, pf=pf, skip=skip,
                              heads_inner=heads_inner)
    pf = qsapf.PF if pf is None else int(pf)
    skip = qsapf.SKIP if skip is None else int(skip)
    heads_inner = qsapf.HEADS_INNER if heads_inner is None else int(heads_inner)
    batch, q_heads, query_length, d_size = queries.shape
    kv_heads = keys.shape[1]
    topk_blocks = block_indices.shape[-1]
    selected_length = topk_blocks * block_size
    inputs = _prepare(queries, keys, values, block_indices, query_ends, scale, block_size, allow_sparse_decode, _plan)
    qsapf.STATS["calls"] += 1
    STATS["strided_qsapf"] += 1
    return _qsapf_kernel()(
        inputs=inputs,
        template=[
            ("T", queries.dtype),
            ("D_SIZE", int(d_size)),
            ("Q_LEN", int(query_length)),
            ("NUM_Q_HEADS", int(q_heads)),
            ("NUM_KV_HEADS", int(kv_heads)),
            ("GQA_FACTOR", int(q_heads // kv_heads)),
            ("BLOCK_SIZE", int(block_size)),
            ("TOPK_BLOCKS", int(topk_blocks)),
            ("SELECTED_LENGTH", int(selected_length)),
            ("HEADS_INNER", heads_inner),
            ("PF", pf),
            ("SKIP", skip),
        ],
        grid=(1024, batch * q_heads * query_length, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )[0]


def dispatch(*args, cache, **kw):
    """LANG.dispatch_qsa_attention as installed before, with the layer's cache visible to the attention wrappers;
    the views the chunk's update_and_fetch left on the cache are dropped afterwards."""
    _CUR[0] = cache
    try:
        return _prev["dispatch"](*args, cache=cache, **kw)
    finally:
        _CUR[0] = None
        if cache is not None:
            cache.__dict__.pop("_fq_views", None)


# ---- the cache ---------------------------------------------------------------------------------------------------

def plan(n, first=None):
    """Rows to allocate for the next prompt's caches (prompt + tokens to generate); None for growth by doubling.
    first: rows of the first allocation if fewer than n; the buffer then grows once, to n, when full."""
    global PLAN, FIRST
    PLAN = None if n is None else int(n)
    FIRST = None if first is None else int(first)


def _cap(need, first=False):
    c = PLAN or 0
    if first and FIRST is not None and PLAN is not None and FIRST < PLAN:
        c = FIRST
    c = max(need, c) + MARGIN
    return (c + STEP - 1) // STEP * STEP


def _eligible(cache, keys, values):
    k, v = cache.keys, cache.values
    return (isinstance(cache.offset, int) and keys.ndim == 4 and keys.shape[0] == 1 and keys.shape[2] > 1
            and values.ndim == 4 and values.shape[:3] == keys.shape[:3] and keys.dtype == values.dtype
            and ((k is None and v is None and cache.offset == 0)
                 or (k is not None and v is not None and k.ndim == 4 and k.shape[0] == 1
                     and k.shape[1] == keys.shape[1] and k.shape[3] == keys.shape[3]
                     and v.shape[:3] == k.shape[:3] and v.shape[3] == values.shape[3]
                     and k.dtype == keys.dtype and v.dtype == values.dtype and cache.offset <= k.shape[2])))


def _update_and_fetch(self, keys, values):
    if not self.__dict__.get("_fq_pdefer", False):
        return _prev["uaf"](self, keys, values)
    self._fq_pdefer = False
    if not _eligible(self, keys, values):
        STATS["stock"] += 1
        kvplace._detach(self, keys)     # stock code must not get a buffer written in place (kvplace's would too)
        return _prev["uaf"](self, keys, values)
    prev, n = self.offset, keys.shape[2]
    own = self.__dict__.get("_fq_own")
    owned = own is not None and own[0] is self.keys and own[1] is self.values and own[2] == prev
    if not (owned and prev + n <= self.keys.shape[2]):
        if self.keys is None or prev == 0:
            cap = _cap(n, first=True)
            self.keys = kvplace.copy_rows(keys, 0, cap, keys)
            self.values = kvplace.copy_rows(values, 0, cap, values)
            STATS["alloc"] += 1
        else:
            need = prev + n
            if PLAN is None or PLAN < need:
                need = max(need, 2 * prev)
            cap = _cap(need)
            # ordered after the last chunk write into this buffer (its token covers the earlier ones, chained through
            # cache.keys) while no decode step has written since (kvplace replaces _fq_own at every step); else
            # after this chunk's keys, a live input, as kvplace's copies are
            t = self.__dict__.get("_fq_tok")
            mine = own is not None and own[0] is self.keys and own[1] is self.values
            dep = t[0] if mine and t is not None and t[1] is own else keys
            self.keys = kvplace.copy_rows(self.keys, prev, cap, dep)
            self.values = kvplace.copy_rows(self.values, prev, cap, dep)
            STATS["grow"] += 1
    self.offset = prev + n
    self._fq_own = (self.keys, self.values, prev + n)
    self._fq_ppending = (keys, values, prev)
    STATS["chunks"] += 1
    kv = (self.keys[..., : self.offset, :], self.values[..., : self.offset, :])
    self._fq_views = kv
    return kv


def _prepare_projected_qkv(self, q_proj_output, keys, values, cache, position_ids, position_embeddings, mask):
    if type(cache) is LANG.QSAKVCache:
        cache.__dict__.pop("_fq_views", None)
    if (type(cache) is not LANG.QSAKVCache or q_proj_output.ndim != 3 or q_proj_output.shape[0] != 1
            or q_proj_output.shape[1] <= 1):
        return _prev["prep"](self, q_proj_output, keys, values, cache, position_ids, position_embeddings, mask)
    cache._fq_pdefer = True
    cache._fq_ppending = None
    try:
        out = _prev["prep"](self, q_proj_output, keys, values, cache, position_ids, position_embeddings, mask)
    finally:
        cache._fq_pdefer = False
    pend = cache._fq_ppending
    cache._fq_ppending = None
    if pend is None:
        return out
    queries, k, v, gate, mask = out
    kn, vn, pos = pend
    q_out, tok = write_chunk(queries, kn, vn, cache.keys, cache.values, pos)
    # mlx-vlm's prefill loop drops the chunk's output and evaluates only the caches' state, and in Qwen4 the last
    # layer is a QSA layer: its write is reached only through the cache. mx.depends gives arrays that share the
    # buffers (no copy) and depend on the write, so evaluating the state runs it, and the next chunk's write and any
    # growth copy (both take these arrays) come after it in the graph.
    cache.keys, cache.values = mx.depends([cache.keys, cache.values], [tok])
    own = (cache.keys, cache.values, cache.offset)
    cache._fq_own = own
    cache._fq_tok = (tok, own)
    return q_out, k, v, gate, mask


# ---- install -----------------------------------------------------------------------------------------------------

def _repoint(old, new):
    from fastq4 import qsaskip
    if QK.qsa_sparse_attention is old:
        QK.qsa_sparse_attention = new
    if qsaskip._prev is old:
        qsaskip._prev = new


def install():
    """After the qsa, qsapf, qsaskip, qsalen and kvplace installs (wraps what they installed)."""
    if _prev:
        return
    _prev.update(prep=LANG.Qwen4ExpAttention._prepare_projected_qkv, uaf=LANG.QSAKVCache.update_and_fetch,
                 dispatch=LANG.dispatch_qsa_attention, qsa=qsa.sparse_attention, qsapf=qsapf.sparse_attention)
    LANG.Qwen4ExpAttention._prepare_projected_qkv = _prepare_projected_qkv
    LANG.QSAKVCache.update_and_fetch = _update_and_fetch
    LANG.dispatch_qsa_attention = dispatch
    qsa.sparse_attention = qsa_attention          # callers that look it up by module attribute
    qsapf.sparse_attention = qsapf_attention      # (qsaskip calls qsapf.sparse_attention so)
    _repoint(_prev["qsa"], qsa_attention)
    _repoint(_prev["qsapf"], qsapf_attention)


def uninstall():
    if not _prev:
        return
    LANG.Qwen4ExpAttention._prepare_projected_qkv = _prev["prep"]
    LANG.QSAKVCache.update_and_fetch = _prev["uaf"]
    LANG.dispatch_qsa_attention = _prev["dispatch"]
    qsa.sparse_attention = _prev["qsa"]
    qsapf.sparse_attention = _prev["qsapf"]
    _repoint(qsa_attention, _prev["qsa"])
    _repoint(qsapf_attention, _prev["qsapf"])
    _prev.clear()


def stats():
    return dict(STATS, installed=bool(_prev), plan=PLAN, first=FIRST)
