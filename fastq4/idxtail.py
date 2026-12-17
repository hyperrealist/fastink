"""QSA indexer key tail: only the raw indexer keys (and their positions) that later selection calls read stay in
MLX memory; the rows of complete blocks move to host memory (numpy), with the same values. Exact by construction:
the selection reads the same rows, now at an offset.

Stock (mlx-vlm 0.8.3 QSAKVCache.update_indexer + Qwen4ExpQSAIndexer.select_from_projected, zero padding, block keys
reused): every call concatenates its raw indexer keys (1, T, 128) and positions onto all earlier ones, then pools
only the rows of newly completed 4-token blocks, [first_new_block * 4, complete_key_len). Rows before
first_new_block * 4 are never read again by prefill (fastq4/qsaidxpf.py's copy of stock) or decode (fastq4/qsaidx.py,
which reads the 3 rows before the new key when a block completes). They are kept for trim (which clears the block
keys, so the next call pools every block again) and for state (prompt cache save, extract, filter, to_batch). They
cost 256 B per token per QSA layer, 2.56 KB per token over the 10 layers: 0.51 GB at 200k, in MLX's count, which is
what runs out (bench/2026-12-08-q4-mem). Every prompt chunk also copies all of them (the concatenate), and qsaidx's
first decode step copies them into its own buffer with 2,048 spare rows.

Here, per cache (record cache._fq_tail):
- base: the number of leading rows not in MLX memory; cache.index_keys and cache.index_position_ids hold rows
  base.. only, and selection uses key_len = base + rows (= cache.offset, as stock);
- after a prefill call has pooled its complete blocks (qsaidxpf, zero padding, block keys stored), `spill` moves rows
  [base, complete_key_len) out once complete_key_len reaches MIN_ROWS (shorter caches stay as stock: nothing worth
  saving, and decode below 2,052 keys takes stock's indexer, which would put the rows back): the remaining (< 4) rows
  are copied with mx.take (a gather: the same bits) so the chunk's array can be freed, and the spilled rows wait as
  views (bf16 viewed as uint16) in `pending`. The next spill schedules the previous call's views with mx.async_eval
  (their inputs are evaluated by then, so this queues a small copy and waits for nothing), and the one after converts
  them to numpy. So the conversion never makes the GPU queue drain in the middle of a chunk's graph;
- `materialize` puts everything back the stock way (host rows + tail concatenated, base 0): trim, extract, filter,
  to_batch and to_quantized call it first, so they run stock's code on stock's arrays;
- state: inside a generate_step (the prefill loop and the decode loop evaluate [c.state for c in cache], and
  fastq4/pfsched.py evaluates each layer's state) the getter returns the tail as it is: those callers only evaluate.
  Outside one it returns the full arrays (a temporary concatenation; the cache stays in tail form), so a saved prompt
  cache is stock's.
Callers that need block keys pooled from rows before base (stock with no reusable block keys, left padding, a batch)
get a materialized cache: qsaidxpf checks `need_all` first.

Limits: one process, batch 1, no left padding. A prompt cache saved from inside a generate_step (mlx-vlm's APC
checkpoints) would get the tail only: install refuses to run alongside APC (not used by fastq4). Host rows count in
the process's ordinary memory (pageable, compressible), not in MLX's.

Trim materializes (stock clears the block keys and pools every block again from all rows), so a speculative
decoder that trims every round needs its own path first (step 4).

HOST = False (the release engine, rel-idxdrop 2026-12-16): spilled rows are dropped instead of kept on the host. Nothing
on the engine's paths reads them (prefill selection reads rows from first_new_block * 4 >= base, decode reads the tail,
checkpoints store base and the tail), and they cost 2.6 KB per token of ordinary memory (1.4 GB at 512k,
bench/2026-12-16-rel-p2mem). Every path that would read them (materialize: trim, extract, filter, to_batch,
to_quantized, stock's selection, a pool from rows before base; the full state outside a generate_step) raises instead.

usage: from fastq4 import idxtail; idxtail.install()   # after qsaidx/qsaidxpf; STATS counts spills and restores
"""
import os

import mlx.core as mx
import numpy as np
from mlx_vlm.generate import dispatch
from mlx_vlm.models.qwen4_exp import language as LANG

from . import generate as fg

LAG = 2                 # pending spills kept as views (the newest LAG; all but the newest scheduled), the rest to numpy
MIN_ROWS = 16384        # spill only once a prompt call has pooled this many rows (check_idxtail.py sets 0)
HOST = os.environ.get("Q4_IDXDROP", "0") != "1"   # keep spilled rows on the host (False: drop them; docstring end)
STATS = {"spills": 0, "rows": 0, "host_bytes": 0, "restores": 0, "state_full": 0, "dropped_rows": 0}
_S = {"on": False, "gen": 0}
_ORIG = {}


def base(cache):
    r = cache.__dict__.get("_fq_tail") if cache is not None else None
    return 0 if r is None else r["base"]


def _host(x):
    """An evaluated mx array as numpy with the same bits (2-byte dtypes as uint16)."""
    if x.dtype.size == 2 and x.dtype not in (mx.int16, mx.uint16):
        return np.array(x.view(mx.uint16))
    return np.array(x)


def _flush(r, keep):
    pend = r["pending"]
    while len(pend) > keep:
        k, p, _ = pend.pop(0)
        hk, hp = _host(k), _host(p)
        r["host_k"].append(hk)
        r["host_p"].append(hp)
        STATS["host_bytes"] += hk.nbytes + hp.nbytes
    for e in pend[:-1]:             # every view but the newest (whose inputs this call is still building)
        if not e[2]:
            mx.async_eval(e[0], e[1])
            e[2] = True


def spill(cache, upto):
    """Move indexer rows [base, upto) out of MLX memory. upto: complete_key_len of the call that just pooled them."""
    if not _S["on"] or type(cache) is not LANG.QSAKVCache or upto < MIN_ROWS:
        return
    r = cache.__dict__.get("_fq_tail")
    if r is None:
        r = cache._fq_tail = {"base": 0, "host_k": [], "host_p": [], "pending": [], "dtype": cache.index_keys.dtype,
                              "dropped": False}
    b = r["base"]
    n = upto - b
    if n <= 0:
        return
    ik, ip = cache.index_keys, cache.index_position_ids
    rows = ik.shape[1]
    if ip.shape[-1] != rows or n > rows:
        return
    cr = cache.index_block_ratio
    if n == rows:                   # keep one block (cr rows) rather than empty arrays (zero-size kernel inputs)
        upto, n = upto - cr, n - cr
        if n <= 0:
            return
    rest = mx.arange(n, rows, dtype=mx.int32)
    if HOST and not r.get("dropped"):
        k = ik[:, :n]
        if k.dtype.size == 2 and k.dtype not in (mx.int16, mx.uint16):
            k = k.view(mx.uint16)
        r["pending"].append([k, ip[..., :n], False])
    else:
        drop(r)
        STATS["dropped_rows"] += n
    cache.index_keys = mx.take(ik, rest, axis=1)
    cache.index_position_ids = mx.take(ip, rest, axis=ip.ndim - 1)
    r["base"] = upto
    STATS["spills"] += 1
    STATS["rows"] += n
    _flush(r, LAG)


def drop(r):
    """Forget the rows before base (host and pending): from here on, only the engine's own paths can use the cache."""
    r["dropped"] = True
    r["host_k"], r["host_p"], r["pending"] = [], [], []


def _full(cache):
    """Stock's arrays (host rows + tail), without changing the cache."""
    r = cache.__dict__.get("_fq_tail")
    if r.get("dropped") and r["base"] > 0:
        raise RuntimeError(f"fastq4.idxtail: the indexer rows before {r['base']} were dropped (HOST = False); "
                           "this path needs stock's full arrays")
    _flush(r, 0)
    dt = r["dtype"]
    ks = [mx.array(h).view(dt) if h.dtype == np.uint16 and dt != mx.uint16 else mx.array(h) for h in r["host_k"]]
    ps = [mx.array(h) for h in r["host_p"]]
    ik, ip = cache.index_keys, cache.index_position_ids
    return (mx.concatenate(ks + [ik], axis=1) if ks else ik,
            mx.concatenate(ps + [ip], axis=-1) if ps else ip)


def materialize(cache):
    r = cache.__dict__.get("_fq_tail") if cache is not None else None
    if r is None:
        return
    if r["base"] > 0:
        from fastq4 import qsaidx
        qsaidx._detach(cache, cache.index_keys)     # no owned decode buffers under the copy
        cache.index_keys, cache.index_position_ids = _full(cache)
        STATS["restores"] += 1
    cache._fq_tail = None


def need_all(cache):
    """True when the next selection call may pool blocks from rows before base (no reusable block keys)."""
    b = base(cache)
    if b == 0:
        return False
    bk = getattr(cache, "index_block_keys", None)
    cr = getattr(cache, "index_block_ratio", None)
    return not (isinstance(bk, mx.array) and bk.ndim == 4 and bk.shape[:2] == (1, 1) and isinstance(cr, int)
                and cr > 0 and bk.shape[2] * cr >= b)


def _state_get(self):
    if self.__dict__.get("_fq_tail") is not None and self._fq_tail["base"] > 0 and _S["gen"] == 0:
        STATS["state_full"] += 1
        ik, ip = _full(self)
        st = _ORIG["state"].fget(self)
        return (st[0], st[1], ik, ip, st[4], st[5])
    return _ORIG["state"].fget(self)


def _state_set(self, value):
    self._fq_tail = None
    _ORIG["state"].fset(self, value)


def _materializing(name):
    orig = getattr(LANG.QSAKVCache, name)

    def f(self, *a, **k):
        materialize(self)
        return orig(self, *a, **k)
    f.__name__ = name
    _ORIG[name] = orig
    return f


def _wrap_generate_step(orig):
    def generate_step(*args, **kwargs):
        _S["gen"] += 1
        try:
            yield from orig(*args, **kwargs)
        finally:
            _S["gen"] -= 1
    generate_step._fastq4_idxtail = True
    return generate_step


_METHODS = ("trim", "extract", "filter", "to_batch", "to_quantized")


def install_cache_side():
    """Spill after pooling, the state property and the materializing methods (no generate_step wrapper: the state
    getter then always returns the full form; check_idxtail.py)."""
    if _S["on"]:
        return
    from fastq4 import qsaidxpf
    _S["on"] = True
    qsaidxpf.SPILL = spill
    _ORIG["state"] = LANG.QSAKVCache.state
    LANG.QSAKVCache.state = property(_state_get, _state_set)
    for name in _METHODS:
        setattr(LANG.QSAKVCache, name, _materializing(name))


def install():
    if _S["on"]:
        return
    install_cache_side()
    old = fg._orig_generate_step
    _ORIG["gs"] = old
    fg._orig_generate_step = _wrap_generate_step(old)
    if dispatch.generate_step is old:
        dispatch.generate_step = fg._orig_generate_step


def uninstall():
    """Undo install (caches already in tail form keep it: materialize them first)."""
    if not _S["on"]:
        return
    from fastq4 import qsaidxpf
    qsaidxpf.SPILL = None
    LANG.QSAKVCache.state = _ORIG.pop("state")
    for name in _METHODS:
        setattr(LANG.QSAKVCache, name, _ORIG.pop(name))
    gs = _ORIG.pop("gs", None)
    if gs is not None:
        if dispatch.generate_step is fg._orig_generate_step:
            dispatch.generate_step = gs
        fg._orig_generate_step = gs
    _S["on"] = False
