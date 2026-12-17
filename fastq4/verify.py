"""Exact T-row verify forwards for Qwen4 MTP rounds, and a snapshot rollback.

A verify forward feeds T = 2..4 tokens [t, d1, ...] in one call. With the engine's T-row kernels it is not
row-exact (bench/2026-12-09-q4-exactverify): attention at T = 1 in the dense range runs stock's SDPA path while
T > 1 runs the QSA dispatch; mx.quantized_matmul with 3-4 rows takes another kernel than 1-2 rows; the bf16 MoE
router (nn.Linear) rounds differently as a gemm. Inside `rows(T)` three patches make every row give the one-token
step's bits (measured at 1k / 8k / 32k, T = 2..4, one prompt per depth):

- att: Qwen4ExpAttention is called once per row (x[:, i:i+1], mask None, position_ids[..., i:i+1]): each call is a
  one-token decode call (indexer select, KV and indexer cache updates, qsadec);
- qmm: mx.quantized_matmul with 3 or 4 rows is split into calls of at most 2 rows (2 rows match 1 row);
- lin: bf16 nn.Linear calls with 2-4 rows run one row at a time.

The GDN and MoE kernels are row-exact for T <= their max_t; `rows(T)` raises both to T and puts them back to 1.

Ordering: the engine writes KV (kvplace) and indexer buffers (qsaidx) in place, outside MLX's graph, and the
one-token step relies on the next step reading them only after the whole step ran. Within one T-row forward that
does not hold: row 1's `_w1b` reads row 0's raw indexer key and row 1's scores read the f32 mirror row 0's `_w2`
writes, with no graph edge between them (bench/2026-12-09-q4-mtpr1, bis1 pass c: wrong block keys in every round
whose row 1 completes a block of 4, at 2040 and 8194; R1 then diverged once the indexer read them). So row i's
input is tied to row i-1's attention output (mx.depends), which depends on all of row i-1's indexer kernels
(selection reads their q32) and KV writes (kvplace's own depends chain).

Rollback (first version): `snapshot(cache)` keeps every cache leaf's __dict__ (array references, copied lists and
dicts), `restore(snap)` puts it back. The engine's KV and indexer buffers are written in place, but only at rows
>= the restored offset, which later writes overwrite before anything reads them (tbis: continuation steps after a
restore were exact). A rejected row is then rolled back by restoring the pre-round snapshot and running the
accepted rows again as one-token steps. Faster rollbacks (GDN state after row 0, offset decrement) come later.

usage:
    from fastq4 import verify
    verify.install()                            # after the engine's own installs
    snap = verify.snapshot(cache)
    with verify.rows(2):
        out = lm(mx.array([[t, d1]]), cache=cache, logits_to_keep=2)
    ...
    verify.restore(snap)                        # on reject
"""
import contextlib

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen4_exp import language as LANG

from . import enginex, gdn, moe

ON = {"att": False, "qmm": False, "lin": False}
STATS = {"att_split": 0, "qmm_split": 0, "lin_split": 0, "forwards": 0}
AFTER_ROW = {"fn": None}   # fn(cache, i) after row i < T-1 of a split attention call (mid-row snapshots)
_ORIG = {}


def _qmm(x, w, *a, **k):
    if ON["qmm"] and x.ndim >= 2 and 3 <= x.shape[-2] <= 4 and w.ndim == 2:
        STATS["qmm_split"] += 1
        T = x.shape[-2]
        f = _ORIG["qmm"]
        return mx.concatenate([f(x[..., s:min(s + 2, T), :], w, *a, **k) for s in range(0, T, 2)], axis=-2)
    return _ORIG["qmm"](x, w, *a, **k)


def _att(self, x, mask=None, cache=None, position_ids=None, position_embeddings=None):
    T = x.shape[1]
    f = _ORIG["att"]
    if ON["att"] and x.shape[0] == 1 and 2 <= T <= 4:
        STATS["att_split"] += 1
        outs = []
        for i in range(T):
            xi = x[:, i:i + 1]
            if outs:        # row i after row i-1: its KV / indexer writes are in place, outside the graph (ordering)
                xi = mx.depends([xi], [outs[-1]])[0]
            p = None if position_ids is None else position_ids[..., i:i + 1]
            outs.append(f(self, xi, mask=None, cache=cache, position_ids=p,
                          position_embeddings=position_embeddings))
            if i < T - 1 and AFTER_ROW["fn"] is not None:   # fastq4/mtp.py: the cache as one-token steps leave it
                AFTER_ROW["fn"](cache, i)
        return mx.concatenate(outs, axis=1)
    return f(self, x, mask=mask, cache=cache, position_ids=position_ids, position_embeddings=position_embeddings)


def _lin(self, x):
    f = _ORIG["lin"]
    if ON["lin"] and x.ndim == 3 and x.shape[0] == 1 and 2 <= x.shape[1] <= 4:
        STATS["lin_split"] += 1
        return mx.concatenate([f(self, x[:, i:i + 1]) for i in range(x.shape[1])], axis=1)
    return f(self, x)


def install():
    """Patch attention, quantized_matmul and nn.Linear (idempotent). Off until `rows(T)`."""
    if _ORIG:
        return
    _ORIG["qmm"] = mx.quantized_matmul
    _ORIG["att"] = LANG.Qwen4ExpAttention.__call__
    _ORIG["lin"] = nn.Linear.__call__
    mx.quantized_matmul = _qmm
    LANG.Qwen4ExpAttention.__call__ = _att
    nn.Linear.__call__ = _lin


def uninstall():
    if not _ORIG:
        return
    mx.quantized_matmul = _ORIG.pop("qmm")
    LANG.Qwen4ExpAttention.__call__ = _ORIG.pop("att")
    nn.Linear.__call__ = _ORIG.pop("lin")


def _moe_kw():
    c = enginex.MOE_CFG
    return dict(rps_gu=c[0], rps_dn=c[1], nsh_gu=c[2], nsh_dn=c[3], froute=int(c[4]))


def set_max_t(t):
    gdn.install(max_t=t)
    moe.install(max_t=t, **_moe_kw())


@contextlib.contextmanager
def rows(T):
    """Build a T-row forward whose rows are the one-token steps' bits (graph construction only: the patches act
    while the graph is built, so evaluate inside or after, either is fine)."""
    if not _ORIG:
        raise RuntimeError("fastq4.verify.install() first")
    if T > 1:
        ON.update(att=True, qmm=T >= 3, lin=True)
        set_max_t(T)
    STATS["forwards"] += 1
    try:
        yield
    finally:
        if T > 1:
            ON.update(att=False, qmm=False, lin=False)
            set_max_t(1)


# ---- snapshot rollback -----------------------------------------------------------------------------------------------
def _cp(x):
    if isinstance(x, dict):
        return {k: _cp(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_cp(v) for v in x]
    if isinstance(x, tuple):
        return tuple(_cp(v) for v in x)
    return x


def leaves(cache):
    r = []
    for c in cache:
        sub = getattr(c, "caches", None)
        if isinstance(sub, (list, tuple)):
            r += leaves(sub)
        elif hasattr(c, "__dict__"):
            r.append(c)
    return r


def snapshot(cache):
    return [(c, _cp(c.__dict__)) for c in leaves(cache)]


def restore(snap):
    for c, d in snap:
        c.__dict__.clear()
        c.__dict__.update(_cp(d))


def offset_of(cache):
    for c in leaves(cache):
        o = getattr(c, "offset", None)
        if isinstance(o, int):
            return o
    return None
