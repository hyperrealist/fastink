"""Gated inputs for pipelined exact MTP rounds (R2b, bench/2026-12-09-q4-mtpr2).

A k = 1 round's verify [u, v] and head step are built (and partly committed) before u, v and the head's draft are
known. Everything in their graphs that depends on token values comes through a gate that the host fills later:

- the target's token embedding rows: an EmbedRowsGate (embedhost.EmbedGate for R rows) in place of the host lookup;
- the PLE layer's n-gram rows (16 per token): a RowsGate (gate.Gate for R rows) in place of the stock lookup;
- the head's two embedding rows: a second EmbedRowsGate (the caller dequantizes them itself).
Position ids, masks and cache writes depend only on the cache offset, so the forward is built with dummy ids.

While a gated forward is built (inside `gated(...)`) the patched HostEmbedding / Qwen4ExpNGramEmbedding calls return
the gate's rows and leave the token history (PLE cache slot 3) alone, as fastq4/generate.py does in gated decode;
the caller keeps the two-token history on the host and writes it back at the end. The rows are the stock rows,
dequantized the same way (fastq4/gate.py, embedhost.py), so the outputs must be the ungated bits.

`record(rec)` appends each decoder layer's arrays (fastq4/pfsched.py's choice: the output, or fused's pending parts,
and the layer's cache state) while a forward is built, so the caller can commit the forward in layer chunks.

Protocol (fastq4/gate.py): seqs come from gate.Gate.claim() (process-wide, only growing); each gate has its own flag
and two slots (seq % 2). A committed gated kernel spins until its seq is published; the host must publish (or
release) every committed seq and must not wait on anything downstream of an unpublished gate.

usage:
    mtploop.install()                    # after embedhost / generate (enginex) / pfsched installs
    eg, ng = mtploop.EmbedRowsGate(emb._fq_table, 2), mtploop.RowsGate(32)
    es, gs = gate.Gate.claim(), gate.Gate.claim()
    with mtploop.gated(eg, es, ng, gs, 2) as st, mtploop.record(rec):
        out = lm(mx.array([[0, 0]]), cache=cache, logits_to_keep=2)
    ...  mx.async_eval(...)
    eg.fill(es, [u, v]); eg.publish(es); ctl.reader.read(ids, ng.slot(gs)); ng.publish(gs)
"""
import contextlib

import mlx.core as mx
import numpy as np
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpDecoderLayer, Qwen4ExpNGramEmbedding

from . import embedhost, pfsched
from . import gate as _gate
from .ngram import ROW_WORDS

_ORIG = {}
_B = {"emb": None, "ng": None, "emb_status": None, "ng_status": None, "rec": None, "after": None}
STATS = {"emb_gated": 0, "ng_gated": 0, "layers_recorded": 0, "emb_after": 0}


class RowsGate:
    """fastq4/gate.py's n-gram gate for R rows (16 per token, token-major as the stock lookup returns them)."""

    def __init__(self, rows, maxit=_gate.MAXIT):
        self.R = int(rows)
        self.maxit = maxit
        self.slot_words = self.R * ROW_WORDS
        self.kernel = mx.fast.metal_kernel(
            name=f"fastq4_ngram_gate_r{self.R}", input_names=["flag", "want", "rows"],
            output_names=["packed", "scales", "biases", "status"], source=_gate.SOURCE, header=_gate.HEADER,
            atomic_outputs=False)
        self.flag = mx.zeros((_gate.FLAG_WORDS,), dtype=mx.uint32)
        self.rows = mx.zeros((max(_gate.ROW_BUF_WORDS, 2 * self.slot_words),), dtype=mx.uint32)
        mx.eval(self.flag, self.rows)
        self.flag_view = np.array(self.flag, copy=False)
        self.rows_view = np.array(self.rows, copy=False)
        self.rows_view[0] = 0xABCD
        if not (self.flag_view.flags.writeable and int(self.rows[0].item()) == 0xABCD):
            raise RuntimeError("the NumPy view does not share the MLX buffer")
        self.rows_view[0] = 0

    def lookup(self, seq):
        """(R, 128) bf16 rows for `seq`, and the kernel's status output."""
        outs = self.kernel(
            inputs=[self.flag, mx.array([seq], dtype=mx.uint32), self.rows],
            template=[("MAXIT", self.maxit), ("SLOT", self.slot_words), ("W", ROW_WORDS)],
            grid=(64, 1, 1), threadgroup=(64, 1, 1),
            output_shapes=[(self.R, 16), (self.R, 2), (self.R, 2), (1,)], output_dtypes=[mx.uint32] * 4)
        packed, scales, biases, status = outs
        values = mx.dequantize(packed, mx.view(scales, mx.bfloat16), mx.view(biases, mx.bfloat16),
                               group_size=32, bits=4)
        return values, status

    def slot(self, seq):
        base = (seq % 2) * self.slot_words
        return self.rows_view[base:base + self.slot_words].reshape(self.R, ROW_WORDS)

    def publish(self, seq):
        _gate._barrier()
        self.flag_view[0] = seq

    def release(self, seq):
        self.slot(seq)[:] = 0
        self.publish(seq)


class EmbedRowsGate:
    """embedhost.EmbedGate for R rows: one slot holds the R rows' packed words, then their scales, then their biases,
    so the kernel's flat copy fills (1, R, pw), (1, R, sw), (1, R, bw) as stock's gathers for x of shape (1, R)."""

    def __init__(self, table, rows, maxit=_gate.MAXIT):
        self.table = table
        self.R = int(rows)
        self.maxit = maxit
        self.pw, self.sw, self.bw = table.words, table.sw, table.bw
        if self.sw != self.bw:
            raise RuntimeError("scales and biases of different widths")
        self.slot_words = self.R * (self.pw + self.sw + self.bw)
        self.kernel = mx.fast.metal_kernel(
            name=f"fastq4_embed_gate_r{self.R}", input_names=["flag", "want", "rows"],
            output_names=["packed", "scales", "biases", "status"], source=embedhost.EMBED_SOURCE,
            header=_gate.HEADER, atomic_outputs=False)
        self.flag = mx.zeros((_gate.FLAG_WORDS,), dtype=mx.uint32)
        self.rows = mx.zeros((max(2048, 2 * self.slot_words),), dtype=mx.uint32)
        mx.eval(self.flag, self.rows)
        self.flag_view = np.array(self.flag, copy=False)
        self.rows_view = np.array(self.rows, copy=False)
        self.rows_view[0] = 0xABCD
        if not (self.flag_view.flags.writeable and int(self.rows[0].item()) == 0xABCD):
            raise RuntimeError("the NumPy view does not share the MLX buffer")
        self.rows_view[0] = 0

    def lookup(self, seq):
        """packed, scales (bf16), biases (bf16) shaped (1, R, *), and the status output."""
        R = self.R
        packed, scales, biases, status = self.kernel(
            inputs=[self.flag, mx.array([seq], dtype=mx.uint32), self.rows],
            template=[("MAXIT", self.maxit), ("SLOT", self.slot_words), ("PW", R * self.pw), ("SW", R * self.sw)],
            grid=(256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(1, R, self.pw), (1, R, self.sw), (1, R, self.bw), (1,)],
            output_dtypes=[mx.uint32] * 4)
        return packed, mx.view(scales, mx.bfloat16), mx.view(biases, mx.bfloat16), status

    def slot(self, seq):
        base = (seq % 2) * self.slot_words
        return self.rows_view[base:base + self.slot_words]

    def fill(self, seq, toks):
        if len(toks) != self.R:
            raise ValueError(f"{len(toks)} tokens for {self.R} rows")
        t = np.asarray(toks, dtype=np.int64)
        if t.min() < 0 or t.max() >= self.table.vocab:
            raise IndexError("token id out of range")
        R, pw, sw, bw = self.R, self.pw, self.sw, self.bw
        s = self.slot(seq)
        mm = self.table.mm
        s[:R * pw].reshape(R, pw)[:] = mm["weight"][t]
        s[R * pw:R * (pw + sw)].reshape(R, sw)[:] = np.ascontiguousarray(mm["scales"][t]).view(np.uint32)
        s[R * (pw + sw):R * (pw + sw + bw)].reshape(R, bw)[:] = np.ascontiguousarray(mm["biases"][t]).view(np.uint32)

    def fill_row(self, seq, i, tok):
        """Row i of fill(seq, toks) alone (the same words at the same places), so a caller can fill rows as their
        tokens become known and publish once (mtpgen's early verify, bench/2026-12-11-q4-mtphost)."""
        t = int(tok)
        if not 0 <= i < self.R:
            raise IndexError(f"row {i} of {self.R}")
        if not 0 <= t < self.table.vocab:
            raise IndexError("token id out of range")
        R, pw, sw, bw = self.R, self.pw, self.sw, self.bw
        s = self.slot(seq)
        mm = self.table.mm
        s[i * pw:(i + 1) * pw] = mm["weight"][t]
        s[R * pw + i * sw:R * pw + (i + 1) * sw] = np.ascontiguousarray(mm["scales"][t]).view(np.uint32)
        s[R * (pw + sw) + i * bw:R * (pw + sw) + (i + 1) * bw] = np.ascontiguousarray(mm["biases"][t]).view(np.uint32)

    def publish(self, seq):
        _gate._barrier()
        self.flag_view[0] = seq

    def release(self, seq):
        self.slot(seq)[:] = 0
        self.publish(seq)


def _emb_call(self, x):
    p = _B["emb"]
    if p is not None:
        g, seq = p
        if tuple(x.shape) != (1, g.R):
            raise RuntimeError(f"gated build: embedding input {tuple(x.shape)}, gate rows {g.R}")
        _B["emb"] = None
        packed, scales, biases, status = g.lookup(seq)
        _B["emb_status"] = status
        STATS["emb_gated"] += 1
        out = self._deq(packed, scales, biases)
        after = _B["after"]
        if after:
            _B["after"] = None
            (out,) = mx.depends([out], list(after))
            STATS["emb_after"] += 1
        return out
    return _ORIG["emb"](self, x)


def _ng_call(self, input_ids, cache):
    p = _B["ng"]
    if p is not None:
        g, seq = p
        T = int(input_ids.shape[1])
        if input_ids.shape[0] != 1 or g.R != 16 * T:
            raise RuntimeError(f"gated build: n-gram input {tuple(input_ids.shape)}, gate rows {g.R}")
        _B["ng"] = None
        values, status = g.lookup(seq)
        _B["ng_status"] = status
        STATS["ng_gated"] += 1
        return values.reshape(1, T, -1)
    return _ORIG["ng"](self, input_ids, cache)


def _layer_call(self, *a, **k):
    out = _ORIG["layer"](self, *a, **k)
    rec = _B["rec"]
    if rec is not None:
        layer = pfsched._S["lidx"].get(id(self))
        if layer is not None:
            rec.append(pfsched._outs(out, a, k, layer))
            STATS["layers_recorded"] += 1
    return out


def install():
    """Patch (idempotent) HostEmbedding.__call__, Qwen4ExpNGramEmbedding.__call__ and Qwen4ExpDecoderLayer.__call__
    around whatever is installed now; they act only inside gated() / record()."""
    if "emb" in _ORIG:
        return
    if not pfsched._S["lidx"]:
        raise RuntimeError("install fastq4.pfsched first (its layer index is used to record layers)")
    _ORIG["emb"] = embedhost.HostEmbedding.__call__
    embedhost.HostEmbedding.__call__ = _emb_call
    _ORIG["ng"] = Qwen4ExpNGramEmbedding.__call__
    Qwen4ExpNGramEmbedding.__call__ = _ng_call
    _ORIG["layer"] = Qwen4ExpDecoderLayer.__call__
    Qwen4ExpDecoderLayer.__call__ = _layer_call


@contextlib.contextmanager
def gated(egate, eseq, ngate, nseq, T, after=None):
    """Build one T-row target forward whose embedding and n-gram rows come from (egate, eseq) and (ngate, nseq).
    Yields a dict whose emb_status / ng_status hold the gate kernels' status outputs after the build.

    after: arrays the forward must run after (mx.depends on the embedding output, which every layer's in-place KV and
    indexer write depends on). mtpgen passes a released early chunk's arrays, whose in-place writes are in no graph
    the rebuilt verify reads (bench/2026-12-11-q4-mtphost)."""
    if "emb" not in _ORIG:
        raise RuntimeError("fastq4.mtploop.install() first")
    if egate.R != T or ngate.R != 16 * T:
        raise ValueError("gate rows do not match T")
    _B.update(emb=(egate, eseq), ng=(ngate, nseq), emb_status=None, ng_status=None, after=after or None)
    ok = False
    try:
        yield _B
        ok = True
    finally:
        left = [k for k in ("emb", "ng") if _B[k] is not None]
        if _B["after"] is not None:
            left.append("after")
        _B["emb"] = _B["ng"] = _B["after"] = None
        if ok and left:
            raise RuntimeError(f"the gated build never reached {left}")


@contextlib.contextmanager
def record(rec):
    if _B["rec"] is not None:
        raise RuntimeError("nested record")
    _B["rec"] = rec
    try:
        yield rec
    finally:
        _B["rec"] = None


def chunks(rec, bounds):
    """Layer arrays split at `bounds` (layer indices, increasing): [rec[0:b0], rec[b0:b1], ..., rec[bk:]] flattened."""
    edges = [0] + [b for b in bounds if 0 < b < len(rec)] + [len(rec)]
    return [[x for layer in rec[a:b] for x in layer] for a, b in zip(edges, edges[1:]) if b > a]
