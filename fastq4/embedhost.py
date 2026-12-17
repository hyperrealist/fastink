"""Token embedding table off the GPU: rows read on the host from the model's safetensors file and dequantized on the
GPU by the same call as stock, so the outputs are the same bits.

Qwen4's embed_tokens (oQ4e) is an 8-bit affine QuantizedEmbedding with group 64: 248,320 rows of 512 uint32 words,
32 bf16 scales and 32 bf16 biases, 0.540 GB held in GPU memory (safetensors headers, Dec 8) for a lookup of a few
rows per pass. At 200k that is about 23k tokens of bf16 cache (23.7 KB per token, bench/2026-12-08-q4-mem). Stock's
call (mlx.nn QuantizedEmbedding.__call__, MLX 0.32.5) is

    mx.dequantize(weight[x], scales=scales[x], biases=biases[x], group_size=64, bits=8, mode="affine")

The gathers only copy rows, so the same rows read from the file, passed to the same mx.dequantize with the same
shapes, give the same output bit for bit.

install(model, model_path) puts a HostEmbedding in place of model.language_model.model.embed_tokens. It holds the
same three arrays (resident: calls run stock's code), and install checks, bit for bit, that the loaded arrays equal
the file's bytes. evict() frees the arrays; restore() loads them back from the file. While evicted, a call:
- in a gated decode step (fastq4/generate.py's controller active and decoding, one token): an EmbedGate kernel at
  the top of the step waits for the host, which writes the token's row into the gate slot when mlx-vlm yields the
  token, before the n-gram rows (generate.py Controller.token). The step is still built and committed before its
  token is known; the GPU now waits for the host before layer 0 instead of before the PLE in layer 1, so each step
  pays about one layer's GPU time (the gate already waits 0.3-0.6 ms per step for the host in X, q4-mem raw data);
  every command buffer of the step now follows a gate, so the whole step must fit in MLX's in-flight limit
  (generate.py: about 11 buffers); before, only the buffers after layer 1's PLE had to. Checked 2026-12-08
  (check_embedhost.py, one run each, 1k and 3k prompts, 64 tokens): engine X at MLX_MAX_OPS_PER_BUFFER=1000 passes
  (decode resident/evicted 74.75/75.23 and 69.13/69.29 tok/s); the plain gated engine without the fused kernels
  ("gateB") times out at the first step at 1000 (twice, the second with the same code as the passing run) and
  passes at 4000 (fewer, larger buffers). Raw outputs: bench/2026-12-08-q4-embedhost/raw/. Consistent with the
  limit, not proven by it; an engine that issues more buffers per step needs a larger ops-per-buffer setting;
  since 2026-12-09 the setting is 100000, at which a decode step makes no counted commit (generate.py's note);
- inside stock's get_input_embeddings called by fastq4/embedpf.py for a prompt it will chunk (embedpf.CHUNKING):
  stock's whole-prompt result is dropped unevaluated, so a lazy NaN placeholder of the same shape and dtype is
  returned (if anything ever evaluated it, the outputs would be NaN, not quietly wrong);
- otherwise (prefill chunks, the last prefill step): turns the ids into NumPy (a host sync on the ids, which in
  prefill are the prompt's) and reads the rows from read-only NumPy memmaps of the file's byte ranges.

Hazard: an evicted call outside a gated step with ids not yet evaluated waits on the GPU queue; while a gated step
waits for its publish that deadlocks (fastq4/generate.py). Prefill and the last prefill step run before any gated
step, and speculative decoding is not gated.

usage: from fastq4 import embedhost
       emb = embedhost.install(model, model_path)    # after generate.install and the other fastq4 installs
       emb.evict()                                   # 0.540 GB freed; emb.restore() to undo
"""
import json
import struct
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from . import gate as _gate

PREFIX = "language_model.model.embed_tokens."
NAMES = ("weight", "scales", "biases")
_NP = {"U32": np.uint32, "BF16": np.uint16}
STATS = {"resident_calls": 0, "host_calls": 0, "host_rows": 0, "gated": 0, "published": 0, "deferred": 0,
         "evictions": 0, "restores": 0, "freed_bytes": 0, "verified_bytes": 0}


def _ranges(model_path, prefix=PREFIX):
    """{name: (file, byte offset, safetensors dtype, shape, nbytes)} for the three tensors."""
    p = Path(model_path)
    wmap = json.loads((p / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for n in NAMES:
        f = p / wmap[prefix + n]
        with open(f, "rb") as h:
            hn = struct.unpack("<Q", h.read(8))[0]
            hd = json.loads(h.read(hn))
        e = hd[prefix + n]
        a, b = e["data_offsets"]
        out[n] = (f, 8 + hn + a, e["dtype"], tuple(e["shape"]), b - a)
    return out


class HostTable:
    """Read-only memmaps of the table's three byte ranges; bf16 kept as uint16 words."""

    def __init__(self, model_path, prefix=PREFIX):
        self.mm = {}
        for n, (f, off, dt, shape, nb) in _ranges(model_path, prefix).items():
            if dt not in _NP:
                raise RuntimeError(f"{prefix}{n}: dtype {dt} not handled")
            npdt = _NP[dt]
            if nb != int(np.prod(shape)) * np.dtype(npdt).itemsize:
                raise RuntimeError(f"{prefix}{n}: {nb} bytes for shape {shape}")
            self.mm[n] = np.memmap(f, dtype=npdt, mode="r", offset=off, shape=shape)
        self.bf16 = {n: self.mm[n].dtype == np.uint16 for n in NAMES}
        self.vocab = self.mm["weight"].shape[0]
        self.words = self.mm["weight"].shape[1]
        self.sw = self.mm["scales"].shape[1] // 2      # uint32 words of scales per row (bf16 pairs)
        self.bw = self.mm["biases"].shape[1] // 2
        if self.mm["scales"].shape[1] % 2 or self.mm["biases"].shape[1] % 2:
            raise RuntimeError("odd number of bf16 scales or biases per row")

    def to_mx(self, name, a):
        x = mx.array(np.ascontiguousarray(a))
        return mx.view(x, mx.bfloat16) if self.bf16[name] else x

    def rows(self, ids):
        """The three gathered tensors for integer ids of any shape, as stock's weight[x], scales[x], biases[x]."""
        flat = ids.reshape(-1)
        if flat.size and (flat.min() < 0 or flat.max() >= self.vocab):
            raise IndexError(f"token id out of range [0, {self.vocab})")
        return [self.to_mx(n, self.mm[n][flat]).reshape(*ids.shape, -1) for n in NAMES]

    def full(self, name):
        return self.to_mx(name, self.mm[name])

    def write_row(self, tok, slot):
        """One row's words into a gate slot (uint32[words + sw + bw]) in the order EmbedGate splits them."""
        w = self.words
        slot[:w] = self.mm["weight"][tok]
        slot[w:w + self.sw] = self.mm["scales"][tok].view(np.uint32)
        slot[w + self.sw:w + self.sw + self.bw] = self.mm["biases"][tok].view(np.uint32)


EMBED_SOURCE = r"""
    uint tid = thread_position_in_threadgroup.x;
    threadgroup uint ok;
    uint w = want[0];
    if (tid == 0) {
        volatile coherent(system) device uint* f = (volatile coherent(system) device uint*)(flag);
        uint it = 0; uint got = 0;
        while (it < MAXIT) {
            metal::atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
            got = f[0];
            if (got == w) break;
            it++;
        }
        ok = (got == w) ? it + 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    metal::atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_system);
    volatile coherent(system) device uint* r = (volatile coherent(system) device uint*)(rows) + (w % 2) * SLOT;
    for (uint i = tid; i < SLOT; i += threads_per_threadgroup.x) {
        uint v = r[i];
        if (i < PW) packed[i] = v;
        else if (i < PW + SW) scales[i - PW] = v;
        else biases[i - PW - SW] = v;
    }
    if (tid == 0) status[0] = ok;
"""


class EmbedGate:
    """fastq4/gate.py's gate for one embedding row: the kernel spins on `flag` until it reads `want`, then copies
    slot want % 2 into the packed words, scales and biases. status = spin iterations + 1, or 0 at the cap (the
    outputs are then wrong and the caller must fail the request)."""

    def __init__(self, table, maxit=_gate.MAXIT):
        self.table = table
        self.maxit = maxit
        self.pw, self.sw, self.bw = table.words, table.sw, table.bw
        if self.sw != self.bw:
            raise RuntimeError("scales and biases of different widths")
        self.slot_words = self.pw + self.sw + self.bw
        self.kernel = mx.fast.metal_kernel(
            name="fastq4_embed_gate", input_names=["flag", "want", "rows"],
            output_names=["packed", "scales", "biases", "status"], source=EMBED_SOURCE, header=_gate.HEADER,
            atomic_outputs=False)
        # large buffers, so mx.fast.metal_kernel passes them as device memory (gate.py)
        self.flag = mx.zeros((_gate.FLAG_WORDS,), dtype=mx.uint32)
        self.rows = mx.zeros((max(2048, 2 * self.slot_words),), dtype=mx.uint32)
        mx.eval(self.flag, self.rows)
        self.flag_view = np.array(self.flag, copy=False)
        self.rows_view = np.array(self.rows, copy=False)
        self.rows_view[0] = 0xABCD
        if not (self.flag_view.flags.writeable and int(self.rows[0].item()) == 0xABCD):
            raise RuntimeError("the NumPy view does not share the MLX buffer")
        self.rows_view[0] = 0

    def lookup(self, seq, verbose=False):
        """The packed row, scales and biases for step `seq`, shaped as stock's gathers for x of shape (1, 1), plus
        the status output."""
        want = mx.array([seq], dtype=mx.uint32)
        packed, scales, biases, status = self.kernel(
            inputs=[self.flag, want, self.rows],
            template=[("MAXIT", self.maxit), ("SLOT", self.slot_words), ("PW", self.pw), ("SW", self.sw)],
            grid=(256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(1, 1, self.pw), (1, 1, self.sw), (1, 1, self.bw), (1,)],
            output_dtypes=[mx.uint32] * 4, verbose=verbose)
        return packed, mx.view(scales, mx.bfloat16), mx.view(biases, mx.bfloat16), status

    def slot(self, seq):
        base = (seq % 2) * self.slot_words
        return self.rows_view[base:base + self.slot_words]

    def publish_row(self, seq, tok):
        self.table.write_row(tok, self.slot(seq))
        _gate._barrier()
        self.flag_view[0] = seq
        STATS["published"] += 1

    def release(self, seq):
        """Publish zeros (only after an error: that step's output is discarded)."""
        self.slot(seq)[:] = 0
        _gate._barrier()
        self.flag_view[0] = seq


class HostEmbedding(nn.QuantizedEmbedding):
    """Stands where embed_tokens was. Resident: stock's call on the same arrays. Evicted: host rows (see module)."""

    def __init__(self, stock, table):
        nn.Module.__init__(self)    # not QuantizedEmbedding.__init__: that would quantize a random table
        self.group_size, self.bits, self.mode = stock.group_size, stock.bits, stock.mode
        self.num_embeddings, self.dims = stock.num_embeddings, stock.dims
        for n in NAMES:
            self[n] = stock[n]
        self.freeze()
        object.__setattr__(self, "_fq_table", table)
        object.__setattr__(self, "_fq_gate", None)
        object.__setattr__(self, "_fq_dtype", stock["scales"].dtype)   # stock's output dtype (mx.dequantize)

    @property
    def resident(self):
        return "weight" in self

    def _deq(self, w, s, b):
        return mx.dequantize(w, scales=s, biases=b, group_size=self.group_size, bits=self.bits, mode=self.mode)

    def __call__(self, x):
        if self.resident:
            STATS["resident_calls"] += 1
            return nn.QuantizedEmbedding.__call__(self, x)
        if _chunking():
            STATS["deferred"] += 1
            return mx.full((*x.shape, self.dims), float("nan"), dtype=self._fq_dtype)
        if tuple(x.shape) == (1, 1):
            out = _gated(self)
            if out is not None:
                return out
        ids = np.array(x)          # a host sync on the ids
        STATS["host_calls"] += 1
        STATS["host_rows"] += ids.size
        return self._deq(*self._fq_table.rows(ids))

    def gate(self):
        if self._fq_gate is None:
            object.__setattr__(self, "_fq_gate", EmbedGate(self._fq_table))
        return self._fq_gate

    def evict(self):
        if not self.resident:
            return 0
        freed = sum(self[n].nbytes for n in NAMES)
        for n in NAMES:
            self.pop(n)
        mx.clear_cache()
        STATS["evictions"] += 1
        STATS["freed_bytes"] += freed
        return freed

    def restore(self):
        if self.resident:
            return
        arrs = [self._fq_table.full(n) for n in NAMES]
        mx.eval(arrs)
        for n, a in zip(NAMES, arrs):
            self[n] = a
        self.freeze()
        STATS["restores"] += 1


def _chunking():
    m = sys.modules.get(__package__ + ".embedpf")
    return m is not None and m.CHUNKING


def _gated(emb):
    """The step's row through the EmbedGate when a gated decode step is being built, else None."""
    from . import generate as _gen
    c = _gen._CTRL
    if c is None or not c.active or not c.decoding:
        return None
    seq = c.claim_embed(emb.gate())
    STATS["gated"] += 1
    packed, scales, biases, status = emb.gate().lookup(seq)
    c.embed_status[seq] = status
    return emb._deq(packed, scales, biases)


def verify(emb, chunk_rows=16384):
    """The loaded arrays equal the file's bytes, bit for bit (chunked, so no 0.5 GB host copy)."""
    t = emb._fq_table
    for n in NAMES:
        a = emb[n]
        if a.dtype == mx.bfloat16:
            a = mx.view(a, mx.uint16)
        mm = t.mm[n]
        if tuple(a.shape) != mm.shape:
            raise RuntimeError(f"{n}: loaded {a.shape}, file {mm.shape}")
        for i in range(0, mm.shape[0], chunk_rows):
            if not np.array_equal(np.array(a[i:i + chunk_rows]), mm[i:i + chunk_rows]):
                raise RuntimeError(f"{n}: rows {i}..{i + chunk_rows} differ from the file")
        STATS["verified_bytes"] += mm.nbytes


def install(model, model_path, check=True):
    lm = model.language_model.model
    stock = lm.embed_tokens
    if isinstance(stock, HostEmbedding):
        return stock
    if not isinstance(stock, nn.QuantizedEmbedding) or stock.get("biases") is None:
        raise RuntimeError(f"embed_tokens is {type(stock).__name__}, expected an affine QuantizedEmbedding")
    emb = HostEmbedding(stock, HostTable(model_path))
    if check:
        verify(emb)
    lm.embed_tokens = emb
    return emb
