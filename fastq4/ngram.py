"""Host side of Qwen4's n-gram embedding (the PLE on layer 1): ids from the last three tokens, rows from SSD.

The rows a decode step needs depend only on the last three token ids, never on hidden states, so the host can
work them out and read them while the GPU runs. This mirrors mlx-vlm 0.8.3 `qwen4_exp`
(`Qwen4ExpNGramEmbedding.__call__` and `_shift_right_ignore_eos` in language.py, `QuantizedMMapNGramEmbedding`
in ple_storage.py) and takes its constants from the loaded module:

- the history is the previous two tokens (end-of-sequence ids at the start) plus the new ones;
- shift s of position i is the token s places back, or eos when that crosses the start of the history or an
  eos before position i (an eos starts a new segment);
- 2-gram heads 0..7 hash shifts 0..1, 3-gram heads 8..15 hash shifts 0..2: XOR of token * multiplier (each
  multiplier is below 2**63 / vocab, so for token ids below the vocabulary size there is no overflow and nothing
  is negative), modulo the head's prime, plus the head's offset into the table.

The table (models/qwen4-ext/ple-store.json, layout safetensors_ranges) is 4-bit affine, group 32, 128 values
per row: per row 16 uint32 of packed weights, 4 bf16 scales and 4 bf16 biases, each kind in its own byte range
of the checkpoint's safetensors files, in 128 shards of rows. models/qwen4-ext-il holds the same rows in mlx-vlm's
own "interleaved_q4" layout (one 80-byte record per row, bench/2026-12-07-q4-lookup/make_interleaved.py), which
RowReader also reads, one read per row. A row is written for the GPU as 20 uint32:
words 0-15 the packed weights, 16-17 the scales, 18-19 the biases (bf16 bit patterns, two per word).
"""
import bisect
import fcntl
import os
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROW_WORDS = 20  # 16 packed + 2 scales + 2 biases
F_RDADVISE = 44  # macOS fcntl: start an asynchronous read of a byte range into the page cache (sys/fcntl.h)


class HostNGram:
    def __init__(self, module):
        self.eos = int(module.eos_token_id)
        self.n = int(module.ngram_size)
        self.ctx = int(module.context_len)
        self.hpn = int(module.heads_per_ngram)
        self.mult = [int(v) for v in np.array(module.layer_multipliers).tolist()]
        self.sizes = [int(v) for v in np.array(module.ngram_heads_vocab_sizes).tolist()]
        self.offsets = [int(v) for v in np.array(module.ngram_heads_offsets).tolist()]
        self.heads = len(self.sizes)
        if (self.n, self.ctx, self.heads) != (3, 2, 2 * self.hpn):
            raise ValueError("HostNGram supports n-gram size 3 (2-gram and 3-gram heads) only")
        self.vocab = int(module.unigram_vocab_size)
        for m in self.mult:   # token < vocab, so token * m < 2**63: no int64 overflow in MLX, never negative
            if m <= 0 or m * self.vocab >= 2**63:
                raise ValueError("multiplier out of the range this mirror assumes")

    def ids_decode(self, h0, h1, tok):
        """Row ids (16 Python ints) for one decode token `tok` after history (h0, h1)."""
        eos = self.eos
        in_seg = 0 if h1 == eos else (1 if h0 == eos else 2)
        v1 = h1 if in_seg >= 1 else eos
        v2 = h0 if in_seg >= 2 else eos
        m2 = (tok * self.mult[0]) ^ (v1 * self.mult[1])
        m3 = m2 ^ (v2 * self.mult[2])
        s, o, k = self.sizes, self.offsets, self.hpn
        return [m2 % s[j] + o[j] for j in range(k)] + [m3 % s[j] + o[j] for j in range(k, 2 * k)]

    def ids_sequence(self, tokens, previous):
        """Row ids, shape (len(tokens), 16) int64, for `tokens` after the two-token history `previous`."""
        h = np.concatenate([np.asarray(previous, np.int64), np.asarray(tokens, np.int64)])
        pos = np.arange(h.size)
        eos_pos = np.where(h == self.eos, pos, -1)
        prev_eos = np.concatenate([[-1], np.maximum.accumulate(eos_pos)[:-1]])
        in_seg = pos - (prev_eos + 1)
        sh = [h]
        for s in range(1, self.n):
            src = pos - s
            valid = (in_seg >= s) & (src >= 0)
            sh.append(np.where(valid, h[np.maximum(src, 0)], self.eos))
        sizes = np.asarray(self.sizes, np.int64)
        offsets = np.asarray(self.offsets, np.int64)
        blocks = []
        for ng in range(2, self.n + 1):
            a, b = (ng - 2) * self.hpn, (ng - 1) * self.hpn
            mixed = sh[0] * self.mult[0]
            for p in range(1, ng):
                mixed = mixed ^ (sh[p] * self.mult[p])
            blocks.append(mixed[:, None] % sizes[None, a:b] + offsets[None, a:b])
        return np.concatenate(blocks, axis=1)[-len(tokens):]


class RowReader:
    """Reads table rows with pread on the safetensors files.

    mode "advise" (the decode default): an F_RDADVISE read-ahead for every byte range first, then the preads one
    by one, so cold ranges are fetched in parallel by the kernel; 16 random rows took 0.47 ms cold and 0.08 ms
    warm (medians) against 0.68 / 0.31 ms with 16 threads and 4.25 / 0.04 ms one by one (Dec 6,
    scratchpad toys and fastq4/check_ngram.py). threads > 0 reads with a pool of that many threads instead, each
    taking one contiguous slice of the rows (the advice first if advise is also set); threads 0 without advise
    reads one by one. A prefill chunk (8k prompt, chunk 0: 20,718 rows, 56,860 reads of 16 KiB) took 0.54 s with
    advise and 0.55 s with 16 threads from an evicted table, no model loaded (Dec 7, exploratory,
    bench/2026-12-07-q4-lookup/). native=True reads with fastq4/rowread.c instead (same options, the same bytes):
    offsets from numpy, one C call per read, the GIL released while it runs.
    """

    def __init__(self, store, threads=0, advise=True, native=False):
        if (store._bits, store._group_size, store.row_width) != (4, 32, 128):
            raise ValueError("RowReader expects 4-bit, group 32, 128-wide rows")
        self.starts, self.shards, fds = [], [], {}
        il = getattr(store, "_interleaved", None)
        if il is not None:
            # mlx-vlm's "interleaved_q4" layout: one 80-byte record per row, weight / scales / biases in that order
            # (_AFFINE_TENSORS), which is the 20-word row this reader writes; one read per row
            if il.shape[1] != 80 or [n for n, _ in store._tensor_layout] != ["weight", "scales", "biases"]:
                raise ValueError("RowReader expects 80-byte interleaved records: weight, scales, biases")
            fd = os.open(os.path.realpath(il.filename), os.O_RDONLY)
            fds[il.filename] = fd
            self.starts, self.shards = [0], [[(fd, int(il.offset), 80)]]
        elif not store._shards:
            raise ValueError("RowReader expects the safetensors_ranges or interleaved_q4 layout")
        for start, _end, arrays in store._shards:
            parts = []
            for name, nbytes in (("weight", 64), ("scales", 8), ("biases", 8)):
                mm = arrays[name]
                if mm.strides[0] != nbytes:
                    raise ValueError(f"{name} rows are not {nbytes} bytes apart")
                fn = os.path.realpath(mm.filename)
                if fn not in fds:
                    fds[fn] = os.open(fn, os.O_RDONLY)
                parts.append((fds[fn], int(mm.offset), nbytes))
            self.starts.append(start)
            self.shards.append(parts)
        self.row_count = store.row_count
        self._fds = list(fds.values())
        self.threads = threads
        self.advise = advise
        self.native = None
        if native:
            from .rowread import Native
            self.native = Native(self.starts, self.shards, self.row_count, 4 * ROW_WORDS)
        self.pool = ThreadPoolExecutor(threads, thread_name_prefix="fastq4-rows") if threads and not native else None
        self.bytes_read = 0

    def _ranges(self, row_id):
        if not 0 <= row_id < self.row_count:
            raise IndexError("n-gram row outside the table")
        k = bisect.bisect_right(self.starts, row_id) - 1
        local = row_id - self.starts[k]
        return [(fd, base + local * nbytes, nbytes) for fd, base, nbytes in self.shards[k]]

    def _read_ranges(self, ranges, out_row):
        buf = bytearray()
        for fd, off, nbytes in ranges:
            b = os.pread(fd, nbytes, off)
            if len(b) != nbytes:
                raise OSError("short read from the n-gram table")
            buf += b
        out_row[:] = np.frombuffer(bytes(buf), dtype=np.uint32)

    def _read_one(self, row_id, out_row):
        self._read_ranges(self._ranges(row_id), out_row)

    def read(self, ids, out):
        """Write rows `ids` into `out`, a (len(ids), 20) uint32 array (may be a view of GPU memory)."""
        if self.native is not None:
            self.native.read(ids, out, self.threads, self.advise)
            self.bytes_read += 80 * len(ids)
            return
        rs = None
        if self.advise:
            rs = [self._ranges(r) for r in ids]
            for ranges in rs:
                for fd, off, nbytes in ranges:
                    fcntl.fcntl(fd, F_RDADVISE, struct.pack("qi4x", off, nbytes))
        if self.pool is not None:
            if rs is None:
                rs = [self._ranges(r) for r in ids]
            n = len(ids)
            k = min(self.threads, n)   # small reads (decode): one row per task

            def part(j):
                for i in range(j * n // k, (j + 1) * n // k):
                    self._read_ranges(rs[i], out[i])
            list(self.pool.map(part, range(k)))
        elif rs is not None:
            for i, ranges in enumerate(rs):
                self._read_ranges(ranges, out[i])
        else:
            for i, r in enumerate(ids):
                self._read_one(r, out[i])
        self.bytes_read += 80 * len(ids)

    def close(self):
        if self.pool:
            self.pool.shutdown()
        for fd in self._fds:
            os.close(fd)
