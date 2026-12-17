"""Prefill for Qwen4 next to the gated decode (fastq4/generate.py): MLX's default command buffers while the prompt
goes through, and the prompt's n-gram rows read ahead of the GPU. Same kernels and same rows, so the output must be
bit-identical to stock mlx-vlm 0.8.3; only scheduling changes.

Buffers. Gated decode needs large command buffers (MLX_MAX_OPS_PER_BUFFER >= 500 in the environment). With them,
prefill ran at about half of stock's speed apart from the n-gram lookup (160-285 against 455-467 tok/s, Dec 6 logs;
bench/2026-12-06-q4-prefill/README.md) and needed prefill_layer_eval to fit in memory. MLX 0.32.5 reads the limits
through mx.config at each command-buffer check, so they can change at run time. With `buffers=True`, every forward
pass of the language model with input embeddings or more than one token (the prompt chunks and the last prompt
token) sets MLX's own defaults for this machine (PREFILL_OPS / PREFILL_MB: 50 / 50 on the M1 Max, applegpu_g13s,
read from mx.config in a process without the variables), and every other pass (one-token decode) sets the values the
process had at install (the environment's). The setting stays after the pass returns, because mlx-vlm evaluates a
pass's outputs after it returns; the install values come back when the generation ends.

Rows. Stock reads each prompt chunk's n-gram rows (16 per token, 80 bytes in three byte ranges of an 11.9 GiB table)
through np.memmap, one page fault at a time: 4-5 s for a 2048-token chunk read cold (Dec 6, host-only toy). With
`rows="sync"` the store's `_read_rows` reads calls of at least MIN_ROWS rows with fastq4.ngram.RowReader instead
(read-ahead advice for every range, then pread: 0.3-0.5 s a chunk cold). `rows="ahead"` also starts a thread when a
generation starts: it works out each prompt chunk's row ids on the host (HostNGram over the whole prompt, the chunks
of mlx-vlm's prefill loop) and reads them, at most AHEAD chunks ahead of the lookup; a lookup then waits only while
the thread is behind. A lookup whose ids differ from the next predicted chunk (another chunking, a history that was
not read) is read synchronously, so a wrong prediction costs time, never values. Either way the rows go into stock's
own code (QuantizedMMapNGramEmbedding.__call__ after `_read_rows`): the same bytes, the same dequantization.

Defaults (bench/2026-12-07-q4-lookup/ phase 4, 15 fresh processes, evicted interleaved table, measured here): the
native reader with 48 threads and EARLY. Against the Python reader without EARLY: TTFT 1.730 / 14.525 / 61.139 s
against 1.827 / 14.638 / 61.106 at 1k / 8k / 32k (medians of 3; 1k beyond the noise, 8k and 32k within it), lookup
wait 0.000 s at every depth against 0.09 / 0.20 / 0.15; tokens and logprob hashes identical.

Early start (EARLY, added 2026-12-07). The table is used by one layer (the PLE layer, layer index 1 of 40).
mlx-vlm builds a chunk's whole graph before it evaluates it, so while the lookup waits for the chunk's rows the GPU
has nothing to do. With EARLY, a prefill pass whose rows are not ready yet first calls mx.async_eval on the PLE
layer's input, so the GPU runs the embedding and layer 0 of that chunk during the read. The same kernels on the same
inputs; only the point where evaluation starts moves.

usage (from a bench script, after mlx_vlm.utils.load and fastq4.generate.install):
    from fastq4 import prefill
    st = prefill.install(model, buffers=True, rows="ahead")   # rows: None, "sync" or "ahead"
    st.stats()                                                 # counters since st.reset_stats()
"""
import threading
import time

import mlx.core as mx
import numpy as np

from mlx_vlm.generate import dispatch
from mlx_vlm.generate.common import DEFAULT_PREFILL_STEP_SIZE
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpPLELayer
from mlx_vlm.models.qwen4_exp.ple_storage import _DTYPES, QuantizedMMapNGramEmbedding

from . import generate as fg
from .ngram import ROW_WORDS, HostNGram, RowReader

PREFILL_OPS = 50
PREFILL_MB = 50
MIN_ROWS = 64       # smaller lookups (the last prompt token, ungated decode) keep stock's read
AHEAD = 2           # chunks the thread may read ahead of the lookup
# RowReader options for prefill rows: the native reader, 48 threads, no advice (bench/2026-12-07-q4-lookup/ phase 4;
# before 2026-12-07 08:46 GMT {"threads": 0, "advise": True}, the Python reader with read-ahead advice)
READER = {"threads": 48, "advise": False, "native": True}
EARLY = True        # start the GPU on the PLE layer's input while a prefill chunk's rows are being read (phase 4)

_S = None
_orig_read_rows = QuantizedMMapNGramEmbedding._read_rows
_orig_ple_call = Qwen4ExpPLELayer.__call__


def _split(out):
    """(n, 20) uint32 rows -> stock _read_rows' tuple: weight (n, 16) <u4, scales (n, 4) <u2, biases (n, 4) <u2."""
    bf = _DTYPES["BF16"]
    return (np.ascontiguousarray(out[:, :16]).view(_DTYPES["U32"]),
            np.ascontiguousarray(out[:, 16:18]).view(bf),
            np.ascontiguousarray(out[:, 18:20]).view(bf))


class Ahead:
    """Reads predicted lookups' rows on a thread. `chunks`: sorted unique row ids per lookup, in call order."""

    def __init__(self, state, chunks):
        self.s = state
        self.ids = chunks
        self.rows = [None] * len(chunks)
        self.next = 0
        self.cv = threading.Condition()
        self.stop = False
        self.err = None
        self.t0 = time.perf_counter()
        self.reader = RowReader(state.store, **READER)
        self.th = threading.Thread(target=self._run, name="fastq4-prefill-rows", daemon=True)
        self.th.start()

    def _run(self):
        try:
            for k, u in enumerate(self.ids):
                with self.cv:
                    while not self.stop and k >= self.next + AHEAD:
                        self.cv.wait()
                    if self.stop:
                        return
                out = np.empty((len(u), ROW_WORDS), np.uint32)
                t = time.perf_counter()
                self.reader.read(u.tolist(), out)
                t1 = time.perf_counter()
                self.s.thread_read_s += t1 - t
                self.s.reads.append((k, len(u), round(t - self.t0, 4), round(t1 - t, 4)))
                with self.cv:
                    self.rows[k] = out
                    self.cv.notify_all()
        except BaseException as e:   # reported through the lookup, which then reads synchronously
            with self.cv:
                self.err = repr(e)
                self.cv.notify_all()

    def ready(self):
        """True when the next predicted chunk's rows are read (or no chunk is left to wait for)."""
        k = self.next
        return k >= len(self.rows) or self.rows[k] is not None or self.err is not None

    def take(self, ids):
        """Rows for this lookup if it is the next predicted chunk, else None (the caller reads synchronously)."""
        k = self.next
        if k >= len(self.ids) or not np.array_equal(self.ids[k], ids):
            self.s.mismatches += 1
            return None
        t = time.perf_counter()
        with self.cv:
            while self.rows[k] is None and self.err is None and self.th.is_alive():
                self.cv.wait(0.5)
            out, self.rows[k] = self.rows[k], None
            self.next = k + 1
            self.cv.notify_all()
        t1 = time.perf_counter()
        self.s.wait_s += t1 - t
        self.s.waits.append((k, round(t - self.t0, 4), round(t1 - t, 4)))
        if out is None:
            self.s.thread_errors += 1
            return None
        self.s.ahead_rows += len(ids)
        return out

    def close(self):
        with self.cv:
            self.stop = True
            self.cv.notify_all()
        self.th.join()
        self.reader.close()
        if self.err:
            self.s.last_error = self.err


class State:
    def __init__(self, mod, buffers=True, rows="ahead"):
        if rows not in (None, "sync", "ahead"):
            raise ValueError(f"rows must be None, 'sync' or 'ahead', not {rows!r}")
        self.mod = mod
        self.store = mod.ngram_embedding
        if not isinstance(self.store, QuantizedMMapNGramEmbedding):
            raise RuntimeError("the n-gram table is not mlx-vlm's QuantizedMMapNGramEmbedding")
        if self.store.cache_rows:
            raise RuntimeError("fastq4.prefill expects the table's row cache off (ple_storage cache_rows 0)")
        self.host = HostNGram(mod)
        self.buffers, self.rows = buffers, rows
        self.reader = RowReader(self.store, **READER) if rows else None
        self.decode_cfg = (mx.config.get("MLX_MAX_OPS_PER_BUFFER", -1), mx.config.get("MLX_MAX_MB_PER_BUFFER", -1))
        if buffers and min(self.decode_cfg) <= 0:
            raise RuntimeError("buffers=True needs MLX_MAX_OPS_PER_BUFFER and MLX_MAX_MB_PER_BUFFER set (decode values)")
        self.cfg = None
        self.ahead = None
        self.reset_stats()

    def reset_stats(self):
        self.lookups = self.ahead_rows = self.sync_rows = self.mismatches = self.thread_errors = 0
        self.read_s = self.wait_s = self.thread_read_s = 0.0
        self.prefill_passes = self.decode_passes = self.early_evals = 0
        self.last_error = None
        self.reads, self.waits = [], []   # per chunk (k, rows, start s, read s); per lookup (k, start s, wait s)

    def stats(self):
        return {"lookups": self.lookups, "ahead_rows": self.ahead_rows, "sync_rows": self.sync_rows,
                "mismatches": self.mismatches, "thread_errors": self.thread_errors, "last_error": self.last_error,
                "read_s": round(self.read_s, 4), "wait_s": round(self.wait_s, 4),
                "thread_read_s": round(self.thread_read_s, 4), "prefill_passes": self.prefill_passes,
                "decode_passes": self.decode_passes, "buffers": self.buffers, "rows": self.rows,
                "decode_cfg": list(self.decode_cfg), "prefill_cfg": [PREFILL_OPS, PREFILL_MB],
                "reader": dict(READER), "early": EARLY, "early_evals": self.early_evals,
                "reads": list(self.reads), "waits": list(self.waits)}

    def set_cfg(self, prefill):
        cfg = (PREFILL_OPS, PREFILL_MB) if prefill else self.decode_cfg
        if cfg != self.cfg:
            mx.config.update("MLX_MAX_OPS_PER_BUFFER", int(cfg[0]))
            mx.config.update("MLX_MAX_MB_PER_BUFFER", int(cfg[1]))
            self.cfg = cfg

    # --- rows ---
    def read_rows(self, ids):
        t = time.perf_counter()
        out = self.ahead.take(ids) if self.ahead is not None else None
        if out is None:
            out = np.empty((len(ids), ROW_WORDS), np.uint32)
            self.reader.read(ids.tolist(), out)
            self.sync_rows += len(ids)
        self.lookups += 1
        self.read_s += time.perf_counter() - t
        return out

    def predict(self, tokens, history, step):
        """Sorted unique row ids of each lookup that reaches the reader, for a prompt run through mlx-vlm's prefill
        loop with chunk size `step` (None: the whole prompt in one pass)."""
        ids = self.host.ids_sequence(tokens, history)
        n = len(tokens)
        bounds = [(0, n)] if step is None or n <= 1 else (
            [(a, min(a + step, n - 1)) for a in range(0, n - 1, step)] + [(n - 1, n)])
        chunks = []
        for a, b in bounds:
            u = np.unique(ids[a:b].reshape(-1))
            if len(u) >= MIN_ROWS:
                chunks.append(u)
        return chunks

    def history(self, prompt_cache):
        """The PLE layer's two-token history, or None when it cannot be read cheaply (then no read-ahead)."""
        if prompt_cache is None:
            return (self.host.eos, self.host.eos)
        try:
            c = prompt_cache[self.mod.layer_idx]
            prev = c[3]
        except Exception:
            return None
        if prev is None:
            return (self.host.eos, self.host.eos)
        h = np.array(prev).reshape(-1)
        return (int(h[-2]), int(h[-1])) if h.size >= 2 else None

    def start(self, args, kwargs):
        if self.rows != "ahead" or kwargs.get("draft_model") is not None:
            return None
        input_ids = args[0] if args else kwargs.get("input_ids")
        if input_ids is None or kwargs.get("pixel_values") is not None or (len(args) > 2 and args[2] is not None):
            return None
        hist = self.history(kwargs.get("prompt_cache"))
        if hist is None:
            return None
        tokens = np.array(input_ids).reshape(-1).astype(np.int64)
        step = kwargs.get("prefill_step_size", DEFAULT_PREFILL_STEP_SIZE)
        self.ahead = Ahead(self, self.predict(tokens, hist, step))
        return self.ahead

    def finish(self):
        if self.ahead is not None:
            try:
                self.ahead.close()
            finally:
                self.ahead = None
        if self.buffers:
            self.set_cfg(False)


def _read_rows(self, row_ids):
    s = _S
    if s is None or s.reader is None or self is not s.store or len(row_ids) < MIN_ROWS:
        return _orig_read_rows(self, row_ids)
    ids = np.asarray(row_ids, dtype=np.int64)
    out = s.read_rows(ids)
    self._misses += len(ids)      # as stock counts rows it reads from the table
    self._bytes += out.nbytes
    return _split(out)


def _ple_call(self, hidden_states, *args, **kwargs):
    s = _S
    if (EARLY and s is not None and s.ahead is not None and hidden_states.ndim >= 2 and hidden_states.shape[1] > 1
            and not s.ahead.ready()):
        mx.async_eval(hidden_states)
        s.early_evals += 1
    return _orig_ple_call(self, hidden_states, *args, **kwargs)


def _wrap_lm_call(orig):
    def call(self, inputs, inputs_embeds=None, mask=None, cache=None, **kwargs):
        s = _S
        if s is not None and s.buffers:
            shape = tuple(getattr(inputs, "shape", ()))
            prefill = inputs_embeds is not None or (len(shape) >= 2 and shape[1] > 1)
            s.set_cfg(prefill)
            if prefill:
                s.prefill_passes += 1
            else:
                s.decode_passes += 1
        return orig(self, inputs, inputs_embeds, mask, cache, **kwargs)
    call._fastq4_prefill = True
    return call


def _wrap_generate_step(orig):
    def generate_step(*args, **kwargs):
        s = _S
        if s is None:
            yield from orig(*args, **kwargs)
            return
        try:
            s.start(args, kwargs)
            yield from orig(*args, **kwargs)
        finally:
            s.finish()
    generate_step._fastq4_prefill = True
    return generate_step


def install(model, buffers=True, rows="ahead"):
    """Patch mlx-vlm in this process (no file is changed); call after fastq4.generate.install (and set_enabled)."""
    global _S
    if _S is not None:
        raise RuntimeError("already installed")
    mods = [layer.ple.ple_embedding for layer in model.language_model.model.layers
            if getattr(layer, "ple", None) is not None]
    if len(mods) != 1:
        raise RuntimeError(f"expected one PLE layer, found {len(mods)}")
    _S = State(mods[0], buffers=buffers, rows=rows)
    QuantizedMMapNGramEmbedding._read_rows = _read_rows
    Qwen4ExpPLELayer.__call__ = _ple_call
    cls = type(model.language_model)
    if not getattr(cls.__call__, "_fastq4_prefill", False):
        cls.__call__ = _wrap_lm_call(cls.__call__)
    old = fg._orig_generate_step
    fg._orig_generate_step = _wrap_generate_step(old)   # the gated wrapper calls it by this name
    if dispatch.generate_step is old:                    # gating off: stream_generate calls it directly
        dispatch.generate_step = fg._orig_generate_step
    return _S


def install_state_for_tests(mod, rows="ahead"):
    """CPU checks: the row path alone, on a bare PLE module (fastq4/check_prefill.py)."""
    global _S
    _S = State(mod, buffers=False, rows=rows)
    QuantizedMMapNGramEmbedding._read_rows = _read_rows
    return _S


def uninstall_rows_for_tests():
    global _S
    _S = None
    QuantizedMMapNGramEmbedding._read_rows = _orig_read_rows
