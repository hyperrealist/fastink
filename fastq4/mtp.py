"""Exact MTP k = 1 rounds, R2 (bench/2026-12-09-q4-mtpr2): mid-row rollback for a rejected verify row.

A k = 1 round verifies [a, b] at positions B, B+1 in one T = 2 forward (fastq4/verify.py: every row is the
one-token step's bits). On a reject (the target's y1 != b) the cache must be what one-token decode leaves after a
alone. R1 restored the pre-round snapshot and ran a again as a one-token step (a redo, ~16 ms). Here the verify
also captures, for every cache leaf, the state after row 0, and a reject restores that:

- attention leaves (KV cache, QSA indexer; the engine keeps its own state in their __dict__): a dict snapshot
  right after row 0's split attention call (verify.AFTER_ROW);
- GDN leaves: the fused kernel's mid outputs (gdn.core(mid=True): recurrent and conv state after row 0);
- the PLE layer's short-conv window and token history (ArraysCache.update_window, slots 2 and 3): the source's
  window one row earlier, source[:, 1 : 1 + width].

KV and indexer rows that row 1 wrote in place stay in the buffers past the restored offset; the next write at that
position overwrites them before anything reads them (R1's restore + redo relied on the same).

usage:
    from fastq4 import mtp
    mtp.install()                                  # after verify.install()
    with verify.rows(2), mtp.capture() as cp:
        out = lm(mx.array([[a, b]]), cache=cache, logits_to_keep=2)
    mx.eval(out.logits, cp.arrays())
    mids = cp.mids(cache, 0)                       # [(leaf, dict)] as after row 0
    ...
    verify.restore(mids)                           # on reject
"""
import contextlib

import mlx.core as mx
from mlx_vlm.models.cache import ArraysCache

from . import gdn, verify

_ORIG = {}
_CAP = {"cur": None}


class Capture:
    def __init__(self):
        self.att = {}       # row i -> {id(leaf): (leaf, dict after row i)}
        self.gdn = {}       # id(leaf) -> (leaf, conv states (T-1, 1, 3, C), recurrent states (T-1, 1, HV, DV, DK))
        self.win = {}       # id(leaf) -> (leaf, {slot: [window after row i for i < T-1]})
        self.gdn_fallbacks = 0

    def _after_row(self, cache, i):
        d = self.att.setdefault(i, {})
        for leaf in verify.leaves([cache]):
            d[id(leaf)] = (leaf, verify._cp(leaf.__dict__))

    def _window(self, leaf, index, source, width):
        T = source.shape[1] - width
        if T < 2:
            return
        ws = [mx.contiguous(source[:, i + 1:i + 1 + width]) for i in range(T - 1)]
        self.win.setdefault(id(leaf), (leaf, {}))[1][index] = ws

    def arrays(self):
        """The lazy mid arrays to evaluate with the forward (the windows are copies made only for the rollback)."""
        r = []
        for _, (_, slots) in self.win.items():
            for ws in slots.values():
                r += ws
        for _, (_, cs, st) in self.gdn.items():
            r += [cs, st]
        return r

    def mids(self, cache, i=0):
        """[(leaf, __dict__)] for every leaf of `cache` as one-token steps leave it after row i (for verify.restore)."""
        att = self.att.get(i, {})
        out = []
        for leaf in verify.leaves(cache):
            k = id(leaf)
            if k in att:
                if k in self.gdn or k in self.win:
                    raise RuntimeError("a leaf with both attention and array state")
                out.append(att[k])
                continue
            if k not in self.gdn and k not in self.win:
                raise RuntimeError(f"no mid state for cache leaf {type(leaf).__name__}")
            d = verify._cp(leaf.__dict__)
            slots = d["cache"]
            if k in self.gdn:
                _, cs, st = self.gdn[k]
                slots[0], slots[1] = cs[i], st[i]
            for index, ws in self.win.get(k, (None, {}))[1].items():
                slots[index] = ws[i]
            out.append((leaf, d))
        return out


def _update_window(self, index, source, width, *, lengths=None):
    cap = _CAP["cur"]
    if cap is not None:
        if lengths is not None or self.history_capacity:
            raise RuntimeError("mid capture: a masked or speculating window update")
        cap._window(self, index, source, int(width))
    return _ORIG["uw"](self, index, source, width, lengths=lengths)


def install():
    """Patch ArraysCache.update_window (idempotent; it records only inside `capture()`)."""
    if "uw" not in _ORIG:
        _ORIG["uw"] = ArraysCache.update_window
        ArraysCache.update_window = _update_window


@contextlib.contextmanager
def capture():
    """Record mid-row states while a T-row forward is built (inside verify.rows(T))."""
    if "uw" not in _ORIG:
        raise RuntimeError("fastq4.mtp.install() first")
    if _CAP["cur"] is not None:
        raise RuntimeError("nested capture")
    cap = Capture()
    _CAP["cur"] = cap
    gdn._state["mid"] = []
    verify.AFTER_ROW["fn"] = cap._after_row
    f0 = gdn._state["fallbacks"]
    try:
        yield cap
    finally:
        for leaf, cs, st in gdn._state["mid"]:
            cap.gdn[id(leaf)] = (leaf, cs, st)
        gdn._state["mid"] = None
        verify.AFTER_ROW["fn"] = None
        _CAP["cur"] = None
        cap.gdn_fallbacks = gdn._state["fallbacks"] - f0
