"""offload2's decode-start warm window across a conversation's requests (ELASTIC.md section 6). Speed only.

offload2's `_decode_start` (frozen) sets the pool to the LRU of the last min(d0, WARM) positions of this run's prefill
and drops every other resident. In a conversation a request often prefills only the new message (a tool result of
50 tokens, or no token at all past the cached reply), so the pool would hold only what those few positions routed.
This module keeps, per session, the routed ids of the conversation's last WARM positions (prefill and decode) and
puts the part this prefill lacks in front of it before the original decode start runs.

The pool's contents never change the output (a miss is read before its expert runs), so this is exact by
construction; the tokens are checked anyway by the session tests.
"""
import numpy as np

from . import offload2

NL, K8, WARM = 40, 8, offload2.WARM
STATS = {"runs": 0, "added": 0, "decode_rows": 0, "decode_short": 0}
_orig = None


def install():
    """Wrap Offload2._decode_start (idempotent). An instance's `warm_hist` ((n, 40, 8) routed ids, oldest first, or
    None) is put in front of its prefill rows when that prefill has fewer than WARM positions."""
    global _orig
    if _orig is not None:
        return
    _orig = offload2.Offload2._decode_start

    def _decode_start(self):
        h = getattr(self, "warm_hist", None)
        d0 = int(self._ppos[0])
        add = 0
        if h is not None and len(h) and d0 < WARM:
            add = min(len(h), WARM - d0)
            part = np.asarray(h[-add:], np.int64)
            for l in range(NL):
                self._prows[l].insert(0, part[:, l, :])
            self._ppos += add
        self.warm_hist = None
        _orig(self)
        STATS["runs"] += 1
        STATS["added"] += add
        self.run_info["hist_added"] = add

    offload2.Offload2._decode_start = _decode_start


class Ring:
    """The routed ids of a conversation's last WARM positions: rows (n, 40, 8) for positions end - n .. end - 1."""

    def __init__(self):
        self.rows = np.zeros((0, NL, K8), np.uint8)
        self.end = 0

    def clear(self):
        self.__init__()

    def upto(self, p):
        """Rows of the positions before p (a restore at p drops the rest)."""
        if p < self.end:
            cut = self.end - p
            self.rows = self.rows[:max(len(self.rows) - cut, 0)]
            self.end = p
        return self.rows

    def after_run(self, off, fed):
        """After a run of `off` that left `fed` positions in the cache: the decode start's window (the positions
        before the run's first one-token pass, history included) and the run's decode routing. The one-token passes
        are the run's last positions (the prompt's last token may be one of them); the gate log keeps the first
        rlog_gates gates."""
        w = getattr(off, "warm_ids", None)
        gates = int(off.fb_np[2]) - (off.K0 - 1)
        n_all = gates // NL
        dec = off.routing()
        n = len(dec) // NL
        dec = dec[:n * NL].reshape(n, NL, K8).astype(np.uint8)
        STATS["decode_rows"] += n
        if n < n_all:
            STATS["decode_short"] += 1
        if w is None or gates % NL:
            self.clear()
            return
        a = fed - n_all                         # the first one-token pass's position
        rows = np.concatenate([np.asarray(w, np.uint8), dec], 0)
        self.rows = rows[-WARM:]
        self.end = a + n
