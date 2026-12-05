"""Multi-conversation prompt cache with checkpoints, LRU eviction and a disk tier.

A *slot* is one live prefill cache (the mlx-vlm CacheList per layer visit) that represents
a token sequence `ids`: the prompt of the last request that used it. Global-visit KV is
quantized (QSinkCache) and append-only, so any prefix of a slot is still present in its
buffers; the only state that can't be rewound is the 1024-token sliding window and the
short-conv windows. A *checkpoint* saves exactly that small state (about 170 MB) at a
message boundary, which makes every earlier boundary a valid resume point:

  * root  - start of the last system message before the first user turn (system prompt +
            tool declarations). Shared by every session of the same harness; persisted
            to disk so it survives restarts.
  * tail  - start of the last message in the prompt (one per slot). Lets a retried or
            edited last turn resume without re-reading the conversation.
  * live  - the end of the slot's last prompt (no checkpoint needed): the normal
            "next turn extends the previous prompt" case.
  * prev, pred - kept while the server prefills its own reply ahead of the next request
            (Worker._predict, keep_turn): the tail before it, and the end of the prompt it
            extends. A next request that edits the last message, or re-sends the reply
            differently, resumes there at today's cost; one that matches resumes live.
  * near  - a little before the system prompt's last checkpoint (NEAR_GRID), for prompts that
            differ only near the end of a long system prompt. Memory only.

A request resumes from the longest of these that is a prefix of its tokens. Resuming
from a point inside another conversation either rewinds that slot in place (the request
continues the same conversation: a retry or an edit near its end) or forks a new slot
by copying the prefix's KV rows (e.g. a new session that shares the system prompt), so
side requests and new sessions never destroy the main conversation.

Eviction: the memory budget covers all slots and checkpoints, including the active one. It is
--cache-gb, lowered when needed so that weights + cache + one prefill chunk's working memory stay
inside the GPU's recommended working set minus a reserve for other apps and MLX's buffer pool:
past the working set, macOS pages GPU memory and prefill slows by 25-60% (measured: two ~50k
conversations held, 25.2 GiB active against a 24.96 GiB limit), and close to it the GPU runs out
of memory (a 71k-token prefill with 21.1 GiB active before the chunk, 2026-12-01).
Whole conversations are evicted least-recently-used first; their root survives on disk.
Disk roots are evicted least-recently-used against their own budget.

Failure: if a prefill fails part-way (GPU out of memory), the slot's live state is unusable but
its checkpoints are not. rollback() makes the newest checkpoint whose global KV rows are intact
(checked against a fingerprint taken with the checkpoint) the slot's resume point.
"""
import hashlib
import json
import os
import time

import mlx.core as mx
import numpy as np

from mlx_vlm.models.cache import ArraysCache, AttentionSinkKVCache

from .prefill_attn import QSinkCache, kv_cap, make_cache

PREFILL_HEADROOM = float(os.environ.get("INK_PREFILL_HEADROOM_GB", 3.75)) * 2**30  # chunk peak + margin
# Kept free below the GPU's recommended working set for other apps' GPU memory (~0.2-1 GiB:
# WindowServer, terminal, editor) and MLX's buffer pool, which active memory doesn't count.
GPU_RESERVE = float(os.environ.get("INK_GPU_RESERVE_GB", 1.0)) * 2**30
FORK_NEAR_END = 4096   # resume point within this many tokens of a slot's end -> same conversation
# A harness may vary only the end of a long system prompt: Claude Code's auto-mode classifier has three
# output formats, which differ ~220 tokens before the cache_control breakpoint at the end of its
# ~34k-token prompt. Without a resume point before that, switching format re-reads the whole prompt
# (~65 s cold, past the classifier's 60 s timeout: a denied action). One more checkpoint, on this grid
# and at least NEAR_GAP below the system prompt's last one, bounds that to < NEAR_GRID + NEAR_GAP
# tokens. It costs one Snap (~170 MB, sliding windows) per system prompt: memory only, and dropped
# before any conversation under memory pressure.
NEAR_GRID, NEAR_GAP = 4096, 512
MIN_DISK_ROOT = 2048   # roots shorter than this aren't worth a file


def _copy(x):
    return None if x is None else (x + 0).astype(x.dtype)


def _nbytes(xs):
    return sum(x.nbytes for x in xs if x is not None)


def _sha(ids):
    return hashlib.sha1(np.asarray(ids, np.int32).tobytes()).hexdigest()


def _lcp(a, b):
    n = min(len(a), len(b))
    if n == 0:
        return 0
    x, y = np.asarray(a[:n], np.int32), np.asarray(b[:n], np.int32)
    d = np.flatnonzero(x != y)
    return int(d[0]) if d.size else n


class Snap:
    """Sliding-window K/V + conv windows of every visit at token position `pos`."""

    def __init__(self, pos, kind, sliding, conv):
        self.pos, self.kind = pos, kind
        self.sliding = sliding  # per visit: (k, v) or None for global visits
        self.conv = conv        # per visit: list of 4 arrays/None
        self.nbytes = sum(_nbytes(s) for s in sliding if s) + sum(_nbytes(c) for c in conv)
        self.persisted = False
        self.fp = None  # fingerprint of the global KV rows [0, pos) (PrefixStore._fingerprint)
        self.logits = None  # "pred": the last prompt token's logits, so an identical retry needs no prefill

    def arrays(self):
        return ([x for s in self.sliding if s for x in s] + [x for cv in self.conv for x in cv if x is not None]
                + [x for x in (self.fp,) if x is not None])


class Slot:
    def __init__(self, cache):
        self.cache, self.ids, self.snaps = cache, [], []
        self.last_used = time.monotonic()
        self.dirty = False  # live state isn't at ids (failed prefill): resume from a checkpoint only
        self.predicted = None  # len(ids) when the live end was prefilled ahead (Worker._predict)
        # the last prompt token's logits while the live state is at the end of ids (set by the
        # server after a prefill): a re-send of exactly ids (a client retry) then needs no prefill
        self.logits = None

    def kv_bytes(self):
        n = 0
        for c in self.cache:
            kv = c[0]
            n += _nbytes(kv.state) if isinstance(kv, QSinkCache) else _nbytes([kv.keys, kv.values])
            n += _nbytes(c[1].cache)
        return n

    def nbytes(self):
        return self.kv_bytes() + sum(s.nbytes for s in self.snaps)


class PrefixStore:
    def __init__(self, lm, vb, mem_gb=5.0, disk_dir=None, disk_gb=8.0, model_id="", max_slots=8,
                 log=print):
        self.lm, self.vb = lm, vb
        self.enabled = vb < 16  # checkpoints/forks need the append-only quantized global cache
        self.budget = int(mem_gb * 2**30)
        try:
            info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
            self.gpu_limit = int(info["max_recommended_working_set_size"])
        except Exception:
            self.gpu_limit = 0
        if self.gpu_limit:
            self.gpu_limit = max(0, int(self.gpu_limit - GPU_RESERVE))
        self.max_slots = max_slots if self.enabled else 1
        self.slots = []
        self.disk_dir, self.disk_budget = disk_dir, int(disk_gb * 2**30)
        self.model_id = model_id
        self.window = lm.config.sliding_window_size if hasattr(lm, "config") else 1024
        self.glob = [not lm.model.layers[i].self_attn.is_sliding for i in lm.model.layer_indices]
        self.pending = []  # roots to write to disk once the request is done
        self.log = log
        self.end_msg = self.user_msg = None
        self.disk = {}  # file -> {"pos", "sha", "bytes"}
        if self.enabled and disk_dir:
            os.makedirs(disk_dir, exist_ok=True)
            for f in os.listdir(disk_dir):
                if f.endswith(".json"):
                    try:
                        meta = json.load(open(os.path.join(disk_dir, f)))
                    except (OSError, ValueError):
                        continue
                    data = os.path.join(disk_dir, f[:-5] + ".safetensors")
                    if (meta.get("vb") == vb and meta.get("model") == model_id and os.path.exists(data)):
                        meta["atime"] = os.path.getmtime(data)
                        self.disk[data] = meta

    def set_tokens(self, end_msg, user_msg):
        self.end_msg, self.user_msg = end_msg, user_msg

    # ------------------------------------------------------------ checkpoints
    def marks(self, ids, start, hints=()):
        """Checkpoint positions (pos -> kind) to take while prefilling ids[start:]. hints: extra
        stable-prefix positions from the client (Anthropic cache_control), kept like the root."""
        if not self.enabled or self.end_msg is None:
            return {}
        a = np.asarray(ids, np.int32)
        bounds = (np.flatnonzero(a == self.end_msg) + 1).tolist()
        users = np.flatnonzero(a == self.user_msg)
        first_user = int(users[0]) if users.size else len(ids)
        sysb = [b for b in bounds if b <= first_user]
        out = {}
        if sysb:
            root = sysb[-2] if len(sysb) >= 2 else sysb[-1]
            if start < root < len(ids):
                out[root] = "root"
        inner = [b for b in bounds if b < len(ids)]
        if inner and start < inner[-1] and inner[-1] not in out:
            out[inner[-1]] = "tail"
        for h in hints:
            if start < h < len(ids) and h <= first_user:
                out[h] = "root"
        roots = [p for p, k in out.items() if k == "root"]
        if roots:
            near = (max(roots) - NEAR_GAP) // NEAR_GRID * NEAR_GRID
            if start < near and near not in out:
                out[near] = "near"
        return out

    def keep_turn(self, slot, pos, logits):
        """Before prefilling ahead from the live end `pos` (the end of the last prompt, whose last token's
        logits are `logits`): the tail becomes "prev" and a "pred" checkpoint marks `pos`, replacing those
        of an earlier turn. The prefill's own tail then lands inside the predicted part, and neither
        resume point is lost: an edited last message resumes at "prev", an identical retry at "pred".
        Without a tail (this prompt was a retry, or an edit that resumed at "prev"), "prev" stays."""
        tails = [s for s in slot.snaps if s.kind == "tail"]
        slot.snaps = [s for s in slot.snaps if s.kind != "pred" and (s.kind != "prev" or not tails)]
        for s in tails:
            s.kind = "prev"
        snap = self.checkpoint(slot, pos, "pred")
        if logits is not None:
            snap.logits = logits
            snap.nbytes += _nbytes(logits)

    def checkpoint(self, slot, pos, kind):
        sliding, conv = [], []
        for c, g in zip(slot.cache, self.glob):
            kv = c[0]
            assert kv.offset == pos
            sliding.append(None if g else tuple(_copy(x) for x in kv.state))
            conv.append([_copy(x) for x in c[1].cache])
        snap = Snap(pos, kind, sliding, conv)
        snap.fp = self._fingerprint(slot.cache, pos)
        mx.eval(snap.arrays())
        self.add(slot, snap)
        return snap

    @staticmethod
    def split(slot, row):
        """Before a chunk: have it record every visit's conv windows as of its row `row`
        (prefill_ops.capture), for a capture() after it."""
        for c in slot.cache:
            c[1].split, c[1].split_states = row, [None] * len(c[1].cache)

    def capture(self, slot, pos, kind, end):
        """The checkpoint at `pos`, taken after the chunk that contains it (it ran to `end`, after a
        split(slot, pos - chunk start)): saves the extra pass a chunk ending at `pos` would cost.
        The sliding windows are still in the buffers (AttentionSinkKVCache keeps the whole previous
        window when it grows), the conv windows were recorded during the chunk. Returns the Snap,
        lazy: evaluate snap.arrays() with the chunk, then add() it (a resume point only once its
        arrays exist: rollback after a failed chunk must not find it). None if a window is missing.
        The caller unsplit()s the slot either way."""
        sliding, conv = [], []
        for v, (c, g) in enumerate(zip(slot.cache, self.glob)):
            kv, cv = c[0], c[1]
            if g:
                sliding.append(None)
            else:
                stop, n = kv._end - (end - pos), min(pos, kv.max_size)
                assert kv.offset == end and stop - n >= 0, (kv.offset, end, stop, n)
                sliding.append(tuple(_copy(x[..., stop - n:stop, :]) for x in (kv.keys, kv.values)))
            ss = cv.split_states
            missing = [i for i, (a, b) in enumerate(zip(ss, cv.cache)) if (a is None) != (b is None)]
            if missing:  # a conv path that bypasses _update_conv_cache (stock bf16, <= 8 rows, INK_PF_OPS=0)
                self.log(f"[cache] no checkpoint at {pos}: visit {v} conv windows {missing} not recorded")
                return None
            conv.append(list(ss))
        snap = Snap(pos, kind, sliding, conv)
        snap.fp = self._fingerprint(slot.cache, pos)
        return snap

    @staticmethod
    def unsplit(slot):
        for c in slot.cache:
            for a in ("split", "split_states"):
                if hasattr(c[1], a):
                    delattr(c[1], a)

    def add(self, slot, snap):
        pos, kind = snap.pos, snap.kind
        if kind == "tail":
            slot.snaps = [s for s in slot.snaps if s.kind != "tail"]
        slot.snaps = [s for s in slot.snaps if s.pos != pos] + [snap]
        slot.snaps.sort(key=lambda s: s.pos)
        if kind == "root" and self.disk_dir and pos >= MIN_DISK_ROOT and self.budget > 0:
            self.pending.append((slot, snap, list(slot.ids_prefill[:pos])))

    def _restore(self, cache, snap):
        for c, g, s, cv in zip(cache, self.glob, snap.sliding, snap.conv):
            if not g:
                kv = AttentionSinkKVCache(self.window)
                kv.keys, kv.values = s  # next append takes the grow path: snapshot isn't mutated
                kv._end = kv._written = s[0].shape[2]
                kv.offset = snap.pos
                conv = ArraysCache(len(cv))
                conv.cache = list(cv)
                c.caches = (kv, conv)
            else:
                c[0].offset = snap.pos
                conv = ArraysCache(len(cv))
                conv.cache = list(cv)
                c.caches = (c[0], conv)

    def _fingerprint(self, cache, pos):
        """Per-head sums (wrapping uint32) of every global visit's KV rows [0, pos): a cheap check
        (one read of the rows, a few ms at 70k) that a slot's buffers still hold what a checkpoint
        saw. A failed GPU command can leave a whole buffer unwritten, not just the new rows."""
        parts = []
        for c, g in zip(cache, self.glob):
            if g:
                q = c[0]
                if q.kq is None or q.cap < pos:
                    return None
                for x in (q.kq, q.vq, q.ks, q.vs):
                    x = x[:, :pos]
                    if x.dtype != mx.uint8:
                        x = x.view(mx.uint32)
                    parts.append(mx.sum(x, axis=tuple(range(1, x.ndim))))
        return mx.concatenate(parts) if parts else mx.zeros((0,), mx.uint32)

    def rollback(self, slot):
        """A prefill into `slot` failed part-way: its live state is somewhere past slot.ids and
        may be half-written. Make its newest checkpoint with intact global KV rows the resume
        point (the next request restores it, as a rewind), or drop the slot if none is intact.
        Returns that position, or None if the slot was dropped."""
        if slot not in self.slots:
            return None
        for sn in sorted(slot.snaps, key=lambda s: -s.pos):
            try:
                fp = self._fingerprint(slot.cache, sn.pos) if sn.fp is not None else None
                ok = fp is not None and mx.array_equal(fp, sn.fp).item()
            except Exception:  # noqa: BLE001  (still out of memory: give up on this slot)
                ok = False
            if ok:
                slot.ids = list(slot.ids_prefill[:sn.pos])
                slot.snaps = [s for s in slot.snaps if s.pos <= sn.pos]
                slot.dirty, slot.logits, slot.predicted = True, None, None
                self._prune_pending()
                return sn.pos
        self.drop(slot)
        return None

    # ------------------------------------------------------------ memory
    def used(self):
        snaps = {id(sn): sn.nbytes for s in self.slots for sn in s.snaps}  # forks share snapshots
        return sum(s.kv_bytes() for s in self.slots) + sum(snaps.values())

    def mem_budget(self):
        """--cache-gb, capped by what the GPU working set (less GPU_RESERVE) leaves after everything
        that isn't cache (weights, engine buffers) and one prefill chunk's peak."""
        if not self.gpu_limit:
            return self.budget
        other = mx.get_active_memory() - self.used()
        return max(0, min(self.budget, int(self.gpu_limit - other - PREFILL_HEADROOM)))

    def _evict_for(self, need, keep, adding=True):
        """Evict LRU slots (never `keep`) until `need` more bytes fit; make room for a new slot if adding."""
        budget = self.mem_budget()
        while self.slots and (self.used() + need > budget or (adding and len(self.slots) >= self.max_slots)):
            victims = [s for s in self.slots if s is not keep]
            if not victims:
                break
            extra = ("prev", "pred", "near")
            spare = [s for s in victims if any(sn.kind in extra for sn in s.snaps)]
            if spare and self.used() + need > budget:
                # a reply prefilled ahead keeps two extra checkpoints (keep_turn), a long system prompt one
                # (NEAR_GRID): drop those before a slot
                for s in spare:
                    s.snaps = [sn for sn in s.snaps if sn.kind not in extra]
                continue
            v = min(victims, key=lambda s: s.last_used)
            self.log(f"[cache] evict conversation slot ({len(v.ids)} tokens, {v.nbytes() / 2**30:.2f} GiB)")
            self._flush_pending(only=v)
            self.slots.remove(v)
        mx.clear_cache()

    @staticmethod
    def _global_row_bytes(vb):
        return 8 * (128 + 128 * vb // 8 + 4 + 16)

    def _need_bytes(self, need):
        return sum(self.glob) * self._global_row_bytes(self.vb) * kv_cap(need) + 450 * 2**20  # + sliding live state

    # ------------------------------------------------------------ lookup
    def acquire(self, ids, need):
        """Return (slot, start): slot.cache holds the state after ids[:start]; room for `need` tokens.
        start == len(ids) only for a live slot at exactly ids or a "pred" checkpoint there; slot.logits
        are then the last token's."""
        best = (0, None, None)  # (pos, slot, snap | "live")
        if self.budget <= 0:  # reuse disabled (baseline / debugging)
            self.slots = []
            mx.clear_cache()
        for s in self.slots:
            l = _lcp(ids, s.ids)
            if (s.ids and not s.dirty and l == len(s.ids) and (l < len(ids) or s.logits is not None)
                    and l > best[0]):
                best = (l, s, "live")
            for sn in s.snaps:
                if sn.pos <= l and (sn.pos < len(ids) or sn.logits is not None) and sn.pos > best[0]:
                    best = (sn.pos, s, sn)
        pos, slot, how = best
        disk = self._disk_match(ids) if self.enabled and self.budget > 0 else None
        if disk and disk[1]["pos"] > pos:
            return self._from_disk(ids, need, *disk)
        if slot is None:
            self._evict_for(self._need_bytes(need), None)
            slot = Slot(make_cache(self.lm, self.vb))
            self.slots.append(slot)
            how = "new"
        elif how == "live":
            if slot.predicted is not None and pos == slot.predicted:
                slot.snaps = [s for s in slot.snaps if s.kind not in ("prev", "pred")]
            self._evict_for(max(0, self._need_bytes(need) - slot.kv_bytes()), slot, adding=False)
        elif len(slot.ids) - pos <= FORK_NEAR_END or not self._can_fork(slot, pos, need):
            how = "rewind"
            self._restore(slot.cache, best[2])
            slot.dirty = False
            slot.snaps = [s for s in slot.snaps if s.pos <= pos]
            self._evict_for(max(0, self._need_bytes(need) - slot.kv_bytes()), slot, adding=False)
        else:
            how = "fork"
            slot = self._fork(slot, best[2], need)
        if not (how == "live" and pos == len(ids)):
            slot.logits = best[2].logits if pos == len(ids) else None
        slot.ids = list(ids[:pos])
        slot.ids_prefill = ids
        slot.last_used = time.monotonic()
        if self.enabled:
            for c, g in zip(slot.cache, self.glob):
                if g:
                    c[0].reserve(need)
            # a live or rewound slot may hold more than the pre-reserve check counted: re-check now
            self._evict_for(0, slot, adding=False)
        self.log(f"[cache] {how}: resume at {pos}/{len(ids)} tokens | {len(self.slots)} slots, "
                 f"{self.used() / 2**30:.2f} of {self.mem_budget() / 2**30:.2f} GiB")
        return slot, pos

    def _can_fork(self, src, pos, need):
        # every other slot may be evicted, so a fork fits iff it fits next to its source
        return src.nbytes() + self._need_bytes(need) <= self.mem_budget()

    def _fork(self, src, snap, need):
        self._evict_for(self._need_bytes(need), src)
        cache = make_cache(self.lm, self.vb)
        for c, sc, g in zip(cache, src.cache, self.glob):
            if g:
                q, sq = c[0], sc[0]
                q.reserve(need)
                for name in ("kq", "vq", "ks", "vs"):
                    getattr(q, name)[:, :snap.pos] = getattr(sq, name)[:, :snap.pos]
                q.offset = snap.pos
        self._restore(cache, snap)
        mx.eval([c[0].state for c, g in zip(cache, self.glob) if g])
        slot = Slot(cache)
        slot.snaps = [s for s in src.snaps if s.pos <= snap.pos]  # shared, read-only
        self.slots.append(slot)
        return slot

    def drop(self, slot):
        if slot in self.slots:
            self.slots.remove(slot)
        self._prune_pending()  # a queued disk write would otherwise keep the slot's memory alive
        mx.clear_cache()

    def commit(self, slot, ids):
        slot.ids = list(ids)
        slot.last_used = time.monotonic()
        slot.predicted = None

    # ------------------------------------------------------------ disk tier
    def _disk_match(self, ids):
        by_pos = {}
        for f, m in self.disk.items():
            if m["pos"] < len(ids):
                by_pos.setdefault(m["pos"], []).append((f, m))
        for p in sorted(by_pos, reverse=True):
            h = _sha(ids[:p])
            for f, m in by_pos[p]:
                if m["sha"] == h:
                    return f, m
        return None

    def _from_disk(self, ids, need, path, meta):
        pos = meta["pos"]
        self._evict_for(self._need_bytes(need), None)
        arrs = mx.load(path)
        cache = make_cache(self.lm, self.vb)
        sliding, conv = [], []
        for v, (c, g) in enumerate(zip(cache, self.glob)):
            if g:
                q = c[0]
                q.reserve(need)
                for name in ("kq", "vq", "ks", "vs"):
                    getattr(q, name)[:, :pos] = arrs[f"g{v}.{name}"]
                q.offset = pos
                sliding.append(None)
            else:
                sliding.append((arrs[f"s{v}.k"], arrs[f"s{v}.v"]))
            conv.append([arrs.get(f"c{v}.{j}") for j in range(meta["nconv"])])
        snap = Snap(pos, "root", sliding, conv)
        snap.persisted = True
        self._restore(cache, snap)
        snap.fp = self._fingerprint(cache, pos)
        mx.eval([c[0].state for c, g in zip(cache, self.glob) if g] + [x for x in (snap.fp,) if x is not None])
        slot = Slot(cache)
        slot.snaps = [snap]
        slot.ids, slot.ids_prefill = list(ids[:pos]), ids
        self.slots.append(slot)
        os.utime(path)
        meta["atime"] = time.time()
        self.log(f"[cache] disk root: resume at {pos}/{len(ids)} tokens | {len(self.slots)} slots, "
                 f"{self.used() / 2**30:.2f} of {self.mem_budget() / 2**30:.2f} GiB")
        return slot, pos

    def _prune_pending(self):
        self.pending = [(sl, sn, ids) for sl, sn, ids in self.pending if sl in self.slots and sn in sl.snaps]

    def _flush_pending(self, only=None):
        keep = []
        for slot, snap, ids in self.pending:
            if only is not None and slot is not only:
                keep.append((slot, snap, ids))
                continue
            if snap.persisted or slot not in self.slots or snap not in slot.snaps:
                continue  # gone, or the slot was rewound below it (rows may be overwritten)
            try:
                self._write_root(slot, snap, ids)
            except OSError as e:
                self.log(f"[cache] disk write failed: {e}")
        self.pending = keep

    def flush(self):
        """Called after each request: write new roots to disk, enforce the disk budget."""
        self._flush_pending()

    def _write_root(self, slot, snap, ids):
        h = _sha(ids)
        if any(m["sha"] == h for m in self.disk.values()):
            snap.persisted = True
            return
        pos = snap.pos
        arrs = {}
        for v, (c, g) in enumerate(zip(slot.cache, self.glob)):
            if g:
                for name in ("kq", "vq", "ks", "vs"):
                    arrs[f"g{v}.{name}"] = getattr(c[0], name)[:, :pos]
            else:
                arrs[f"s{v}.k"], arrs[f"s{v}.v"] = snap.sliding[v]
            for j, x in enumerate(snap.conv[v]):
                if x is not None:
                    arrs[f"c{v}.{j}"] = x
        base = os.path.join(self.disk_dir, f"{h[:16]}-{pos}")
        mx.save_safetensors(base + ".safetensors", arrs)
        meta = {"pos": pos, "sha": h, "vb": self.vb, "model": self.model_id,
                "nconv": len(snap.conv[0]), "bytes": os.path.getsize(base + ".safetensors"), "atime": time.time()}
        with open(base + ".json", "w") as f:
            json.dump(meta, f)
        self.disk[base + ".safetensors"] = meta
        snap.persisted = True
        self.log(f"[cache] saved system-prompt checkpoint ({pos} tokens, {meta['bytes'] / 2**20:.0f} MiB) to disk")
        while sum(m["bytes"] for m in self.disk.values()) > self.disk_budget and len(self.disk) > 1:
            f = min(self.disk, key=lambda k: self.disk[k]["atime"])
            for p in (f, f[: -len(".safetensors")] + ".json"):
                try:
                    os.remove(p)
                except OSError:
                    pass
            del self.disk[f]
