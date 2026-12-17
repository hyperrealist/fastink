"""Elastic expert residency (research/ELASTIC.md sections 2, 4, 5): the gear and the pool size, per request.

Gears: R (every expert resident, the MTP head) while the request fits; then O(C), offload2 with C pool records on the
grid C_k = 512 k - 128 (k = 1..20; k = 10 is share 0.5), C shrinking as the conversation's K/V grows. Decisions are
made between requests only, from the memory the request will add and the system's available memory now:

    added = (C' - C) * REC + grow_rows * KV_ROW + transient  <=  available - reserve

- available: free + inactive + speculative + purgeable pages (fastq4/memstat.system(); the benches' start-gate
  definition), read before the request, so other programs' growth lowers C and their exit can raise it;
- grow_rows: K/V rows the serving slot's buffers grow by (kvprealloc's capacity for prompt + reply room, minus what the
  buffers hold). A fresh request's buffers are the session's own size; a continued conversation's are grown here, to
  the next multiple of ROUND rows (at most the worker's max_ctx + 64), so its buffers are copied once per ROUND tokens
  instead of on most turns;
- transient: `transient(N, prefill_rows)`: a prefill chunk's transient at depth N (PF_TRANSIENT + PF_SLOPE per 100k
  tokens) when the request prefills at least PF_ROWS tokens, else DEC_TRANSIENT; plus one layer's old K/V buffer while
  session.reserve grows the layers one at a time; plus FIRST_PREFILL at the process's first request (what its first
  prefill keeps for the process's life), and when the process started in O, the part of O_FIXED its first prefill
  allocates (O_FIXED - O_INSTALL);
- reserve: what stays available for the rest of the system (RESERVE).

In R the request runs when every expert, the head and the growth fit with the reserve to spare; otherwise R becomes
O at the largest C that fits (the head's bytes and the experts beyond C are freed; O_FIXED is offload2's own
staging, tables and the buffers its first prefill makes). R to O happens in place (offload2.install frees the resident experts before it allocates the pool; the caches stay).
A smaller C is a resize (offload2.resize: free, then allocate, empty table; the next prefill's keep and the decode
start's warm read refill it, with warmhist's window). A larger C only at a fresh request (a new conversation), and only
by at least GROW_STEPS steps. O to R needs a restart in v1.

When even C_MIN does not fit, the other slots' caches are dropped first; then the request is refused (ContextFull)
rather than letting the system swap.

Every gear and C computes the same tokens (offload2 is exact at every C; residency changes speed only); E1 checks the
crossings.
"""
import gc
import os
import sys
import time

import mlx.core as mx

from fastq4 import memstat

NL, NE, K8 = 40, 256, 8
REC = 1_769_472
HEAD_BYTES = 487 * 2**20       # models/qwen4-mtp, resident in R only
KV_ROW = 20_480 + 640 + 8       # bytes per token: 10 QSA layers' K and V, indexer block keys, idxdrop's host excess
LAYER_ROW = 2_048               # one QSA layer's K and V per token (the reserve() transient)
STEP_REC = 512                  # records per step (0.05 of share)
K_MAX = NL * NE // STEP_REC     # 20

GiB = 2**30
RESERVE = int(float(os.environ.get("Q4_RESERVE_GB", "1.5")) * GiB)
# Calibrated 2026-12-16 (bench/2026-12-16-rel-plancal): rel-e2 Amendment 2 (512k, one run) and rel-e1's main run
# (9 turns, 8k-257k). Was: PF_TRANSIENT 1.3 flat, DEC_TRANSIENT 0.3, PF_ROWS 4096, O_FIXED 0.25, no FIRST_PREFILL.
PF_TRANSIENT = int(float(os.environ.get("Q4_PF_TRANSIENT_GB", "1.25")) * GiB)   # a full chunk's transient at depth 0
PF_SLOPE = int(float(os.environ.get("Q4_PF_SLOPE_GB", "0.07")) * GiB)           # more per 100k tokens of depth
DEC_TRANSIENT = int(0.5 * GiB)  # decode and short prefills (a restore turn's 128 rows at 257k: 0.49 over plan's 0)
PF_ROWS = 256                   # prefills from this many rows are charged a full chunk (a 2,048-row restore turn
                                # at 131k used 1.16 GiB, against 0.3 charged when the threshold was 4,096)
START_N = 32_768                # start_gear: the first request it leaves room for
FIRST_PREFILL = int(0.45 * GiB) # kept for the process's life by its first prefill (rel-e1 t0 in R: +0.40 GiB)
ROUND = 32_768
C_MIN_K = int(os.environ.get("Q4_CMIN_K", "6"))       # share 0.3
GROW_STEPS = 2
O_FIXED = int(float(os.environ.get("Q4_O_FIXED_GB", "0.80")) * GiB)   # staging + tables 0.28 at install, off.F and
# the rest at the first prefill in O (rel-e1 t2's switch: +0.53; rel-e2 cold start in O: +0.63 with FIRST_PREFILL's part)
O_INSTALL = int(0.28 * GiB)     # the part of O_FIXED install allocates (staging 0.24 + tables 0.04, rel-e2 Amendment 2)

STATS = {"plans": 0, "to_offload": 0, "resizes": 0, "grows": 0, "drops": 0, "refused": 0, "head_held": 0,
         "purged": 0}
PURGE = True    # to_offload drops module-keyed cache entries of modules outside the model (rel-e1 Amendment 4)
# the engine's weight caches keyed by id(module) whose entries hold the module itself: (module name, attribute)
MODULE_CACHES = (("fastq4.moe", "_gcache"), ("fastq4.moe", "_wcache"), ("fastq4.fused", "_wcache"),
                 ("fastq4.gdn", "_wcache"))


def purge_foreign(model, keep=None):
    """Drop the entries of MODULE_CACHES whose module is not part of `model`; returns {cache: entries dropped}.

    rel-e1 Amendment 4: moe._gate_w caches (block, gate weight) for every MoE block it routes, the MTP head's block
    included, and offload2.install clears moe._wcache but not _gcache, so the head's block with its 256 experts
    outlived the head. Entries of the model's own modules stay (no recompute). Only modules already imported are
    touched."""
    keep = {id(m) for _, m in model.named_modules()} if keep is None else keep
    out = {}
    for mod, attr in MODULE_CACHES:
        c = getattr(sys.modules.get(mod), attr, None)
        if not isinstance(c, dict):
            continue
        ks = [k for k in c if k not in keep]
        for k in ks:
            del c[k]
        out[f"{mod.split('.')[-1]}.{attr}"] = len(ks)
    return out


class ContextFull(RuntimeError):
    """The request does not fit in memory at the smallest pool. The message follows the Anthropic API's wording
    ("prompt is too long: N tokens > M maximum"), which agent clients answer by compacting the conversation."""
    http_status = 400
    error_type = "invalid_request_error"


def C_of(k):
    return STEP_REC * int(k) - 128


def k_of(C):
    return (int(C) + 128) // STEP_REC


def kv_rows(session):
    """Rows the session's attention K/V buffers hold now (0 without a cache)."""
    from mlx_vlm.models.qwen4_exp import language as LANG
    from fastq4 import verify
    if session.cache is None:
        return 0
    r = [int(c.keys.shape[2]) for c in verify.leaves(session.cache)
         if type(c) is LANG.QSAKVCache and c.keys is not None]
    return max(r) if r else 0


def plan_rows(N, room, rounded):
    """Rows to ask session.reserve / kvprealloc.plan for: the session's own N + room + 64, or (a continued
    conversation) that rounded up to ROUND."""
    r = int(N) + int(room) + 64
    return (r + ROUND - 1) // ROUND * ROUND if rounded else r


def transient(N, prefill_rows):
    """Bytes a request needs above its arrays while it runs: a prefill of at least PF_ROWS rows is charged a full
    chunk's transient at depth N (it grows with depth: attention and indexer scratch); decode and shorter prefills
    DEC_TRANSIENT (rel-e2 at 522k: decode's MLX peak 0.22 GB over active)."""
    if prefill_rows >= PF_ROWS:
        return PF_TRANSIENT + PF_SLOPE * int(N) // 100_000
    return DEC_TRANSIENT


def cap_rows(rows):
    """The buffer rows kvprealloc allocates for a plan of `rows` (its margin and step; no stale PLAN)."""
    from fastq4 import kvprealloc
    c = int(rows) + kvprealloc.MARGIN
    return (c + kvprealloc.STEP - 1) // kvprealloc.STEP * kvprealloc.STEP


def fit_k(avail, k_now, grow_bytes, transient, reserve=RESERVE):
    """(fits_R, k): whether R stays (only when k_now is R: K_MAX + 1), and the largest k whose pool C_k fits, possibly
    < 1. In R the memory that can become pool is every expert, the head, less offload2's own O_FIXED."""
    room = avail - reserve - grow_bytes - transient
    if k_now > K_MAX:
        if room >= 0:
            return True, k_now
        free_b = NL * NE * REC + HEAD_BYTES - O_FIXED + room
    else:
        free_b = C_of(k_now) * REC + room
    c = free_b // REC                       # C_k * REC <= free_b
    return False, int((c + 128) // STEP_REC)


class Elastic:
    """Owned by the server's worker; `before(slot, ids, room, path)` runs before each request on the worker thread."""

    def __init__(self, worker, predictor, reserve=RESERVE, c_min_k=C_MIN_K, avail_fn=None):
        self.w = worker
        self.pr = predictor
        self.head_held = []        # to_offload: what still held the head or generator (empty = freed)
        self.purged = {}           # to_offload: purge_foreign's counts
        self.reserve = int(reserve)
        self.c_min_k = int(c_min_k)
        self.avail_fn = avail_fn or (lambda: memstat.system()["available"])
        self.events = []
        self.first = True          # FIRST_PREFILL is charged until the first request has run

    # -- state
    @property
    def off(self):
        return self.w.off

    def k_now(self):
        return K_MAX + 1 if self.off is None else k_of(self.off.C)

    # -- the decision
    def decide(self, slot, N, room, prefill_rows, fresh):
        """(gear 'R' or 'O', k, plan rows, detail). Pure: reads memory, changes nothing."""
        have = 0 if fresh else kv_rows(slot)
        rows = plan_rows(N, room, rounded=not fresh)
        mc = getattr(self.w, "max_ctx", None)
        if mc:      # the cache never passes max_ctx rows (the server caps prompt + reply), so neither does the rounding
            rows = min(rows, int(mc) + 64)
        cap = cap_rows(rows)
        grow = max(0, cap - have) if cap > have else 0
        tr = transient(N, prefill_rows) + (FIRST_PREFILL if self.first else 0)
        k0 = self.k_now()
        if self.first and k0 <= K_MAX:
            tr += O_FIXED - O_INSTALL           # started in O: the first prefill makes the rest of offload2's fixed set
        if grow and have:
            tr += have * LAYER_ROW              # one layer's old buffer while reserve() grows them one at a time
        avail = int(self.avail_fn())
        fits_r, k = fit_k(avail, k0, grow * KV_ROW, tr, self.reserve)
        d = dict(avail=avail, k_now=k0, rows=rows, cap=cap, have=have, grow=grow, transient=tr, k_fit=k)
        if fits_r:
            return "R", k0, rows, d
        if k0 > K_MAX or k < k0:
            return "O", min(k, K_MAX), rows, d
        if fresh and k >= k0 + GROW_STEPS:
            return "O", min(k, K_MAX), rows, d
        return "O", k0, rows, d

    def before(self, i, ids, room, path):
        """Apply the decision for slot i's request (ids, reply room, its planned path). May drop other slots, switch
        R to O, resize. Raises ContextFull when nothing fits."""
        STATS["plans"] += 1
        gc.collect()
        mx.clear_cache()                        # MLX's freed buffers back to the system before reading it
        slot = self.w.slots[i]
        N = len(ids)
        fresh = path == "fresh"
        if fresh and slot.cache is not None:
            slot.reset()                        # its memory is free before the decision (generate would drop it)
        p = 0 if fresh else slot.plan(ids)[1]
        gear, k, rows, d = self.decide(slot, N, room, N - p, fresh)
        dropped = []
        if gear == "O" and k < self.c_min_k:
            for j in sorted(range(len(self.w.slots)), key=lambda j: self.w.slot_used[j]):
                if j != i and self.w.slots[j].cache is not None:
                    self.w.slots[j].reset()
                    dropped.append(j)
                    STATS["drops"] += 1
                    gc.collect()
                    mx.clear_cache()
                    gear, k, rows, d = self.decide(slot, N, room, N - p, fresh)
                    if gear == "R" or k >= self.c_min_k:
                        break
        if gear == "O" and k < self.c_min_k:
            STATS["refused"] += 1
            over = -(-(C_of(self.c_min_k) - C_of(k)) * REC // KV_ROW)       # tokens past what fits now
            raise ContextFull(f"prompt is too long: {N} tokens > {max(N - over, 0)} maximum (with {room} tokens of "
                              f"reply room, at {d['avail'] / GiB:.2f} GiB available; the expert pool's minimum is "
                              f"share {(C_of(self.c_min_k) + 128) / (NL * NE):.2f})")
        ev = dict(t=time.time(), slot=i, N=N, path=path, gear=gear, k=k, dropped=dropped, **d)
        k0 = self.k_now()
        t0 = time.perf_counter()
        if gear == "O" and k0 > K_MAX:
            self.to_offload(C_of(k))
            ev["action"] = "to_offload"
        elif gear == "O" and k != k0:
            self.resize(C_of(k))
            ev["action"] = "shrink" if k < k0 else "grow"
        else:
            ev["action"] = None
        if not fresh and d["grow"]:
            from fastq4 import kvprealloc
            kvprealloc.plan(rows)               # this request's plan (not a stale one from another slot)
            ev["kv_grown_layers"] = slot.reserve(rows)
        ev["t_apply_s"] = round(time.perf_counter() - t0, 3)
        self.events.append(ev)
        self.first = False
        return ev

    # -- the mechanics
    def to_offload(self, C):
        """R to O(C) in place: drop the MTP head, install offload2 (it frees the resident experts first), load
        rt8_lmap, point every slot at it. The caches stay."""
        import weakref
        from fastq4 import offload2, stack
        w = self.w
        # the generator and the head, watched: after the drop nothing else may hold them (rel-e1 Amendment 3: a caller's
        # own reference kept the head's 0.48 GiB alive through the switch). Amendment 4: every submodule of the head
        # is watched too (a cache held the head's MoE block after the head itself was gone); the model's own modules
        # that the head links to (its input embedding) are not
        keep = {id(m) for _, m in w.model.named_modules()}
        held = [("generator", weakref.ref(w.S.g))] if w.S.g is not None else []
        if w.S.head is not None:
            held.append(("head", weakref.ref(w.S.head)))
            held += [(f"head.{n}", weakref.ref(m)) for n, m in w.S.head.named_modules() if n and id(m) not in keep]
        for s in w.slots:
            s.g = None
        w.S.g = w.S.head = None
        mix = w.model.language_model.model.hyper_connection_mixer
        if getattr(type(mix), "_fq_mtpgen", False):
            # mtpgen's CapMixer class holds the generator, and through it the head, in a closure (rel-e1 smoke H2:
            # 3.297 GiB freed against 3.5-4.5); the base class is the stock mixer (CapMixer passes through when idle)
            mix.__class__ = type(mix).__mro__[1]
        if PURGE:
            self.purged = purge_foreign(w.model, keep)
            STATS["purged"] += sum(self.purged.values())
        del keep
        gc.collect()
        self.head_held = [n for n, r in held if r() is not None][:16]
        del held
        if self.head_held:
            STATS["head_held"] += 1
            print(f"elastic.to_offload: still referenced after the switch: {self.head_held} (the MTP head's "
                  f"{HEAD_BYTES / GiB:.2f} GiB stay allocated)", file=sys.stderr, flush=True)
        mx.clear_cache()
        off = offload2.install(w.model, stack.experts_dir(getattr(w, "model_path", None)), int(C))
        pr = self.pr
        if pr.get("mode", "rt8_lmap") != "none":
            off.load_rt(pr["ridge"], pr["lmap"], pr["tables"], pr["sha"], alpha=pr["alpha"])
        off.set_mode(pr.get("mode", "rt8_lmap"))
        w.off = w.S.off = off
        for s in w.slots:
            s.attach_off(off)
        mx.clear_cache()
        STATS["to_offload"] += 1

    def resize(self, C):
        off = self.off
        k0 = k_of(off.C)
        r = off.resize(int(C))
        off.set_mode(self.pr.get("mode", "rt8_lmap"))
        mx.clear_cache()
        STATS["resizes" if k_of(C) < k0 else "grows"] += 1
        return r


def start_gear(avail, reserve=RESERVE, c_min_k=C_MIN_K):
    """The gear a process starts in (fastq4/poolload.py), from `avail`: the system's available memory read after
    poolload.load, which holds every parameter but the routed experts. Pure.

    R when evaluating the experts (the load's peak, before install frees the vision tower and adds the head) leaves a
    prefill chunk's transient (at START_N tokens, with FIRST_PREFILL) and the reserve: EXPERT_BYTES + transient +
    reserve <= avail. A resident start that
    elastic would move to O at its first request would read the 18.1 GB of experts for nothing; this margin keeps a
    first request of a few tens of thousands of tokens in R. Otherwise O at the largest k with
    C_k * REC + O_FIXED + transient + reserve <= avail, at most K_MAX (O_FIXED and FIRST_PREFILL overlap by about
    0.35 GiB in the footprint on a cold start in O, but rel-e2's available memory still fell 0.53 GiB below the budget
    that charges both, so both stay charged). ('R', K_MAX + 1, detail) or ('O', k, detail);
    ContextFull below c_min_k (the server does not start)."""
    expert_b = NL * NE * REC
    tr = transient(START_N, PF_ROWS) + FIRST_PREFILL
    room = int(avail) - int(reserve) - tr
    d = dict(avail=int(avail), reserve=int(reserve), transient=tr, r_needs=expert_b + tr + int(reserve))
    if room >= expert_b:
        return "R", K_MAX + 1, d
    c = (room - O_FIXED) // REC
    k = min(int((c + 128) // STEP_REC), K_MAX)
    d["k_fit"] = k
    if k < c_min_k:
        raise ContextFull(f"not enough memory to start: {avail / GiB:.2f} GiB available after the load, the expert "
                          f"pool's minimum (share {(C_of(c_min_k) + 128) / (NL * NE):.2f}) needs "
                          f"{(C_of(c_min_k) * REC + O_FIXED + tr + reserve) / GiB:.2f} GiB")
    return "O", k, d
