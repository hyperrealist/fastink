"""Load Qwen4 with the routed experts left on the SSD until the start gear is known (release item "loader for pool
starts", research/RELEASE.md).

stack.load evaluates every parameter, the 40 layers' routed experts (360 arrays, 18,119,393,280 B) included, so a
process that starts in the pool gear peaks at the whole model while it loads (rel-session o1: MLX peak 21.9 GB at
share 0.5, against 13.5 GB once running), and offload2's install then frees the experts it never uses (it reads its
records from models/qwen4-ext-il-experts, not from the checkpoint).

load(model_path) runs mlx-vlm's load with lazy=True and evaluates every parameter except the experts, inside
pagecache.dropping as stack.load does (the same files, the same bytes). The expert arrays stay lazy reads of the
checkpoint that have not run. Then either:

- materialize(model, model_path): evaluate them (resident start). The model then holds what stack.load gives;
- pool_install(...): a context for stack.install(..., off2=...) or offload2.install. offload2 replaces the experts with
  its pool without reading them. Its __init__ checks that freeing the experts returned at least 95 % of their bytes
  (else another reference would still hold them); never allocated, they return nothing, so inside this context the
  first active-memory reading offload2 takes is credited with exactly the experts' bytes, after checking that MLX
  active memory has not grown by half the experts since the load (nothing evaluated them). offload2.py is unchanged;
  only its module's name `mx` points at a forwarding shim for the duration of the context.

Model values are the same bytes from the same files in every path; nothing computed changes.
"""
import contextlib
import os
import time

import mlx.core as mx
from mlx.utils import tree_flatten

NL, NE = 40, 256
REC = 1_769_472
EXPERT_BYTES = NL * NE * REC            # 18,119,393,280
N_EXPERT_ARRAYS = NL * 9                # gate/up/down x weight/scales/biases

_STATE = {}                             # the lazily loaded model: id, active after load, bytes, state


def _is_expert(k):
    return k.startswith("language_model.model.layers.") and ".mlp.switch_mlp." in k


def _experts(model):
    return [(k, v) for k, v in tree_flatten(model.parameters()) if _is_expert(k)]


def _by_layer(kv):
    """[(key, array)] -> lists of arrays, one per language-model layer in order, the rest last."""
    groups, rest = {}, []
    for k, v in kv:
        if k.startswith("language_model.model.layers."):
            groups.setdefault(int(k.split(".")[3]), []).append(v)
        else:
            rest.append(v)
    return [groups[i] for i in sorted(groups)] + ([rest] if rest else [])


def _eval_ticked(kv, tick):
    """Evaluate [(key, array)]. Without tick, one mx.eval of the list as given (the behaviour before the option). With
    tick, one layer at a time (_by_layer) with a one-element GPU command after each, so MLX's residency sets stay
    attached while the CPU-side reads run (fastq4/wireload.py, rel-x14 Amendment 2: the driver drops an idle process's
    residency about 2 s after its last GPU work, and unattached fresh buffers can be compressed). Values unchanged.
    Returns the number of ticks."""
    if not tick:
        mx.eval([v for _, v in kv])
        return 0
    groups = _by_layer(kv)
    one = mx.array(1, dtype=mx.int32)
    mx.eval(one)
    for g in groups:
        mx.eval(g)
        mx.eval(one + 1)
    return len(groups)


def load(model_path, every=0.25, info=None, overlay=None, tick=False, **kw):
    """(model, processor) with every parameter but the routed experts evaluated. `info` (a dict) receives load_s,
    drops, drop_s, active (MLX active memory after the load), rest_bytes, expert_bytes. `overlay` as stack.load (its
    tensors are attention projections, never experts)."""
    from mlx_vlm import load as vlm_load
    from . import pagecache, stack
    kw.setdefault("trust_remote_code", True)
    kw["lazy"] = True
    if overlay is None:
        overlay = os.environ.get("Q4_OVERLAY") or None
    t = time.perf_counter()
    mx.synchronize()
    a0 = mx.get_active_memory()
    with pagecache.dropping(pagecache.weight_files(model_path), every) as d:
        model, proc = vlm_load(model_path, **kw)
        P = tree_flatten(model.parameters())
        rest_kv = [(k, v) for k, v in P if not _is_expert(k)]
        exp = [v for k, v in P if _is_expert(k)]
        del P
        ticks = _eval_ticked(rest_kv, tick)
        rest = [v for _, v in rest_kv]
        del rest_kv
    mx.synchronize()
    a1 = mx.get_active_memory()
    rest_b, exp_b = int(sum(v.nbytes for v in rest)), int(sum(v.nbytes for v in exp))
    del rest
    if len(exp) != N_EXPERT_ARRAYS or exp_b != EXPERT_BYTES:
        raise RuntimeError(f"poolload: {len(exp)} expert arrays, {exp_b} B (expected {N_EXPERT_ARRAYS}, {EXPERT_BYTES})")
    del exp
    if a1 - a0 > rest_b + EXPERT_BYTES // 2:
        raise RuntimeError(f"poolload: active memory grew {(a1 - a0) / 1e9:.2f} GB for {rest_b / 1e9:.2f} GB of "
                           f"non-expert parameters (the experts were evaluated)")
    st = dict(load_s=round(time.perf_counter() - t, 3), drops=d.n, drop_s=round(d.secs, 3), active=int(a1),
              rest_bytes=rest_b, expert_bytes=exp_b, ticks=ticks)
    _STATE.clear()
    _STATE.update(model=id(model), state="lazy", **st)
    if overlay:
        st["overlay"] = stack.apply_overlay(model, overlay, every)
    if info is not None:
        info.update(st)
    return model, proc


def materialize(model, model_path, every=0.25, info=None, tick=False):
    """Evaluate the experts (resident start): afterwards the model holds what stack.load gives. With tick, one layer
    at a time with a GPU tick after each (as load)."""
    from . import pagecache
    if _STATE.get("model") != id(model) or _STATE.get("state") != "lazy":
        raise RuntimeError("poolload.materialize: not a model from poolload.load with lazy experts")
    t = time.perf_counter()
    mx.synchronize()
    a0 = mx.get_active_memory()
    with pagecache.dropping(pagecache.weight_files(model_path), every) as d:
        ticks = _eval_ticked(_experts(model), tick)
    mx.synchronize()
    grew = mx.get_active_memory() - a0
    _STATE["state"] = "resident"
    r = dict(materialize_s=round(time.perf_counter() - t, 3), drops=d.n, grew=int(grew), ticks=ticks)
    if info is not None:
        info.update(r)
    return r


class _CreditMx:
    """Forwards to mlx.core; the first get_active_memory() reading adds `credit` (offload2.__init__'s mem0)."""

    def __init__(self, real, credit, limit):
        self._real, self._credit, self._limit = real, int(credit), int(limit)
        self.calls = 0

    def __getattr__(self, k):
        return getattr(self._real, k)

    def get_active_memory(self):
        v = self._real.get_active_memory()
        self.calls += 1
        if self.calls == 1:
            if v > self._limit:
                raise RuntimeError(f"poolload: MLX active {v / 1e9:.2f} GB at offload2's install, over the load's "
                                   f"{self._limit / 1e9:.2f} GB limit (something evaluated the lazy experts)")
            return v + self._credit
        return v


@contextlib.contextmanager
def pool_install(model, info=None, slack=None):
    """Context for stack.install(..., off2=...) (or offload2.install) on a model from load() whose experts are still
    lazy. On exit, the offload2 instance's mem_freed is set back to what was really freed (about 0), and `info`
    receives credit, calls (offload2's active-memory readings: 2 expected) and active_at_install."""
    from . import offload2
    if _STATE.get("model") != id(model) or _STATE.get("state") != "lazy":
        raise RuntimeError("poolload.pool_install: not a model from poolload.load with lazy experts")
    slack = EXPERT_BYTES // 2 if slack is None else int(slack)
    real = offload2.mx
    shim = _CreditMx(real, EXPERT_BYTES, _STATE["active"] + slack)
    offload2.mx = shim
    try:
        yield shim
    finally:
        offload2.mx = real
    if shim.calls != 2:
        raise RuntimeError(f"poolload.pool_install: offload2 read active memory {shim.calls} times (expected 2: its "
                           f"__init__'s mem0 and after the free)")
    off = offload2._OFF2
    off.mem_freed -= EXPERT_BYTES          # what was really freed: the placeholders' difference, about 0
    _STATE["state"] = "pool"
    if info is not None:
        info.update(credit=EXPERT_BYTES, calls=shim.calls, mem_freed=int(off.mem_freed))
