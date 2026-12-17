"""stack.load with the weights wired as they arrive (rel-x14 Amendment 2).

rel-x14 (Amendment 1): with the page cache full of another program's file (16.6 GB of clean inactive pages, which the
start gate counts as available), every load (5 of 5) had macOS compress 4.2-8.0 GB of the freshly written weight
buffers during the load, before the wired limit set after the load wired them (then they were decompressed); none in 3
loads after a drop. No swap-outs, tokens equal; but a larger version of the same event (bench/2026-12-14-q4-idxtie
exact1: +16.4 GB compressed, 12,324 swap-outs) is what the release objective forbids.

load(model_path, ...): MLX's wired limit is set before mlx-vlm's load, so every weight buffer joins MLX's residency
sets when it is allocated; a progress callback makes mlx-vlm evaluate the model one layer at a time (load_progress.
evaluate_model: the same arrays, layer by layer) and, with tick=True, commits a one-element GPU command buffer after
each layer, so the residency sets are attached and resident while the load runs (the driver drops an idle process's
residency about 2 s after its last GPU work: model-load-swap-risk). Wired pages cannot be compressed, so the system has
to take memory from elsewhere (the inactive file pages first, the hope).

Reads only; the model's values are the bytes stack.load gives (checked by the run's token hash).
"""
import mlx.core as mx

from . import stack

# the loader as imported: a driver that replaces stack.load with a call to load() below must not be called back
# (rel-x14 runs 9-W to 11-W: TypeError, progress_callback passed twice through the replacement)
_STACK_LOAD = stack.load


def load(model_path, info=None, tick=True, limit=None, **kw):
    """(model, processor) as stack.load, with the wired limit set first (`limit`, default MLX's recommended working
    set) and, with tick, a tiny GPU command after every load stage and layer. `info` also receives wire_limit, ticks,
    tick, stages."""
    wl = int(mx.device_info()["max_recommended_working_set_size"]) if limit is None else int(limit)
    mx.set_wired_limit(wl)
    one = mx.array(1, dtype=mx.int32)
    mx.eval(one)
    st = {"ticks": 0, "stages": 0}

    def cb(_event):
        st["stages"] += 1
        if tick:
            mx.eval(one + 1)
            st["ticks"] += 1

    model, proc = _STACK_LOAD(model_path, info=info, progress_callback=cb, **kw)
    cb(None)
    if info is not None:
        info.update(wire_limit=wl, ticks=st["ticks"], tick=bool(tick), stages=st["stages"])
    return model, proc
