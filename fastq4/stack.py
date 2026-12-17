"""The default fastq4 stack for Qwen4 (2026-12-09), installed in one order for benches, the planner and the server.

Order: enginex (engine X), kvprealloc, embedhost (check, evict), pfsched ("layer"), idxtail, idxtie (2026-12-14, the
indexer-chain fix, ANOMALIES X5; bench/2026-12-14-q4-idxtie), offload (optional: caps
from bench/2026-12-09-q4-offload1/plan.npz at a share < 1; it needs moe at max_t = 1, so before verify), verify, mtp,
mtploop, the MTP head (qwen4-mtp beside the model folder, else in the models folder: fastq4/paths.py) and
mtpgen.MTPGen (selftest), attnpre (5f4a4a8: exact, on by default).
qsa3 (split QSA prefill attention; installed last, the order its engine A/B tested) is on by default since its
Stage 2 (bench/2026-12-12-q4-qsa3: exact 24/24, prefill 1.050x at 32k and 1.053x at 98k, whole-machine J/token 0.95,
MLX prefill peak +0.20-0.23 GiB); qsa3=False gives the engine before it.
Every piece is exact against stock mlx-vlm 0.8.3 one-token greedy decode with a bf16 KV cache; offload and the MTP
head change speed and memory only.

usage:
    from fastq4 import stack
    model, proc = stack.load(MODEL)       # mlx-vlm's load with the weight files' pages dropped while it reads them
    s = stack.install(model, proc, MODEL, share=0.80)       # s.ctl, s.emb, s.off, s.head, s.g, s.selftest
    kvprealloc.plan(N + gen + 64, first=stack.KVFIRST); cache = make_prompt_cache(model.language_model)
    r = s.g.generate(ids, cache, max_tokens=512, policy="switch")
"""
import os
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from . import paths

REPO = paths.ROOT
# offload v1's plan (share < 1, no off2); in a checkout only
PLAN = os.path.join(REPO, "bench", "2026-12-09-q4-offload1", "plan.npz")
EXPERTS = paths.model(paths.EXPERTS)     # defaults; install() takes the folders beside model_path when they are there
HEAD = paths.model(paths.HEAD)
KVFIRST = 49152


def experts_dir(model_path):
    """The repacked experts (fastq4/prepare.py's `experts` step) for the model at model_path."""
    return paths.require(paths.sibling(model_path, paths.EXPERTS), "layout.json", "Repacked experts")


def head_dir(model_path):
    """The model's MTP head (fastq4/prepare.py's `mtp` step) for the model at model_path."""
    return paths.require(paths.sibling(model_path, paths.HEAD), "config.json", "MTP head")


def caps_at(share, plan=PLAN):
    """plan.npz's per-layer pool caps at this share (one of plan["shares"]) and its hot order."""
    z = np.load(plan)
    i = int(np.argmin(np.abs(z["shares"] - share)))
    if abs(float(z["shares"][i]) - share) > 1e-6:
        raise ValueError(f"share {share} not in {z['shares'].tolist()}")
    return z["caps"][i], z["hot_order"]


def load(model_path, every=0.25, info=None, overlay=None, **kw):
    """mlx-vlm's load (trust_remote_code=True unless given) inside pagecache.dropping(weight files, every): the page
    cache does not keep a second copy of the weights while they are copied into MLX buffers, so the memory compressor
    does not take the copy and the load does not swap (bench/2026-12-10-q4-loadcache: compressor +0.00 GB, no
    swap-outs, from 25.2 GB available; without it +17 to +19 GB compressed and swap from 24.5 GB). Reads only: the
    data loaded never changes. `info` (a dict) receives load_s, drops and drop_s.

    `overlay` (default: env Q4_OVERLAY; none if unset or empty): a safetensors file of named tensors that replace the
    loaded model's after mlx-vlm's load and before anything is installed (apply_overlay; bench/2026-12-11-q4-swift)."""
    import time
    from mlx_vlm import load as vlm_load
    from . import pagecache
    kw.setdefault("trust_remote_code", True)
    if overlay is None:
        overlay = os.environ.get("Q4_OVERLAY") or None
    t = time.perf_counter()
    with pagecache.dropping(pagecache.weight_files(model_path), every) as d:
        model, proc = vlm_load(model_path, **kw)
    if info is not None:
        info.update(load_s=round(time.perf_counter() - t, 3), drops=d.n, drop_s=round(d.secs, 3))
    if overlay:
        ov = apply_overlay(model, overlay, every)
        if info is not None:
            info["overlay"] = ov
    return model, proc


def apply_overlay(model, path, every=0.25):
    """Replace the model's parameters named in the safetensors file `path` with its tensors. Every key must name an
    existing parameter of the same shape and dtype (else ValueError, nothing replaced). The file's pages are dropped
    while it is read, as in load. The replaced tensors' buffers are returned to the OS (mx.clear_cache): MLX's buffer
    cache would otherwise keep them, and the wired limit then wires them too (+1.36 GB for a 130-tensor attention
    overlay; it pushed bench/2026-12-11-q4-swift stock1 into swap). Active memory must come back to its value before
    the overlay (same shapes and dtypes) within 64 MiB, else RuntimeError. Returns {path, n, bytes, s, metadata,
    active0, active1, cache_freed}."""
    import gc
    import time
    from mlx.utils import tree_flatten
    from . import pagecache
    t = time.perf_counter()
    path = os.path.realpath(path)
    mx.synchronize()
    active0 = mx.get_active_memory()
    with pagecache.dropping([path], every):
        w, meta = mx.load(path, return_metadata=True)
        params = dict(tree_flatten(model.parameters()))
        bad = [(k, tuple(v.shape), v.dtype, None if k not in params else (tuple(params[k].shape), params[k].dtype))
               for k, v in w.items() if k not in params or params[k].shape != v.shape or params[k].dtype != v.dtype]
        del params
        if bad:
            raise ValueError(f"overlay {path}: {len(bad)} tensors do not match the model, e.g. {bad[:3]}")
        model.load_weights(list(w.items()), strict=False)
        mx.eval(list(w.values()))
    n, nbytes = len(w), int(sum(v.nbytes for v in w.values()))
    del w
    gc.collect()
    mx.synchronize()
    cache_freed = mx.get_cache_memory()
    mx.clear_cache()
    active1 = mx.get_active_memory()
    if abs(active1 - active0) > 64 << 20:
        raise RuntimeError(f"overlay {path}: active memory {active0} -> {active1} bytes (old tensors still held?)")
    return {"path": path, "n": n, "bytes": nbytes, "s": round(time.perf_counter() - t, 3), "metadata": meta,
            "active0": int(active0), "active1": int(active1), "cache_freed": int(cache_freed)}


def install(model, proc, model_path, *, share=1.0, head=True, attnpre=True, offload_kw=None, selftest=True,
            qsa3=True, idxtie=True, off2=None, offload_caps=None):
    from mlx_vlm.speculative.drafters import load_drafter
    from . import attnpre as ap
    from . import embedhost, enginex, idxtail, kvprealloc, mtp, mtpgen, mtploop, pfsched, verify
    from . import idxtie as ixt
    s = SimpleNamespace(ctl=None, emb=None, off=None, head=None, g=None, selftest=None, share=float(share),
                        attnpre=bool(attnpre), qsa3=bool(qsa3), idxtie=bool(idxtie), mem={})
    s.ctl = enginex.install(model, model_path)
    kvprealloc.install()
    s.emb = embedhost.install(model, model_path, check=True)
    s.emb.evict()
    pfsched.install(model, mode="layer")
    idxtail.install()
    if idxtie:              # before verify, so verify's per-row calls go through it (ANOMALIES X5)
        ixt.install()
    s.mem["engine"] = mx.get_active_memory()
    if share < 1.0:
        from . import offload
        caps, hot = caps_at(share) if offload_caps is None else offload_caps    # (caps (40,), hot (40, 256))
        s.off = offload.install(model, experts_dir(model_path), caps, hot, **(offload_kw or {}))
        s.mem["offload_freed"] = s.off.mem_freed
    if off2 is not None:    # E0's device (fastq4/offload2.py): dict(C=..., **Offload2 kwargs); plain gated decode only
        if share < 1.0:
            raise ValueError("stack.install: off2 and share < 1.0 both install an offload device")
        from . import offload2
        kw = dict(off2)
        s.off = offload2.install(model, experts_dir(model_path), kw.pop("C"), **kw)
        s.mem["offload_freed"] = s.off.mem_freed
    verify.install()
    mtp.install()
    mtploop.install()
    if head:
        s.head, _ = load_drafter(head_dir(model_path), kind="mtp")
        s.head.bind(model)
        mx.eval(s.head.parameters())
        s.g = mtpgen.MTPGen(model, proc, s.ctl, s.emb, s.head)
        if selftest:
            s.selftest = s.g.selftest()
            if not s.g.ok(s.selftest):
                raise RuntimeError(f"mtpgen selftest failed: {s.selftest}")
    if attnpre:
        ap.install()
    if qsa3:
        from . import qsa3 as q3
        q3.install()
    mx.synchronize()
    s.mem["installed"] = mx.get_active_memory()
    return s
