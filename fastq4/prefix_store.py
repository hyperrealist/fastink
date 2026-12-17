"""Prompt-cache checkpoints on disk for Qwen4 long prefills (the disk tier of fastink/prefix_cache.py, ported).

An hour-long prefill is saved at a few depths so later work at depth restores in seconds instead of prefilling again.
A checkpoint at depth D holds the prefilled caches after the prompt's first D tokens; a resumed prefill feeds
ids[D:] and gives the same bits as a fresh prefill of all of ids (check: bench/2026-12-12-q4-ckpt).

Exactness rests on three things:
- D is a multiple of the prefill chunk (2,048) and is taken inside the chunk loop of a longer prompt (mlx-vlm's
  generate_step checkpoint hook, after the chunk that ends at D, its caches evaluated). The resumed suffix then gets
  the fresh run's chunk boundaries. A prefill that stops at D (D = the whole prompt) ends with a one-token step and
  is a different state: save only from the hook.
- RoPE: the embedding helper computes position ids from the tokens it is given, so the resumed prefill passes the
  whole prompt's position ids and deltas (resume_kwargs: mlx-vlm's own cached-prefix priming, as its APC does); the
  language model slices them at the cache offset, as in a fresh prefill.
- Buffers: the QSA K/V buffers get the capacity a fresh prefill would have at D under the current
  kvprealloc.plan (so the same view/contiguous kernel paths run), and the cache owns them (_fq_own) as after a chunk.

What is saved, per checkpoint (a folder per store, one row file + one JSON per checkpoint):
- append-only row streams, written once: the rows [Dp, D) since the parent checkpoint (the deepest earlier
  checkpoint of the same prompt), so a ladder of depths stores each row once. Per QSA layer: K and V per KV head,
  the indexer rows idxtail moved to host memory (keys and positions), the pooled indexer block keys;
- the small state, every depth: GDN / PLE ArraysCache arrays, the indexer tails, every scalar field;
- fingerprints (wrapping sums per 65,536-row chunk; crc32 for small arrays), checked after every restore.
Transient fields of the engine (_fq_views, _fq_pending, ...) are not saved; an unknown field type raises.

I/O: F_NOCACHE (no page-cache copy: a 400k checkpoint is ~9.5 GB), writes straight from the MLX buffers (NumPy views
of their memory), reads straight into freshly allocated MLX buffers. One-off writes per checkpoint, outside the
inference loop (CLAUDE.md disk rules); `save` refuses when the disk would fall below MIN_FREE_GB.

Limits (v1): batch 1, text only, no MTP head state (resume with use_head=False), no offload resident set, no
eviction (`entries` lists, `remove` deletes a checkpoint and its descendants).

usage:
    from fastq4 import prefix_store as ps
    fn, lengths = ps.saver(ids, depths=[...], start=0, tag=TAG)       # depths: multiples of 2048 below len(ids)
    with ps.checkpoints(fn, lengths):
        pre = g.prefill(ids, cache, use_head=False)                    # or stream_generate(...)
    # later, another process:
    cache = fresh(len(ids))                                            # kvprealloc.plan(...) + make_prompt_cache
    D = ps.restore(cache, ids, tag=TAG)                                # 0 when nothing matches
    pre = g.prefill(ids, cache, use_head=False, start=D)               # passes resume_kwargs(model, ids)
    # or: stream_generate(model, proc, "", input_ids=mx.array([ids[D:]]), prompt_cache=cache,
    #                     **ps.resume_kwargs(model, ids), ...)
"""
import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import time
import zlib

import mlx.core as mx
import numpy as np
from mlx_vlm.generate import dispatch
from mlx_vlm.models.qwen4_exp import language as LANG

from . import idxtail, kvprealloc, verify
from .offload import F_NOCACHE, shared_view

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("FASTQ4_CKPT_DIR") or os.path.join(REPO, "cache", "qwen4")
MIN_FREE_GB = float(os.environ.get("FASTQ4_CKPT_MIN_FREE_GB", "20"))
CHUNK = 2048            # mlx-vlm DEFAULT_PREFILL_STEP_SIZE: checkpoints sit on chunk boundaries
FP_ROWS = 65536         # rows per fingerprint chunk
IO = 1 << 30            # bytes per pwrite / preadv call
VERSION = 1
TRANSIENT = {"_fq_views", "_fq_ppending", "_fq_pending", "_fq_pdefer", "_fq_defer", "_fq_tok"}
STATS = {"saves": 0, "save_s": 0.0, "save_bytes": 0, "restores": 0, "restore_s": 0.0, "restore_bytes": 0}


def key(ids, D):
    return hashlib.sha1(np.asarray(ids[:D], dtype="<i4").tobytes()).hexdigest()


# ---- host views and I/O -------------------------------------------------------------------------------------------

def _to_np(a):
    return np.array(a.view(mx.uint16)) if a.dtype == mx.bfloat16 else np.array(a)


def _to_mx(n, dt):
    a = mx.array(n)
    if dt == "bfloat16":
        a = a.view(mx.bfloat16)
    if str(a.dtype).split(".")[-1] != dt:
        raise RuntimeError(f"restored dtype {a.dtype}, saved {dt}")
    return a


def _dt(a):
    return str(a.dtype).split(".")[-1]


def _open(path, write):
    fd = os.open(path, (os.O_WRONLY | os.O_CREAT | os.O_TRUNC) if write else os.O_RDONLY, 0o644)
    fcntl.fcntl(fd, F_NOCACHE, 1)
    return fd


def _pwrite(fd, arr, off):
    mv = memoryview(np.ascontiguousarray(arr).reshape(-1)).cast("B")
    n = 0
    while n < len(mv):
        k = os.pwrite(fd, mv[n:n + IO], off + n)
        if k <= 0:
            raise OSError("short write")
        n += k
    return n


def _pread(fd, arr, off):
    if not arr.flags.c_contiguous:
        raise RuntimeError("read target not contiguous")
    mv = memoryview(arr.reshape(-1)).cast("B")
    n = 0
    while n < len(mv):
        k = os.preadv(fd, [mv[n:n + IO]], off + n)
        if k <= 0:
            raise OSError("short read")
        n += k
    return n


def _fp(rows):
    """Sums (uint64) of a contiguous (rows, ...) NumPy array's 32-bit words per FP_ROWS chunk: a transport check."""
    out = []
    for s in range(0, rows.shape[0], FP_ROWS):
        b = rows[s:s + FP_ROWS].reshape(-1).view(np.uint8)
        out.append(int(np.sum(b.view(np.uint32) if b.size % 4 == 0 else b, dtype=np.uint64)))
    return out


# ---- the cache's fields ----------------------------------------------------------------------------------------------

class _Writer:
    def __init__(self, path):
        self.path = path
        self.fd = _open(path, True)
        self.off = 0
        self.arrays = {}
        self.streams = {}

    def put(self, arr):
        off = self.off
        self.off += _pwrite(self.fd, arr, off)
        return off

    def array(self, name, a):
        n = _to_np(a)
        off = self.put(n)
        self.arrays[name] = {"off": off, "nbytes": n.nbytes, "dtype": _dt(a), "np": n.dtype.str, "shape": list(n.shape),
                             "crc": zlib.crc32(np.ascontiguousarray(n).tobytes())}
        return {"t": "arr", "name": name}

    def stream(self, name, rows, row0, total, dtype, fp):
        """rows: (k, ...) NumPy rows [row0, row0 + k) of a stream whose length is now `total`."""
        off = self.put(rows) if rows.shape[0] else self.off
        self.streams[name] = {"off": off, "row0": row0, "rows": int(rows.shape[0]), "total": int(total),
                              "row_shape": list(rows.shape[1:]), "np": rows.dtype.str, "dtype": dtype, "fp": fp}

    def close(self):
        os.fsync(self.fd)
        os.close(self.fd)


def _enc(w, name, v):
    if v is None or isinstance(v, (bool, int, float, str)):
        return {"t": "py", "v": v}
    if isinstance(v, mx.array):
        return w.array(name, v)
    if isinstance(v, (list, tuple)):
        return {"t": "list" if isinstance(v, list) else "tuple", "v": [_enc(w, f"{name}.{j}", x) for j, x in enumerate(v)]}
    raise TypeError(f"prefix_store: cannot save field {name} of type {type(v).__name__}")


def _stream_rows(parent, name):
    s = (parent or {}).get("streams_total", {}).get(name)
    return 0 if s is None else s


def _kv_rows(c, which, h, D):
    a = c.keys if which == "k" else c.values
    n, keep = shared_view(a)
    if n.ndim != 4 or n.shape[0] != 1 or n.shape[2] < D:
        raise RuntimeError(f"unexpected K/V buffer {n.shape} at offset {D}")
    return n[0, h], keep


def _save_leaf(w, i, c, parent, D, fps):
    d = c.__dict__
    out = {}
    qsa = type(c) is LANG.QSAKVCache
    keep = []
    for k, v in d.items():
        name = f"{i}.{k}"
        if k in TRANSIENT:
            continue
        if k == "_fq_ix":
            if v is not None:
                raise RuntimeError("prefix_store: save outside decode (the indexer owns a decode buffer)")
            continue
        if k == "_fq_own":
            out[k] = {"t": "own", "v": bool(v is not None and v[0] is c.keys and v[1] is c.values and v[2] == c.offset)}
            continue
        if qsa and k in ("keys", "values"):
            if c.offset != D:
                raise RuntimeError(f"QSA cache at offset {c.offset}, checkpoint at {D}")
            hk = v.shape[1]
            for h in range(hk):
                rows, kp = _kv_rows(c, k[0], h, D)
                keep.append(kp)
                sn = f"{i}.{k[0]}{h}"
                r0 = _stream_rows(parent, sn)
                w.stream(sn, rows[r0:D], r0, D, _dt(v), None)
                fps[sn] = _fp(rows[:D])
            out[k] = {"t": "kv", "heads": hk, "shape": list(v.shape), "dtype": _dt(v)}
            continue
        if qsa and k == "index_block_keys" and v is not None:
            if v.ndim != 4 or v.shape[:2] != (1, 1):
                raise RuntimeError(f"unexpected block keys {v.shape}")
            n, kp = shared_view(v)
            keep.append(kp)
            rows = n.reshape(v.shape[2], v.shape[3])
            sn = f"{i}.bk"
            r0 = _stream_rows(parent, sn)
            if r0 > rows.shape[0]:
                raise RuntimeError("block keys shorter than the parent's")
            w.stream(sn, rows[r0:], r0, rows.shape[0], _dt(v), None)
            fps[sn] = _fp(rows)
            out[k] = {"t": "bk", "shape": list(v.shape), "dtype": _dt(v)}
            continue
        if k == "_fq_tail":
            if v is None:
                out[k] = {"t": "py", "v": None}
                continue
            b = v["base"]
            if v.get("dropped") and b > 0:             # idxtail.HOST = False: base and the tail (in the fields) only
                out[k] = {"t": "tail", "base": b, "dtype": str(v["dtype"]).split(".")[-1], "dropped": True}
                continue
            idxtail._flush(v, 0)
            hk = np.concatenate([x.reshape(-1, x.shape[-1]) for x in v["host_k"]]) if v["host_k"] else None
            hp = [np.moveaxis(x, -1, 0) for x in v["host_p"]]
            hp = np.ascontiguousarray(np.concatenate(hp)) if hp else None
            lead_k = list(v["host_k"][0].shape[:-2]) if v["host_k"] else None
            if (hk is None) != (b == 0) or (hk is not None and (hk.shape[0] != b or hp.shape[0] != b)):
                raise RuntimeError(f"indexer host rows do not match base {b}")
            for sn, rows in ((f"{i}.ik", hk), (f"{i}.ip", hp)):
                if rows is None:
                    continue
                r0 = _stream_rows(parent, sn)
                if r0 > b:
                    raise RuntimeError("indexer host rows shorter than the parent's")
                w.stream(sn, rows[r0:], r0, b, None, None)
                fps[sn] = _fp(rows)
            out[k] = {"t": "tail", "base": b, "dtype": str(v["dtype"]).split(".")[-1], "lead_k": lead_k,
                      "p_np": None if hp is None else hp.dtype.str}
            continue
        out[k] = _enc(w, name, v)
    return {"type": type(c).__name__, "fields": out}, keep


# ---- the store -----------------------------------------------------------------------------------------------------

def entries(root=None, tag=None):
    """Checkpoint metas in root (newest first), optionally only one tag's."""
    root = root or ROOT
    if not os.path.isdir(root):
        return []
    r = []
    for f in os.listdir(root):
        if f.endswith(".json"):
            try:
                m = json.load(open(os.path.join(root, f)))
            except (OSError, ValueError):
                continue
            if m.get("version") == VERSION and (tag is None or m.get("tag") == tag):
                r.append(m)
    return sorted(r, key=lambda m: -m["time"])


def _chain(root, m):
    """Metas from the first segment to m (raises when one is missing)."""
    out = [m]
    while out[-1]["parent"] is not None:
        p = os.path.join(root, out[-1]["parent"] + ".json")
        if not os.path.exists(p):
            raise FileNotFoundError(f"checkpoint {out[-1]['key']} lost its parent {out[-1]['parent']}")
        out.append(json.load(open(p)))
    return out[::-1]


def find(ids, root=None, tag=None, below=None):
    """The deepest checkpoint of a prefix of ids (D < below if given; D < len(ids) always), or None."""
    root = root or ROOT
    best = None
    n = len(ids)
    for m in entries(root, tag):
        D = m["D"]
        if D >= n or (below is not None and D >= below) or (best is not None and D <= best["D"]):
            continue
        if key(ids, D) == m["key"]:
            try:
                _chain(root, m)
            except FileNotFoundError:
                continue
            best = m
    return best


def save(cache, ids, D, root=None, tag="", note=None):
    """Write the checkpoint of ids[:D] from a cache that has just prefilled exactly D tokens (inside the chunk loop)."""
    root = root or ROOT
    t0 = time.perf_counter()
    if D % CHUNK or D <= 0 or D >= len(ids):
        raise ValueError(f"checkpoint depth {D} must be a positive multiple of {CHUNK} below the prompt ({len(ids)})")
    mx.synchronize()
    if verify.offset_of(cache) != D:
        raise RuntimeError(f"cache at offset {verify.offset_of(cache)}, checkpoint at {D}")
    os.makedirs(root, exist_ok=True)
    k = key(ids, D)
    old = next((m for m in entries(root, tag) if m["key"] == k and m["D"] == D), None)
    if old is not None:
        try:
            _chain(root, old)
            return {"key": k, "D": D, "Dp": old["Dp"], "bytes": 0, "s": 0.0, "kept": True}
        except FileNotFoundError:
            pass
    parent = find(ids, root, tag, below=D)
    free = shutil.disk_usage(root).free
    est = 24 * 1024 * (D - (parent["D"] if parent else 0)) + 256 * 2**20
    if free - est < MIN_FREE_GB * 2**30:
        raise RuntimeError(f"prefix_store: {free / 2**30:.1f} GiB free, checkpoint needs ~{est / 2**30:.1f}, "
                           f"floor {MIN_FREE_GB} GiB")
    tmp = os.path.join(root, f".{k}.rows.tmp")
    w = _Writer(tmp)
    fps, leaves, keep = {}, [], []
    try:
        for i, c in enumerate(verify.leaves(cache)):
            enc, kp = _save_leaf(w, i, c, parent, D, fps)
            leaves.append(enc)
            keep += kp
    finally:
        w.close()
    del keep
    os.replace(tmp, os.path.join(root, k + ".rows"))
    totals = dict((parent or {}).get("streams_total", {}))
    totals.update({sn: s["total"] for sn, s in w.streams.items()})
    meta = {"version": VERSION, "tag": tag, "key": k, "D": D, "parent": parent["key"] if parent else None,
            "Dp": parent["D"] if parent else 0, "time": time.time(), "note": note, "bytes": w.off,
            "chunk": CHUNK, "leaves": leaves, "arrays": w.arrays, "streams": w.streams, "streams_total": totals,
            "fp": fps}
    mtmp = os.path.join(root, f".{k}.json.tmp")
    with open(mtmp, "w") as f:
        json.dump(meta, f)
    os.replace(mtmp, os.path.join(root, k + ".json"))
    dt = time.perf_counter() - t0
    STATS["saves"] += 1
    STATS["save_s"] += dt
    STATS["save_bytes"] += w.off
    return {"key": k, "D": D, "Dp": meta["Dp"], "bytes": w.off, "s": round(dt, 3)}


def remove(k, root=None):
    """Delete checkpoint k and every checkpoint built on it."""
    root = root or ROOT
    kids = [m["key"] for m in entries(root) if m["parent"] == k]
    for c in kids:
        remove(c, root)
    for ext in (".json", ".rows"):
        p = os.path.join(root, k + ext)
        if os.path.exists(p):
            os.remove(p)


# ---- restore -------------------------------------------------------------------------------------------------------

def _sim_cap(D, n=CHUNK):
    """The K/V capacity kvprealloc leaves after a fresh prefill's chunks up to D (its growth rule, current plan)."""
    prev, cap = 0, None
    while prev < D:
        if cap is None:
            cap = kvprealloc._cap(n, first=True)
        elif prev + n > cap:
            need = prev + n
            if kvprealloc.PLAN is None or kvprealloc.PLAN < need:
                need = max(need, 2 * prev)
            cap = kvprealloc._cap(need)
        prev += n
    return cap


class _Reader:
    def __init__(self, root, chain):
        self.fds = {m["key"]: _open(os.path.join(root, m["key"] + ".rows"), False) for m in chain}
        self.chain = chain
        self.top = chain[-1]
        self.bytes = 0

    def array(self, ref):
        a = self.top["arrays"][ref["name"]]
        n = np.empty(a["shape"], dtype=np.dtype(a["np"]))
        self.bytes += _pread(self.fds[self.top["key"]], n, a["off"])
        if zlib.crc32(n.tobytes()) != a["crc"]:
            raise RuntimeError(f"prefix_store: crc mismatch in {ref['name']}")
        return _to_mx(n, a["dtype"])

    def stream_into(self, sn, dst):
        """Fill dst (rows, ...) with the stream's rows [0, total) from every segment of the chain."""
        total = self.top["streams_total"][sn]
        if dst.shape[0] < total:
            raise RuntimeError(f"{sn}: target has {dst.shape[0]} rows, stream {total}")
        got = 0
        for m in self.chain:
            s = m["streams"].get(sn)
            if s is None or s["rows"] == 0:
                continue
            if s["row0"] != got:
                raise RuntimeError(f"{sn}: segment {m['key']} starts at row {s['row0']}, have {got}")
            self.bytes += _pread(self.fds[m["key"]], dst[got:got + s["rows"]], s["off"])
            got += s["rows"]
        if got != total:
            raise RuntimeError(f"{sn}: read {got} rows of {total}")
        if _fp(dst[:total]) != self.top["fp"][sn]:
            raise RuntimeError(f"prefix_store: fingerprint mismatch in {sn}")

    def close(self):
        for fd in self.fds.values():
            os.close(fd)


def _dec(r, e):
    t = e["t"]
    if t == "py":
        return e["v"]
    if t == "arr":
        return r.array(e)
    if t in ("list", "tuple"):
        v = [_dec(r, x) for x in e["v"]]
        return v if t == "list" else tuple(v)
    raise RuntimeError(f"prefix_store: unknown field kind {t}")


def b_dropped(e):
    """A checkpoint's indexer tail is restored without its host rows: it has none (saved with idxtail.HOST = False),
    or this engine drops them (the rows are then not read from the file)."""
    return e["base"] > 0 and (e.get("dropped") or not idxtail.HOST)


def _restore_leaf(r, i, c, enc, D, keep):
    if type(c).__name__ != enc["type"]:
        raise RuntimeError(f"leaf {i}: cache type {type(c).__name__}, checkpoint {enc['type']}")
    f = enc["fields"]
    later = {}
    for k, e in f.items():
        if e["t"] in ("kv", "bk", "tail", "own"):
            later[k] = e
            continue
        c.__dict__[k] = _dec(r, e)
    for k in ("keys", "values"):
        e = later.get(k)
        if e is None:
            continue
        shp = list(e["shape"])
        shp[2] = _sim_cap(D)
        a = mx.zeros(shp, dtype=getattr(mx, e["dtype"]))
        n, kp = shared_view(a)
        keep.append(kp)
        for h in range(e["heads"]):
            r.stream_into(f"{i}.{k[0]}{h}", n[0, h])
        c.__dict__[k] = a
    e = later.get("index_block_keys")
    if e is not None:
        a = mx.zeros(e["shape"], dtype=getattr(mx, e["dtype"]))
        n, kp = shared_view(a)
        keep.append(kp)
        r.stream_into(f"{i}.bk", n.reshape(e["shape"][2], e["shape"][3]))
        c.__dict__["index_block_keys"] = a
    e = later.get("_fq_tail")
    if e is not None and b_dropped(e):
        c.__dict__["_fq_tail"] = {"base": e["base"], "host_k": [], "host_p": [], "pending": [],
                                  "dtype": getattr(mx, e["dtype"]), "dropped": True}
    elif e is not None:
        b = e["base"]
        hk = hp = None
        if b:
            s = r.top["streams"][f"{i}.ik"]
            hk = np.empty([b] + s["row_shape"], dtype=np.dtype(s["np"]))
            r.stream_into(f"{i}.ik", hk)
            hk = hk.reshape(e["lead_k"] + [b, hk.shape[-1]])
            sp = r.top["streams"][f"{i}.ip"]
            hp = np.empty([b] + sp["row_shape"], dtype=np.dtype(e["p_np"]))
            r.stream_into(f"{i}.ip", hp)
            hp = np.ascontiguousarray(np.moveaxis(hp, 0, -1))
        c.__dict__["_fq_tail"] = {"base": b, "host_k": [hk] if b else [], "host_p": [hp] if b else [], "pending": [],
                      "dtype": getattr(mx, e["dtype"])}
    e = later.get("_fq_own")
    if e is not None and e["v"]:
        c.__dict__["_fq_own"] = (c.keys, c.values, c.offset)


def restore(cache, ids, root=None, tag="", D=None):
    """Fill a fresh cache (kvprealloc.plan set for this prompt) from the deepest checkpoint of a prefix of ids.
    Returns the restored depth (0: nothing matched, the cache untouched). The resumed prefill that feeds ids[D:] must
    pass resume_kwargs(model, ids) to stream_generate (MTPGen.prefill(start=D) does)."""
    root = root or ROOT
    t0 = time.perf_counter()
    if D is None:
        m = find(ids, root, tag)
    else:
        m = next((x for x in entries(root, tag) if x["D"] == D and x["key"] == key(ids, D)), None)
    if m is None:
        return 0
    D = m["D"]
    if m["chunk"] != CHUNK:
        raise RuntimeError(f"checkpoint chunk {m['chunk']}, engine {CHUNK}")
    if verify.offset_of(cache) not in (None, 0):
        raise RuntimeError("restore into a fresh cache")
    chain = _chain(root, m)
    leaves = verify.leaves(cache)
    if len(leaves) != len(m["leaves"]):
        raise RuntimeError(f"{len(leaves)} cache leaves, checkpoint {len(m['leaves'])}")
    r = _Reader(root, chain)
    keep = []
    try:
        for i, (c, enc) in enumerate(zip(leaves, m["leaves"])):
            _restore_leaf(r, i, c, enc, D, keep)
    finally:
        r.close()
    mx.eval([x for c in leaves for x in (getattr(c, "keys", None), getattr(c, "values", None)) if x is not None])
    del keep
    if verify.offset_of(cache) != D:
        raise RuntimeError(f"restored offset {verify.offset_of(cache)}, checkpoint {D}")
    dt = time.perf_counter() - t0
    STATS["restores"] += 1
    STATS["restore_s"] += dt
    STATS["restore_bytes"] += r.bytes
    return D


def resume_kwargs(model, ids):
    """stream_generate kwargs for a prefill that feeds ids[D:] onto a restored cache: the whole prompt's position ids
    and RoPE deltas, from mlx-vlm's own cached-prefix priming (what its APC passes when it trims a prompt to the
    uncached suffix). Without them the embedding helper numbers the suffix from 0 and the language model slices that
    array at the cache offset (bench/2026-12-12-q4-ckpt smoke: wrong from the first token)."""
    kw = {}
    if not dispatch._prime_cached_prefix_rope_state(model, mx.array([[int(x) for x in ids]]), None, kw):
        raise RuntimeError("mlx-vlm could not prime the RoPE state for a resumed prefill")
    return kw


# ---- the prefill hook ------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def checkpoints(fn, lengths):
    """While active, mlx-vlm's generate_step calls fn(processed, cache) after the prefill chunk that ends at each of
    `lengths` (tokens of this call's input). stream_generate passes its own (APC) checkpoint arguments; this
    replaces them, so do not combine with APC."""
    prev = dispatch.generate_step

    def generate_step(*a, **k):
        k["prompt_cache_checkpoint"] = fn
        k["prompt_cache_checkpoint_len"] = None
        k["prompt_cache_checkpoint_lengths"] = list(lengths)
        yield from prev(*a, **k)
    dispatch.generate_step = generate_step
    try:
        yield
    finally:
        dispatch.generate_step = prev


def saver(ids, depths, start=0, root=None, tag="", log=None):
    """(fn, lengths) for `checkpoints`: save ids[:D] at each depth D (multiples of CHUNK, start < D < len(ids)) of a
    prefill that feeds ids[start:]."""
    ds = sorted({int(d) for d in depths if start < d < len(ids)})
    bad = [d for d in ds if d % CHUNK]
    if bad or start % CHUNK:
        raise ValueError(f"depths and start must be multiples of {CHUNK}: {bad or start}")
    done = []

    def fn(processed, cache):
        r = save(cache, ids, start + processed, root, tag)
        done.append(r)
        if log:
            log(r)
    fn.done = done
    return fn, [d - start for d in ds]
