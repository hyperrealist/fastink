"""One-off repack of Qwen4's routed experts into one contiguous record per (layer, expert), for expert offload.

The shipped shards store each layer's experts as 9 stacked tensors (gate/up/down x weight/scales/biases), so one
expert is 9 slices far apart in the file, which costs about 3x per read at 1 in flight (bench/2026-12-09-q4-offload0,
Stage 0b). Here record (l, e) sits at byte ((l * 256) + e) * REC of experts.bin and holds, in order:

  gate weight (512, 256) u32 | gate scales (512, 32) bf16 | gate biases | up weight | up scales | up biases |
  down weight (2048, 64) u32 | down scales (2048, 8) bf16 | down biases

each slice byte-for-byte as in the shard (the stacked tensor's row e). REC = 1,769,472 B (108 pages of 16 KiB), so
every record is page-aligned. 40 layers x 256 experts = 18,119,393,280 B. Written once (disk rule: one-off repack);
reads and writes use F_NOCACHE so the page cache is not filled with it. layout.json records the source tensors and a
sha256 per layer of what was written; --verify re-reads random records and compares them with the shards.

usage: python -m fastq4.offload_repack MODEL_DIR OUT_DIR [--verify N]
"""
import fcntl
import hashlib
import json
import os
import random
import struct
import sys
import time

import numpy as np

NE = 256
NL = 40
PARTS = [(p, q) for p in ("gate_proj", "up_proj", "down_proj") for q in ("weight", "scales", "biases")]
F_NOCACHE = 48
REC = 1769472


def tensor_map(model_dir):
    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    heads = {}
    out = {}
    for k, f in idx.items():
        if not k.startswith("language_model.model.layers.") or ".mlp.switch_mlp." not in k:
            continue
        if f not in heads:
            with open(os.path.join(model_dir, f), "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                heads[f] = (json.loads(fh.read(n)), 8 + n)
        h, base = heads[f]
        a, b = h[k]["data_offsets"]
        out[k] = {"file": f, "offset": base + a, "bytes": b - a, "dtype": h[k]["dtype"], "shape": h[k]["shape"]}
    return out


def layer_parts(tm, layer):
    pre = f"language_model.model.layers.{layer}.mlp.switch_mlp."
    parts = [tm[pre + p + "." + q] for p, q in PARTS]
    for t in parts:
        assert t["shape"][0] == NE and t["bytes"] % NE == 0, t
    assert sum(t["bytes"] // NE for t in parts) == REC, [t["bytes"] // NE for t in parts]
    return parts


def offsets_in_record(parts):
    o, out = 0, []
    for t in parts:
        out.append(o)
        o += t["bytes"] // NE
    return out


def _open(path, flags):
    fd = os.open(path, flags)
    fcntl.fcntl(fd, F_NOCACHE, 1)
    return fd


def _pread_full(fd, buf, off):
    mv = memoryview(buf).cast("B")
    got = 0
    while got < len(mv):
        n = os.preadv(fd, [mv[got:]], off + got)
        if n <= 0:
            raise IOError(f"short read at {off + got}")
        got += n


def _pwrite_full(fd, buf, off):
    mv = memoryview(buf).cast("B")
    put = 0
    while put < len(mv):
        n = os.pwrite(fd, mv[put:], off + put)
        if n <= 0:
            raise IOError(f"short write at {off + put}")
        put += n


def repack(model_dir, out_dir):
    tm = tensor_map(model_dir)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "experts.bin")
    fds = {}
    out = _open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    layout = {"rec_bytes": REC, "n_layers": NL, "n_experts": NE, "parts": [f"{p}.{q}" for p, q in PARTS],
              "part_offsets": None, "layers": []}
    t0 = time.time()
    rec = np.empty((NE, REC), np.uint8)
    for layer in range(NL):
        parts = layer_parts(tm, layer)
        offs = offsets_in_record(parts)
        if layout["part_offsets"] is None:
            layout["part_offsets"] = offs
        assert offs == layout["part_offsets"]
        for t, o in zip(parts, offs):
            fd = fds.get(t["file"])
            if fd is None:
                fd = fds[t["file"]] = _open(os.path.join(model_dir, t["file"]), os.O_RDONLY)
            src = np.empty(t["bytes"], np.uint8)
            _pread_full(fd, src, t["offset"])
            per = t["bytes"] // NE
            rec[:, o:o + per] = src.reshape(NE, per)
        _pwrite_full(out, rec, layer * NE * REC)
        layout["layers"].append({"layer": layer, "sha256": hashlib.sha256(rec).hexdigest(),
                                 "sources": [{k: t[k] for k in ("file", "offset", "bytes")} for t in parts]})
        print(f"layer {layer} done {time.time() - t0:.1f}s", flush=True)
    os.fsync(out)
    os.close(out)
    for fd in fds.values():
        os.close(fd)
    assert os.path.getsize(path) == NL * NE * REC
    json.dump(layout, open(os.path.join(out_dir, "layout.json"), "w"), indent=1)
    return path


def verify(model_dir, out_dir, n, seed=0):
    tm = tensor_map(model_dir)
    fd = _open(os.path.join(out_dir, "experts.bin"), os.O_RDONLY)
    rng = random.Random(seed)
    buf = np.empty(REC, np.uint8)
    for _ in range(n):
        layer, e = rng.randrange(NL), rng.randrange(NE)
        _pread_full(fd, buf, (layer * NE + e) * REC)
        parts = layer_parts(tm, layer)
        for t, o in zip(parts, offsets_in_record(parts)):
            per = t["bytes"] // NE
            with open(os.path.join(model_dir, t["file"]), "rb") as fh:
                fh.seek(t["offset"] + e * per)
                ref = np.frombuffer(fh.read(per), np.uint8)
            if not np.array_equal(buf[o:o + per], ref):
                raise SystemExit(f"MISMATCH layer {layer} expert {e} at part offset {o}")
    os.close(fd)
    print(f"verify: {n} random records equal to the shards")


if __name__ == "__main__":
    model_dir, out_dir = sys.argv[1], sys.argv[2]
    nv = int(sys.argv[sys.argv.index("--verify") + 1]) if "--verify" in sys.argv else 0
    if "--verify-only" not in sys.argv:
        repack(model_dir, out_dir)
    if nv:
        verify(model_dir, out_dir, nv)
