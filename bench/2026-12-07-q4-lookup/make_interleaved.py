"""Make models/qwen4-ext-il: models/qwen4-ext with the n-gram table in mlx-vlm 0.8.3's own interleaved layout.

mlx-vlm's `materialize_interleaved_ple_store` (qwen4_exp/ple_storage.py) writes one 80-byte record per row
(64 B packed weights, 8 B scales, 8 B biases, the layout `QuantizedMMapNGramEmbedding` reads with
layout "interleaved_q4"), so a row is one read instead of three (the "safetensors_ranges" layout keeps each kind
in its own byte range). The bytes are copies, so lookups give the same rows; `--verify` checks every row.

The new folder holds hard links to every file of models/qwen4-ext except ple-store.json (a new file, written
by mlx-vlm), plus the row file ple-q4.rows (160,003,584 x 80 B = 12.8 GB). Nothing in models/qwen4-ext or
models/qwen4-oq4e-mtp is written. Run from the repository root with .venv-qwen4 (CPU only, no model loaded).

usage: .venv-qwen4/bin/python bench/2026-12-07-q4-lookup/make_interleaved.py [--make] [--verify]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

SRC, DST, MODEL = Path("models/qwen4-ext"), Path("models/qwen4-ext-il"), Path("models/qwen4-oq4e-mtp")
ap = argparse.ArgumentParser()
ap.add_argument("--make", action="store_true")
ap.add_argument("--verify", action="store_true")
args = ap.parse_args()

if args.make:
    from mlx_vlm.models.qwen4_exp.ple_storage import materialize_interleaved_ple_store
    if DST.exists():
        sys.exit(f"{DST} exists")
    DST.mkdir()
    for f in sorted(SRC.iterdir()):
        if f.name != "ple-store.json":
            os.link(f, DST / f.name)
    t = time.time()
    m = materialize_interleaved_ple_store(MODEL, DST / "ple-store.json", data_file="ple-q4.rows", cache_rows=0)
    print(f"made {DST / 'ple-q4.rows'} in {time.time() - t:.0f} s: {json.dumps(m)}", flush=True)

if args.verify:
    ranges = json.load(open(SRC / "ple-store.json"))
    il = json.load(open(DST / "ple-store.json"))
    assert il["layout"] == "interleaved_q4" and il["row_stride"] == 80 and il["row_count"] == ranges["row_count"]
    rows = np.memmap(DST / il["data_file"], dtype=np.uint8, mode="r", shape=(il["row_count"], 80))
    root = (SRC / ranges["source_root"]).resolve()
    t, bad, n = time.time(), 0, 0
    for sh in ranges["shards"]:
        a, c = sh["row_start"], sh["row_count"]
        parts = []
        for name, nb in (("weight", 64), ("scales", 8), ("biases", 8)):
            d = sh[name]
            parts.append((np.memmap(root / d["file"], dtype=np.uint8, mode="r", offset=d["offset"], shape=(c, nb)), nb))
        for s in range(0, c, 262144):
            e = min(s + 262144, c)
            got = rows[a + s:a + e]
            o = 0
            for mm, nb in parts:
                bad += int(np.count_nonzero(np.any(got[:, o:o + nb] != mm[s:e], axis=1)))
                o += nb
        n += c
        del parts
    print(f"verify: {n} rows, {bad} differ, {time.time() - t:.0f} s", flush=True)
    sys.exit(1 if bad or n != il["row_count"] else 0)
