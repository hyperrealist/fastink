"""Prepare the model folders fastq4 reads, from the published Qwen4-35B-A3B oQ4e model (one-off; CPU only).

    fastink prepare all          every step that has not run yet
    fastink prepare verify       every output against fastq4/qwen4_manifest.json

(in a checkout also .venv-qwen4/bin/python scripts/prepare_qwen4.py STEP). Run it with no model process running.
The folders go to the models folder (fastq4/paths.py: FASTINK_MODELS, else FASTINK_HOME/models, else <checkout>/models
or ~/.fastink/models).

Steps, in order (a step whose output folder exists is skipped; delete the folder to redo it). Each step writes into
<folder>.partial and renames it when it has finished and checked its output, so an interrupted step runs again
(the download resumes; the other steps start over).

  download    mlx-community/Qwen4-35B-A3B-oQ4e-mtp at REVISION -> qwen4-oq4e-mtp (35 GB; huggingface_hub checks each
              file's SHA-256 against the hub's)
  ext         mlx-vlm's prepare_external_ple_model -> qwen4-ext: hard links to shards 3-7 and a manifest of the
              per-layer n-gram table's byte ranges in shards 1-2
  interleave  mlx-vlm's materialize_interleaved_ple_store -> qwen4-ext-il: hard links to qwen4-ext and ple-q4.rows,
              the n-gram table as one 80-byte record per row (160,003,584 rows, 12.8 GB); every row is then compared
              with the source shards (the steps of bench/2026-12-07-q4-lookup/make_interleaved.py, which made the
              folder the results used)
  experts     fastq4.offload_repack -> qwen4-ext-il-experts: experts.bin (40 x 256 records of 1,769,472 B = 18.1 GB,
              the 9 arrays of one expert per record) and layout.json; checks VERIFY_RECORDS random records
  mtp         mlx-vlm's split_qwen4_exp_mtp -> qwen4-mtp: the model's own MTP layer as a separate model (76 tensors,
              487 MiB)

Every step copies bytes; nothing is requantized. Disk: about 67 GB of new data (each step first checks that its
output fits with MARGIN to spare); the rest are hard links, so all folders must be on one filesystem. The source
folder must stay: qwen4-ext reads the n-gram table from its shards 1-2.

`manifest` (maintainers, in a checkout) writes fastq4/qwen4_manifest.json: the SHA-256 and size of every file in the
five folders, each distinct file read once (about 67 GB of reads, a few minutes). Run it and `verify` only with no
model process running: they fill the page cache.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import paths

REPO_ID = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
REVISION = "1818a053e7a73515b84be7661dd628c4db7e375f"
NAMES = {"src": "qwen4-oq4e-mtp", "ext": "qwen4-ext", "il": paths.DEFAULT_MODEL, "experts": paths.EXPERTS,
         "mtp": paths.HEAD}
MANIFEST = Path(paths.MANIFEST)
VERIFY_RECORDS = 2048
MARGIN = 10e9       # bytes left free after a step: macOS needs room for swap files
SKIP = {".cache", "__pycache__"}
# bytes each step writes (the rest are hard links): the files of fastq4/qwen4_manifest.json it creates
NEW = {"download": lambda rel: rel.startswith(NAMES["src"] + "/"),
       "interleave": lambda rel: rel == f"{NAMES['il']}/ple-q4.rows",
       "experts": lambda rel: rel.startswith(NAMES["experts"] + "/"),
       "mtp": lambda rel: rel.startswith(NAMES["mtp"] + "/")}


def folder(key):
    return Path(paths.models()) / NAMES[key]


def _done(p):
    return p.exists() and any(p.iterdir())


def _room(step):
    """Exit before a step whose output would leave less than MARGIN bytes free on the models folder's disk."""
    want = NEW.get(step)
    if want is None:
        return
    need = sum(f["bytes"] for rel, f in json.loads(MANIFEST.read_text())["files"].items() if want(rel))
    root = Path(paths.models())
    probe = next(p for p in (root, *root.parents) if p.exists())
    free = shutil.disk_usage(probe).free
    if free < need + MARGIN:
        sys.exit(f"{step}: needs {need / 1e9:.1f} GB in {root} and {MARGIN / 1e9:.0f} GB to spare; "
                 f"{free / 1e9:.1f} GB free. Free some space or set FASTINK_MODELS to a folder on another disk.")


def _step(key, step, make, resume=False):
    """make(tmp) into <folder>.partial, then rename it to the folder; skipped when the folder holds files."""
    dst = folder(key)
    if _done(dst):
        return print(f"{step}: {dst} exists, skipped")
    tmp = dst.with_name(dst.name + ".partial")
    if tmp.exists() and not resume:
        print(f"{step}: removing the unfinished {tmp}")
        shutil.rmtree(tmp)
    _room(step)
    t = time.time()
    make(tmp)
    if dst.exists():
        dst.rmdir()      # empty (see _done)
    os.rename(tmp, dst)
    print(f"{step}: {dst} in {time.time() - t:.0f} s", flush=True)


def download():
    def make(tmp):
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=REPO_ID, revision=REVISION, local_dir=str(tmp))
    _step("src", "download", make, resume=True)


def ext():
    def make(tmp):
        from mlx_vlm.models.qwen4_exp.ple_storage import prepare_external_ple_model
        prepare_external_ple_model(folder("src"), tmp, cache_rows=0)
    _step("ext", "ext", make)


def interleave():
    def make(tmp):
        from mlx_vlm.models.qwen4_exp.ple_storage import materialize_interleaved_ple_store
        src = folder("ext")
        tmp.mkdir(parents=True)
        for f in sorted(src.iterdir()):
            if f.name != "ple-store.json":
                os.link(f, tmp / f.name)
        m = materialize_interleaved_ple_store(folder("src"), tmp / "ple-store.json", data_file="ple-q4.rows",
                                              cache_rows=0)
        print(f"interleave: {json.dumps(m)}", flush=True)
        n, bad = _check_interleaved(src, tmp)
        if bad:
            sys.exit(f"interleave: {bad} of {n} rows differ from the source shards; run the step again")
    _step("il", "interleave", make)


def _check_interleaved(src, dst):
    """Every row of dst's ple-q4.rows against the three byte ranges it was copied from: (rows, rows that differ)."""
    import numpy as np
    ranges = json.load(open(src / "ple-store.json"))
    il = json.load(open(dst / "ple-store.json"))
    assert il["layout"] == "interleaved_q4" and il["row_stride"] == 80 and il["row_count"] == ranges["row_count"]
    rows = np.memmap(dst / il["data_file"], dtype=np.uint8, mode="r", shape=(il["row_count"], 80))
    root = (src / ranges["source_root"]).resolve()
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
    print(f"interleave: verified {n} rows, {bad} differ, {time.time() - t:.0f} s", flush=True)
    return n, bad + abs(n - il["row_count"])


def experts():
    def make(tmp):
        r = subprocess.run([sys.executable, "-m", "fastq4.offload_repack", str(folder("il")), str(tmp), "--verify",
                            str(VERIFY_RECORDS)], cwd=paths.ROOT)
        if r.returncode:
            sys.exit(f"experts: failed ({r.returncode})")
    _step("experts", "experts", make)


def mtp():
    def make(tmp):
        from mlx_vlm.speculative.drafters.qwen4_exp_mtp.split import split_qwen4_exp_mtp
        split_qwen4_exp_mtp(str(folder("src")), str(tmp))
    _step("mtp", "mtp", make)


def _files():
    """(relative path, absolute path) for every file in the five folders, sorted."""
    models = Path(paths.models())
    out = []
    for key in NAMES:
        for root, dirs, files in os.walk(folder(key)):
            dirs[:] = sorted(x for x in dirs if x not in SKIP)
            for f in sorted(files):
                p = Path(root) / f
                out.append((str(p.relative_to(models)), p))
    return out


def _sha(p, cache):
    st = p.stat()
    key = (st.st_dev, st.st_ino)
    if key not in cache:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            while b := fh.read(1 << 24):
                h.update(b)
        cache[key] = h.hexdigest()
    return cache[key], st.st_size


def _portable(rel, p):
    """EXTERNAL_PLE.json records the source folder's absolute path; hash it with that one field blanked."""
    if p.name != "EXTERNAL_PLE.json":
        return None
    d = json.loads(p.read_text())
    d["source_model"] = ""
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def manifest():
    cache, rows = {}, {}
    t = time.time()
    for rel, p in _files():
        h, n = _sha(p, cache)
        rows[rel] = {"sha256": _portable(rel, p) or h, "bytes": n}
    MANIFEST.write_text(json.dumps({"repo_id": REPO_ID, "revision": REVISION, "files": rows}, indent=1) + "\n")
    print(f"manifest: {len(rows)} files, {len(cache)} distinct, {time.time() - t:.0f} s -> {MANIFEST}")


def verify():
    if not os.path.isdir(paths.models()):
        print(f"verify: no models folder at {paths.models()}; run `fastink prepare all` (FASTINK_MODELS to point "
              f"at another folder)")
        return 1
    want = json.loads(MANIFEST.read_text())["files"]
    have = dict(_files())
    cache, bad = {}, []
    for rel in sorted(set(want) | set(have)):
        if rel not in have or rel not in want:
            bad.append((rel, "missing" if rel not in have else "extra"))
            continue
        h, n = _sha(have[rel], cache)
        h = _portable(rel, have[rel]) or h
        if (h, n) != (want[rel]["sha256"], want[rel]["bytes"]):
            bad.append((rel, "differs"))
    for rel, why in bad:
        print(f"verify: {why}: {rel}")
    print(f"verify: {len(want)} files in {paths.models()}, {len(bad)} problems")
    return 1 if bad else 0


STEPS = {"download": download, "ext": ext, "interleave": interleave, "experts": experts, "mtp": mtp}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fastink prepare", description=__doc__.split("\n")[0],
                                 epilog=f"models folder: {paths.models()}")
    ap.add_argument("step", choices=[*STEPS, "all", "manifest", "verify"])
    a = ap.parse_args(argv)
    if a.step == "all":
        os.makedirs(paths.models(), exist_ok=True)
        for f in STEPS.values():
            f()
        return 0
    if a.step == "manifest":
        manifest()
        return 0
    if a.step == "verify":
        return verify()
    os.makedirs(paths.models(), exist_ok=True)
    STEPS[a.step]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
