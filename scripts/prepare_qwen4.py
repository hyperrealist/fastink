"""Prepare the model folders fastq4 reads, from the published Qwen4-35B-A3B oQ4e model (one-off; CPU only).

Run from the repository root with the pinned environment (requirements-qwen4.txt), with no model process running:

    .venv-qwen4/bin/python scripts/prepare_qwen4.py all            # every step that has not run yet
    .venv-qwen4/bin/python scripts/prepare_qwen4.py verify         # every output against scripts/qwen4_manifest.json

Steps, in order (a step whose output folder exists is skipped; delete the folder to redo it):

  download    mlx-community/Qwen4-35B-A3B-oQ4e-mtp at REVISION -> models/qwen4-oq4e-mtp (33 GB; huggingface_hub
              checks each file's SHA-256 against the hub's)
  ext         mlx-vlm's prepare_external_ple_model -> models/qwen4-ext: hard links to shards 3-7 and a manifest of
              the per-layer n-gram table's byte ranges in shards 1-2
  interleave  mlx-vlm's materialize_interleaved_ple_store -> models/qwen4-ext-il: hard links to models/qwen4-ext and
              ple-q4.rows, the n-gram table as one 80-byte record per row (160,003,584 rows, 12.8 GB); --verify
              compares every row with the source shards
  experts     fastq4.offload_repack -> models/qwen4-ext-il-experts: experts.bin (40 x 256 records of 1,769,472 B =
              18.1 GB, the 9 arrays of one expert per record) and layout.json; checks VERIFY_RECORDS random records
  mtp         mlx-vlm's split_qwen4_exp_mtp -> models/qwen4-mtp: the model's own MTP layer as a separate model
              (76 tensors, 487 MiB)

Every step copies bytes; nothing is requantized. Disk: about 64 GB of new data; the rest are hard links, so all folders
must be on one filesystem. The source folder must stay: models/qwen4-ext reads the n-gram table from its shards 1-2.

`manifest` (maintainers) writes scripts/qwen4_manifest.json: the SHA-256 and size of every file in the five folders,
each distinct file read once (about 64 GB of reads, a few minutes). Run it and `verify` only with no model process
running: they fill the page cache.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MODELS = REPO / "models"
REPO_ID = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
REVISION = "1818a053e7a73515b84be7661dd628c4db7e375f"
SRC = MODELS / "qwen4-oq4e-mtp"
EXT = MODELS / "qwen4-ext"
IL = MODELS / "qwen4-ext-il"
EXPERTS = MODELS / "qwen4-ext-il-experts"
MTP = MODELS / "qwen4-mtp"
FOLDERS = (SRC, EXT, IL, EXPERTS, MTP)
MANIFEST = REPO / "scripts" / "qwen4_manifest.json"
VERIFY_RECORDS = 2048
SKIP = {".cache", "__pycache__"}


def _done(p):
    return p.exists() and any(p.iterdir())


def download():
    if _done(SRC):
        return print(f"download: {SRC} exists, skipped")
    from huggingface_hub import snapshot_download
    t = time.time()
    snapshot_download(repo_id=REPO_ID, revision=REVISION, local_dir=str(SRC))
    print(f"download: {REPO_ID}@{REVISION[:12]} in {time.time() - t:.0f} s")


def ext():
    if _done(EXT):
        return print(f"ext: {EXT} exists, skipped")
    from mlx_vlm.models.qwen4_exp.ple_storage import prepare_external_ple_model
    prepare_external_ple_model(SRC, EXT, cache_rows=0)
    print(f"ext: {EXT}")


def interleave():
    if _done(IL):
        return print(f"interleave: {IL} exists, skipped")
    # the same steps as bench/2026-12-07-q4-lookup/make_interleaved.py, which made the folder the results used
    r = subprocess.run([sys.executable, "bench/2026-12-07-q4-lookup/make_interleaved.py", "--make", "--verify"],
                       cwd=REPO)
    if r.returncode:
        sys.exit(f"interleave: failed ({r.returncode})")


def experts():
    if _done(EXPERTS):
        return print(f"experts: {EXPERTS} exists, skipped")
    r = subprocess.run([sys.executable, "-m", "fastq4.offload_repack", str(IL), str(EXPERTS), "--verify",
                        str(VERIFY_RECORDS)], cwd=REPO)
    if r.returncode:
        sys.exit(f"experts: failed ({r.returncode})")


def mtp():
    if _done(MTP):
        return print(f"mtp: {MTP} exists, skipped")
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.split import split_qwen4_exp_mtp
    split_qwen4_exp_mtp(str(SRC), str(MTP))
    print(f"mtp: {MTP}")


def _files():
    """(relative path, absolute path) for every file in the five folders, sorted."""
    out = []
    for d in FOLDERS:
        for root, dirs, files in os.walk(d):
            dirs[:] = sorted(x for x in dirs if x not in SKIP)
            for f in sorted(files):
                p = Path(root) / f
                out.append((str(p.relative_to(MODELS)), p))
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
    print(f"verify: {len(want)} files, {len(bad)} problems")
    sys.exit(1 if bad else 0)


STEPS = {"download": download, "ext": ext, "interleave": interleave, "experts": experts, "mtp": mtp}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=[*STEPS, "all", "manifest", "verify"])
    a = ap.parse_args()
    os.chdir(REPO)
    if a.step == "all":
        for f in STEPS.values():
            f()
    elif a.step == "manifest":
        manifest()
    elif a.step == "verify":
        verify()
    else:
        STEPS[a.step]()
