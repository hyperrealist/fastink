"""Where the engine's data files are: the rt8_lmap expert predictor for the pool gear (fitted and frozen in
bench/2026-12-12-q4-fctl) and its prior tables (bench/2026-12-14-q4-f16eng, e2). Same bytes wherever they sit: each
file's SHA-256 is fixed here, and offload2.load_rt checks the three arrays files against it before use.

An install keeps them in models/qwen4-predictor (scripts/pack_predictor.py writes that folder from the frozen files,
with a manifest). This repository also finds them in the bench folders they were frozen in. The packed folder wins
when it holds the file.

    predictor(tables=None) -> the dict offload2.load_rt and the server take (ridge, lmap, tables, sha, alpha, mode)
    verify() -> [(name, path, problem)] for missing or changed files (empty when all are present and match)
"""
import hashlib
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACK = os.path.join(REPO, "models", "qwen4-predictor")
_FCTL = "bench/2026-12-12-q4-fctl/freeze"

# name: (file name in the pack, path in this repository, SHA-256)
FILES = {
    "ridge": ("pf_ridge_tab_all.npz", f"{_FCTL}/models/pf_ridge_tab_all.npz",
              "992241bcbe36c29e45057279b05d3498868cfb96bb9aba2b0c2024559193d8ef"),
    "lmap": ("pf_lmap_all.npz", f"{_FCTL}/models/pf_lmap_all.npz",
             "56daa018d3c697e11b295152e2e795e5b52e5a1d4e6c0b1d97541e64bb2da9ca"),
    "tables": ("tables_prior.npz", "bench/2026-12-14-q4-f16eng/e2/inputs/tables_prior.npz",
               "f30cc6b27590c761812eede73556114b21db06435eb67d7c91c889ef35361f3c"),
    "fit": ("pf_fit.json", f"{_FCTL}/pf_fit.json",
            "c918f6eaababc4eafa0f7676bea04643701eebb361b1f6060e23598d48b2814d"),
}


def path(name):
    """The file for `name`: in the pack if it is there, else where it was frozen."""
    fname, rel, _ = FILES[name]
    p = os.path.join(PACK, fname)
    return p if os.path.exists(p) else os.path.join(REPO, rel)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def predictor(tables=None):
    """The rt8_lmap predictor's files, their SHA-256 (checked by offload2.load_rt) and the fitted alphas. `tables`
    replaces the prior tables' path (its hash must still match)."""
    ridge, lmap, tab = path("ridge"), path("lmap"), tables or path("tables")
    fit = path("fit")
    if sha256(fit) != FILES["fit"][2]:
        raise RuntimeError(f"assets: {fit} does not match its SHA-256")
    alpha = {int(k): float(v) for k, v in json.load(open(fit))["pf"]["lmap_all_alpha"].items()}
    sha = {ridge: FILES["ridge"][2], lmap: FILES["lmap"][2], tab: FILES["tables"][2]}
    return {"ridge": ridge, "lmap": lmap, "tables": tab, "sha": sha, "alpha": alpha, "mode": "rt8_lmap"}


def verify():
    bad = []
    for name, (_, _, want) in FILES.items():
        p = path(name)
        if not os.path.exists(p):
            bad.append((name, p, "missing"))
        elif sha256(p) != want:
            bad.append((name, p, "differs"))
    return bad
