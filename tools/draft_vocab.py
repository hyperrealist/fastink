"""Build fastink/draft_vocab.npy: the drafter's vocab ranking (draft.SUB, HARDWARE.md "Draft vocab").

Counts tokens over the .py / .md / .rst / .txt files of the venv's site-packages (mlx_vlm, mlx_lm and
mlx_audio left out), then saves the ids seen at least once, most frequent first (ties: lower id first),
int32. ~8k files, ~48M tokens, ~46k distinct ids; CPU only, a few minutes.

usage: PYTHONPATH=. python tools/draft_vocab.py [out=fastink/draft_vocab.npy]"""
import glob, sys
import numpy as np
from transformers import AutoTokenizer

out = sys.argv[1] if len(sys.argv) > 1 else "fastink/draft_vocab.npy"
tok = AutoTokenizer.from_pretrained("models/mlx4")
SP = f"{sys.prefix}/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
skip = ("mlx_vlm", "mlx_lm", "mlx_audio")
files = [f for ext in ("py", "md", "rst", "txt") for f in glob.glob(f"{SP}/**/*.{ext}", recursive=True)
         if f[len(SP) + 1:].split("/")[0] not in skip]
cnt = np.zeros(len(tok) + 4096, np.int64)
ntok, texts = 0, []


def flush():
    global ntok, texts
    for ids in tok(texts, add_special_tokens=False)["input_ids"]:
        np.add.at(cnt, ids, 1)
        ntok += len(ids)
    texts = []


for f in files:
    try:
        texts.append(open(f, encoding="utf-8").read())
    except (UnicodeDecodeError, OSError):
        continue
    if len(texts) >= 256:
        flush()
flush()
rank = np.argsort(-cnt * (len(cnt) + 1) + np.arange(len(cnt)), kind="stable")
n = int((cnt > 0).sum())
np.save(out, rank[:n].astype(np.int32))
print(f"{len(files)} files, {ntok / 1e6:.1f}M tokens, {n} distinct ids -> {out}")
