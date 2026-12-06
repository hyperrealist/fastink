#!/bin/zsh
# mlx-vlm's own generate command (no server, no continuous batching) on the same long:N:SALT prompts as
# engine_compare.py, temperature 0, 256 tokens. Shows whether the server's speed is the server or mlx-vlm.
# usage: cli_check.sh TAG N:SALT ...   (one model process at a time; run only from run_engine.sh)
set -u
REPO=${REPO:-$PWD}; T=${T:-$REPO/bench/tmp}; TAG=$1; shift
cd $REPO
for ns in "$@"; do
  n=${ns%%:*}; salt=${ns##*:}; f=$T/cmp/prompt_${TAG}_${n}_${salt}.txt
  # the same text as engine_compare.py's corpus_text(n, salt) + its question
  HF_HUB_OFFLINE=1 PYTHONPATH=. .venv/bin/python - $n $salt $f <<'PY'
import glob, sys
from transformers import AutoTokenizer
from tools.cc_prompts import SITE
n, salt, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
tok = AutoTokenizer.from_pretrained("models/mlx4")
files = sorted(glob.glob(SITE + "**/*.py", recursive=True))
c = tok.encode("\n\n".join(open(f).read() for f in files), add_special_tokens=False)
off = (salt * 7919 * 13) % (len(c) - n)
open(out, "w").write(tok.decode(c[off:off + n - 40]) + "\n\nDescribe in detail what the code above does.")
PY
  echo "== long:$n:$salt $(date +%T)"
  HF_HUB_OFFLINE=1 .venv/bin/python -m mlx_vlm.generate --model models/mlx4 --prompt "$(cat $f)" \
      --max-tokens 256 --temperature 0 --verbose 2>&1 | /usr/bin/grep -E "^(Prompt: [0-9]+ tokens|Generation:|Peak memory:)|Traceback|^[A-Za-z.]*Error: " | cut -c1-200
  rm -f $f
  /bin/sleep 5
done
