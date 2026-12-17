#!/bin/zsh
# usage: WENV=<clean env> WHOME=<scratch folder> [EXTRA_DROP=<path>:<path>] zsh run.sh ARM RUN CLIENT
#   ARM wheel|checkout, CLIENT smoke|retry|verify (README.md here).
# rel-v001's smoke.sh / rt.sh with the launcher as an argument:
#   wheel: the installed `fastink serve` of $WENV, run from $WHOME with FASTINK_MODELS = this checkout's models folder
#     and FASTINK_HOME = $WHOME/.fastink;
#   checkout: serve_q4.sh.
# Same rules: one model process, dropcache, the 25.2 GiB start gate, memwatch (+0.5 GB swap stops it). The process
# pattern is "fastink serve --port 8091": v0.0.1's scripts matched fastink.server_q4, which the new command lines no
# longer name.
set -u
REPO=${0:A:h:h:h}; cd $REPO   # the repository root
ENG=$REPO/bench/2026-12-05-engines; B=${0:A:h}; REL=$REPO/bench/2026-12-17-rel-v001; E0=$REPO/bench/2026-12-14-q4-f16eng/e0
ARM=$1; OUT=$B/raw/$2; KIND=$3
: ${WENV:?set WENV}; : ${WHOME:?set WHOME}
WENVV=(env PYTHONDONTWRITEBYTECODE=1 FASTINK_MODELS=$REPO/models FASTINK_HOME=$WHOME/.fastink)
PATN="fastink serve --port 8091"
# Amendment 3: the server's processes, without pgrep's own (memwatch polls with pgrep -f "$PATN" every second)
SRV() { ps -axo pid=,command= | /usr/bin/grep -E "^ *[0-9]+ [^ ]*python[^ ]* ([^ ]*/fastink|-m fastink) serve --port 8091"; }
AV() { vm_stat | /usr/bin/awk '/page size of/ {ps=$8} /Pages free|Pages inactive|Pages speculative|Pages purgeable/ {gsub("\\.","",$NF); n+=$NF} END {printf "%.1f", n*ps/2^30}'; }
mkdir -p $OUT
pgrep -fl "[q]4_run.py|[s]ampler.py|[m]emwatch.py|[l]lama-server|[f]astink.server|[f]astink serve" && { echo "another bench or model process is running: not starting"; exit 3; }
if [[ $KIND == verify ]]; then
  t=$(date +%s)
  (cd $WHOME && $WENVV $WENV/bin/fastink prepare verify) > $OUT/runlog.txt 2>&1; echo "verify rc $?" >> $OUT/runlog.txt
  echo "wall $(( $(date +%s) - t )) s" >> $OUT/runlog.txt; tail -3 $OUT/runlog.txt; exit 0
fi
PYTHONDONTWRITEBYTECODE=1 $REPO/.venv-qwen4/bin/python -I $E0/dropcache.py
# Amendment 1 (README): also the model files (models/ may be a symlink, which dropcache.py's walk does not follow) and
# the colon-separated EXTRA_DROP paths (files or folders). Read-only invalidation (fastq4.pagecache.drop); nothing is
# written.
PYTHONDONTWRITEBYTECODE=1 $REPO/.venv-qwen4/bin/python -I - $REPO ${EXTRA_DROP:-} <<'PY'
import os, sys
sys.path.insert(0, sys.argv[1])
from fastq4 import pagecache
roots = [os.path.realpath(os.path.join(sys.argv[1], "models"))] + [r for r in (sys.argv[2:] or [""])[0].split(":") if r]
ps = []
for r in roots:
    ps += [r] if os.path.isfile(r) else [os.path.join(d, f) for d, _, fs in os.walk(r) for f in fs]
n, b, s = pagecache.drop([p for p in ps if os.path.isfile(p) and not os.path.islink(p)])
print(f"dropcache (models, EXTRA_DROP: {len(roots) - 1} paths): {n} files, {b / 1e9:.1f} GB mapped, {s:.1f} s")
PY
for i in {1..300}; do (( $(AV | tr -d .) >= 252 )) && break; /bin/sleep 2; done
echo "$(date -u +%T) available $(AV) GB; $(pmset -g batt | head -1); disk free $(df -g /System/Volumes/Data | /usr/bin/awk 'NR==2 {print $4}') GB"
(( $(AV | tr -d .) >= 252 )) || { echo "under 25.2 GB available: not starting"; exit 3; }
PAT="$PATN" nohup /usr/bin/python3 -I $ENG/memwatch.py $OUT/mem.jsonl > $OUT/memwatch.log 2>&1 &
/bin/sleep 2
touch $OUT/.start
echo "$(date -u +%T) start; swapouts $(vm_stat | /usr/bin/grep Swapouts)"
if [[ $ARM == wheel ]]; then
  (cd $WHOME && exec $WENVV $WENV/bin/fastink serve --port 8091) > $OUT/server.log 2>&1 &
else
  env PYTHONDONTWRITEBYTECODE=1 zsh $REPO/serve_q4.sh --port 8091 > $OUT/server.log 2>&1 &
fi
# Amendment 2: stop waiting when the server process has exited (a crash at load waited the full 300 s)
for i in {1..300}; do /usr/bin/grep -q "^serving" $OUT/server.log && break; /bin/sleep 1; pgrep -qf "$PATN" || break; done
echo "$(date -u +%T) $(/usr/bin/grep -E '^loaded|^serving' $OUT/server.log | tr '\n' ' ')"
echo "process: $(SRV)"
/usr/bin/python3 -I $REL/client_$KIND.py http://127.0.0.1:8091 $OUT/client.jsonl > $OUT/client.log 2>&1; echo "client rc $?"
kill -TERM $(pgrep -f "[f]astink serve --port 8091") 2>/dev/null
t=$(date +%s); for i in {1..30}; do SRV > /dev/null || break; /bin/sleep 1; done
SRV && echo "SERVER STILL RUNNING" || echo "server stopped within $(( $(date +%s) - t )) s"
echo "$(date -u +%T) end; swapouts $(vm_stat | /usr/bin/grep Swapouts)"
/bin/sleep 2; pkill -f "memwatch.py $OUT/mem.jsonl"; /bin/sleep 1
/usr/bin/python3 -I $ENG/memsum.py SMOKE $OUT/mem.jsonl
echo "written since start (checkout, models, FASTINK_HOME):"
{ git -C $REPO status --short --untracked-files=all | /usr/bin/grep -v " bench/2026-12-17-pypi/"; find $REPO/models/ -maxdepth 2 -newer $OUT/.start; find $WHOME -newer $OUT/.start -type f; } | sed 's/^/  /'
{ echo "--- server.log"; cat $OUT/server.log; echo "--- client.log"; cat $OUT/client.log; } >> $OUT/runlog.txt; rm -f $OUT/server.log $OUT/client.log $OUT/memwatch.log $OUT/.start
find $REPO/fastq4 $REPO/bench $REPO/fastink $REPO/scripts -name __pycache__ -type d -prune -exec rm -rf {} +
