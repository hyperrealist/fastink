#!/bin/zsh
# usage: zsh smoke.sh RUN      v0.0.1 smoke (README section 2.1): the public launcher serve_q4.sh on port 8091,
# client_smoke.py's four requests, then SIGTERM. Launcher rules as rel-e2 run_b.sh: one model process, dropcache, the
# 25.2 GiB start gate, memwatch (+0.5 GB swap stops it).
set -u
REPO=${0:A:h:h:h}; cd $REPO   # the repository root
ENG=$REPO/bench/2026-12-05-engines; B=$REPO/bench/2026-12-17-rel-v001; E0=$REPO/bench/2026-12-14-q4-f16eng/e0
OUT=$B/raw/$1
AV() { vm_stat | /usr/bin/awk '/page size of/ {ps=$8} /Pages free|Pages inactive|Pages speculative|Pages purgeable/ {gsub("\\.","",$NF); n+=$NF} END {printf "%.1f", n*ps/2^30}'; }
mkdir -p $OUT
pgrep -fl "[q]4_run.py|[s]ampler.py|[m]emwatch.py|[l]lama-server|[f]astink.server" && { echo "another bench or model process is running: not starting"; exit 3; }
PYTHONDONTWRITEBYTECODE=1 $REPO/.venv-qwen4/bin/python -I $E0/dropcache.py
for i in {1..300}; do (( $(AV | tr -d .) >= 252 )) && break; /bin/sleep 2; done
echo "$(date -u +%T) available $(AV) GB; $(pmset -g batt | head -1); disk free $(df -g /System/Volumes/Data | /usr/bin/awk 'NR==2 {print $4}') GB"
(( $(AV | tr -d .) >= 252 )) || { echo "under 25.2 GB available: not starting"; exit 3; }
PAT="fastink.server_q4" nohup /usr/bin/python3 -I $ENG/memwatch.py $OUT/mem.jsonl > $OUT/memwatch.log 2>&1 &
/bin/sleep 2
echo "$(date -u +%T) start; swapouts $(vm_stat | /usr/bin/grep Swapouts)"
env PYTHONDONTWRITEBYTECODE=1 zsh $REPO/serve_q4.sh --port 8091 > $OUT/server.log 2>&1 &
SP=$!
for i in {1..300}; do /usr/bin/grep -q "^serving" $OUT/server.log && break; /bin/sleep 1; done
echo "$(date -u +%T) $(/usr/bin/grep -E '^loaded|^serving' $OUT/server.log | tr '\n' ' ')"
/usr/bin/python3 -I $B/client_smoke.py http://127.0.0.1:8091 $OUT/client.jsonl > $OUT/client.log 2>&1; echo "client rc $?"
kill -TERM $(pgrep -f "[f]astink.server_q4 --elastic --max-ctx 524288 --port 8091") 2>/dev/null
for i in {1..30}; do pgrep -qf "[f]astink.server_q4" || break; /bin/sleep 1; done
pgrep -fl "[f]astink.server_q4" && echo "SERVER STILL RUNNING" || echo "server stopped"
echo "$(date -u +%T) end; swapouts $(vm_stat | /usr/bin/grep Swapouts)"
/bin/sleep 2; pkill -f "memwatch.py $OUT/mem.jsonl"; /bin/sleep 1
/usr/bin/python3 -I $ENG/memsum.py SMOKE $OUT/mem.jsonl
{ echo "--- server.log"; cat $OUT/server.log; echo "--- client.log"; cat $OUT/client.log; } >> $OUT/runlog.txt; rm -f $OUT/server.log $OUT/client.log $OUT/memwatch.log
find $REPO/fastq4 $REPO/bench $REPO/fastink $REPO/scripts -name __pycache__ -type d -prune -exec rm -rf {} +
