#!/bin/zsh
# usage: zsh run_long.sh TOKENS GEN RUN      v0.0.1 long-context run (README section 2.3): longctx.py -> raw/RUN/out.jsonl
# Launcher rules as rel-e2 run_b.sh: one model process, dropcache, the 25.2 GiB start gate, memwatch (+0.5 GB swap
# stops it), the 0.25 s sampler (power, disk), the release environment (as serve_q4.sh / server_q4's defaults).
set -u
REPO=${0:A:h:h:h}; cd $REPO   # the repository root
ENG=$REPO/bench/2026-12-05-engines; CLK=$REPO/bench/2026-12-11-q4-clock; B=$REPO/bench/2026-12-17-rel-v001
E0=$REPO/bench/2026-12-14-q4-f16eng/e0
OUT=$B/raw/$3
AV() { vm_stat | /usr/bin/awk '/page size of/ {ps=$8} /Pages free|Pages inactive|Pages speculative|Pages purgeable/ {gsub("\\.","",$NF); n+=$NF} END {printf "%.1f", n*ps/2^30}'; }
mkdir -p $OUT
pgrep -fl "[q]4_run.py|[s]ampler.py|[m]emwatch.py|[l]lama-server|[f]astink.server" && { echo "another bench or model process is running: not starting"; exit 3; }
PYTHONDONTWRITEBYTECODE=1 $REPO/.venv-qwen4/bin/python -I $E0/dropcache.py
for i in {1..300}; do (( $(AV | tr -d .) >= 252 )) && break; /bin/sleep 2; done
echo "$(date -u +%T) available $(AV) GB; $(pmset -g batt | head -1); lowpower $(pmset -g | /usr/bin/awk '/lowpowermode/ {print $2}'); disk free $(df -g /System/Volumes/Data | /usr/bin/awk 'NR==2 {print $4}') GB"
(( $(AV | tr -d .) >= 252 )) || { echo "under 25.2 GB available: not starting"; exit 3; }
PAT="2026-12-17-rel-v001/longctx.py" nohup /usr/bin/python3 -I $ENG/memwatch.py $OUT/mem.jsonl > $OUT/memwatch.log 2>&1 &
env PYTHONDONTWRITEBYTECODE=1 nohup /usr/sbin/taskpolicy -c background /usr/bin/python3 -I $CLK/sampler.py $OUT/ios.jsonl 0.25 > $OUT/ios.log 2>&1 &
/bin/sleep 3
echo "$(date -u +%T) start $OUT longctx.py --tokens $1 --gen $2; swap $(sysctl -n vm.swapusage); swapouts $(vm_stat | /usr/bin/grep Swapouts)"
env -u Q4_TRACE -u Q4_F16_STAGED -u Q4_OVERLAY HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  MLX_MAX_OPS_PER_BUFFER=100000 MLX_MAX_MB_PER_BUFFER=100000 Q4_QSALEN_BRANCH=0 Q4_QSALEN_TPL=2048 Q4_IDXTAIL=1 Q4_IDXDROP=1 \
  $REPO/.venv-qwen4/bin/python -u scripts/q4_run.py $B/longctx.py --tokens $1 --gen $2 --out $OUT/out.jsonl < /dev/null > $OUT/out.log 2>&1
rc=$?
echo "$(date -u +%T) exit $rc; swap $(sysctl -n vm.swapusage); swapouts $(vm_stat | /usr/bin/grep Swapouts)"
/bin/sleep 3; pkill -f "memwatch.py $OUT/mem.jsonl"; pkill -f "sampler.py $OUT/ios.jsonl"; /bin/sleep 2
/usr/bin/python3 -I $ENG/memsum.py LONG_$1 $OUT/mem.jsonl
{ echo "--- out.log (model process)"; cat $OUT/out.log; } >> $OUT/runlog.txt; rm -f $OUT/out.log $OUT/ios.log $OUT/memwatch.log
pgrep -fl "[q]4_run.py" && echo STILL RUNNING || echo "no model process left"
pgrep -fl "[s]ampler.py" && echo "SAMPLER STILL RUNNING" || echo "no sampler left"
find $REPO/fastq4 $REPO/bench $REPO/fastink $REPO/scripts -name __pycache__ -type d -prune -exec rm -rf {} +
exit $rc
