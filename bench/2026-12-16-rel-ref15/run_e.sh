#!/bin/zsh
# usage: zsh run_e.sh DEPTH GEN RUN      (stage B: the release engine's arm, eng_h16.py -> raw/RUN/E_DEPTH.jsonl)
# As run.sh, with the release server's environment (rel-e2 run_b.sh's: buffer limits 100000, QSALEN, IDXTAIL,
# IDXDROP) in place of stock's defaults.
# One model process (via q4_run.py) and memwatch (swap +0.5 GB, or under 1 GB available for 3 s, stops it). Start gate:
# available memory >= 25.2 GiB after dropcache.py, waiting up to 600 s (rel-e2 run_b.sh's one(), unchanged apart from
# the paths and the env).
set -u
REPO=${0:A:h:h:h}; cd $REPO   # the repository root
ENG=$REPO/bench/2026-12-05-engines; B=$REPO/bench/2026-12-16-rel-ref15; E0=$REPO/bench/2026-12-14-q4-f16eng/e0
DEPTH=$1; GEN=$2; OUT=$B/raw/$3; ARM=E; SCR=eng_h16.py
AV() { vm_stat | /usr/bin/awk '/page size of/ {ps=$8} /Pages free|Pages inactive|Pages speculative|Pages purgeable/ {gsub("\\.","",$NF); n+=$NF} END {printf "%.1f", n*ps/2^30}'; }
mkdir -p $OUT
ARGS=(--depth $DEPTH --gen $GEN --out $OUT/E_$DEPTH.jsonl)
pgrep -fl "[q]4_run.py|[s]ampler.py|[m]emwatch.py|[l]lama-server|[f]astink.server" && { echo "another bench or model process is running: not starting"; exit 3; }
PYTHONDONTWRITEBYTECODE=1 $REPO/.venv-qwen4/bin/python -I $E0/dropcache.py
for i in {1..300}; do (( $(AV | tr -d .) >= 252 )) && break; /bin/sleep 2; done
echo "$(date -u +%T) available $(AV) GB; $(pmset -g batt | head -1); lowpower $(pmset -g | /usr/bin/awk '/lowpowermode/ {print $2}'); disk free $(df -g /System/Volumes/Data | /usr/bin/awk 'NR==2 {print $4}') GB"
(( $(AV | tr -d .) >= 252 )) || { echo "under 25.2 GB available: not starting"; exit 3; }
PAT="2026-12-16-rel-ref15/$SCR" nohup /usr/bin/python3 -I $ENG/memwatch.py $OUT/mem_${ARM}_$DEPTH.jsonl > $OUT/memwatch.log 2>&1 &
/bin/sleep 3
echo "$(date -u +%T) start $ARM $DEPTH gen $GEN $SCR; swap $(sysctl -n vm.swapusage); swapouts $(vm_stat | /usr/bin/grep Swapouts)"
env -u Q4_TRACE -u Q4_F16_STAGED -u Q4_OVERLAY HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  MLX_MAX_OPS_PER_BUFFER=100000 MLX_MAX_MB_PER_BUFFER=100000 Q4_QSALEN_BRANCH=0 Q4_QSALEN_TPL=2048 Q4_IDXTAIL=1 Q4_IDXDROP=1 \
  $REPO/.venv-qwen4/bin/python -u scripts/q4_run.py $B/$SCR "${ARGS[@]}" < /dev/null > $OUT/out.log 2>&1
rc=$?
echo "$(date -u +%T) exit $rc; swap $(sysctl -n vm.swapusage); swapouts $(vm_stat | /usr/bin/grep Swapouts)"
/bin/sleep 3; pkill -f "memwatch.py $OUT/mem_${ARM}_$DEPTH.jsonl"; /bin/sleep 2
/usr/bin/python3 -I $ENG/memsum.py ${ARM}_$DEPTH $OUT/mem_${ARM}_$DEPTH.jsonl
{ echo "--- $ARM $DEPTH out.log (model process)"; cat $OUT/out.log; } >> $OUT/runlog.txt; rm -f $OUT/out.log $OUT/memwatch.log
pgrep -fl "[q]4_run.py" && echo STILL RUNNING || echo "no model process left"
find $REPO/fastq4 $REPO/bench -name __pycache__ -type d -prune -exec rm -rf {} +
exit $rc
