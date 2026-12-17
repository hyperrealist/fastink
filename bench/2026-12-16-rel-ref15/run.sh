#!/bin/zsh
# usage: zsh run.sh ARM DEPTH GEN RUN [TOKENS]
#   ARM S: stock_gen.py (stock mlx-vlm 0.8.3 stream_generate) -> raw/RUN/S_DEPTH.jsonl
#   ARM L: ref_driver.py (the layer-streamed stock reference) -> raw/RUN/L_DEPTH.jsonl, teacher-forcing TOKENS (default
#          raw/RUN/S_DEPTH.jsonl, the stock arm's tokens)
# One model process (via q4_run.py) and memwatch (swap +0.5 GB, or under 1 GB available for 3 s, stops it). Start gate:
# available memory >= 25.2 GiB after dropcache.py, waiting up to 600 s (rel-e2 run_b.sh's one(), unchanged apart from
# the paths and the env). Stock's default MLX buffer limits: no MLX_ or Q4_ variable passes through.
set -u
REPO=${0:A:h:h:h}; cd $REPO   # the repository root
ENG=$REPO/bench/2026-12-05-engines; B=$REPO/bench/2026-12-16-rel-ref15; E0=$REPO/bench/2026-12-14-q4-f16eng/e0
ARM=$1; DEPTH=$2; GEN=$3; OUT=$B/raw/$4
AV() { vm_stat | /usr/bin/awk '/page size of/ {ps=$8} /Pages free|Pages inactive|Pages speculative|Pages purgeable/ {gsub("\\.","",$NF); n+=$NF} END {printf "%.1f", n*ps/2^30}'; }
mkdir -p $OUT
case $ARM in
  S) SCR=stock_gen.py; ARGS=(--depth $DEPTH --gen $GEN --out $OUT/S_$DEPTH.jsonl) ;;
  L) SCR=ref_driver.py; TOK=${5:-$OUT/S_$DEPTH.jsonl}; [[ -f $TOK ]] || { echo "no tokens file $TOK"; exit 3; }
     ARGS=(--depth $DEPTH --gen $GEN --tokens $TOK --out $OUT/L_$DEPTH.jsonl) ;;
  *) echo "ARM must be S or L"; exit 3 ;;
esac
pgrep -fl "[q]4_run.py|[s]ampler.py|[m]emwatch.py|[l]lama-server|[f]astink.server" && { echo "another bench or model process is running: not starting"; exit 3; }
PYTHONDONTWRITEBYTECODE=1 $REPO/.venv-qwen4/bin/python -I $E0/dropcache.py
for i in {1..300}; do (( $(AV | tr -d .) >= 252 )) && break; /bin/sleep 2; done
echo "$(date -u +%T) available $(AV) GB; $(pmset -g batt | head -1); lowpower $(pmset -g | /usr/bin/awk '/lowpowermode/ {print $2}'); disk free $(df -g /System/Volumes/Data | /usr/bin/awk 'NR==2 {print $4}') GB"
(( $(AV | tr -d .) >= 252 )) || { echo "under 25.2 GB available: not starting"; exit 3; }
PAT="2026-12-16-rel-ref15/$SCR" nohup /usr/bin/python3 -I $ENG/memwatch.py $OUT/mem_${ARM}_$DEPTH.jsonl > $OUT/memwatch.log 2>&1 &
/bin/sleep 3
echo "$(date -u +%T) start $ARM $DEPTH gen $GEN $SCR; swap $(sysctl -n vm.swapusage); swapouts $(vm_stat | /usr/bin/grep Swapouts)"
env -u MLX_MAX_OPS_PER_BUFFER -u MLX_MAX_MB_PER_BUFFER -u Q4_TRACE -u Q4_F16_STAGED -u Q4_OVERLAY HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  $REPO/.venv-qwen4/bin/python -u scripts/q4_run.py $B/$SCR "${ARGS[@]}" < /dev/null > $OUT/out.log 2>&1
rc=$?
echo "$(date -u +%T) exit $rc; swap $(sysctl -n vm.swapusage); swapouts $(vm_stat | /usr/bin/grep Swapouts)"
/bin/sleep 3; pkill -f "memwatch.py $OUT/mem_${ARM}_$DEPTH.jsonl"; /bin/sleep 2
/usr/bin/python3 -I $ENG/memsum.py ${ARM}_$DEPTH $OUT/mem_${ARM}_$DEPTH.jsonl
{ echo "--- $ARM $DEPTH out.log (model process)"; cat $OUT/out.log; } >> $OUT/runlog.txt; rm -f $OUT/out.log $OUT/memwatch.log
pgrep -fl "[q]4_run.py" && echo STILL RUNNING || echo "no model process left"
find $REPO/fastq4 $REPO/bench -name __pycache__ -type d -prune -exec rm -rf {} +
exit $rc
