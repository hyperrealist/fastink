#!/bin/zsh
# usage: run.sh ARM RUN TESTS...   (ARM: vlm | vlm_ds | fink; RUN names the output files)
# The README decode comparison with mlx-vlm at its best (its own DSpark drafter). Same checks and watchdogs as
# bench/2026-12-06-qwen4-inkling/run_ink.sh, from which this is copied: no other model process, >= 50% memory free,
# >= 8 GB disk; memwatch.py stops a server that swaps 3 GB, has under 1 GB available or fills the disk;
# fastink.telemetry at 1 Hz. Always stops the server and verifies the stop.
#   vlm      mlx-vlm 0.8.1 on MLX 0.32.5 (.venv: the version the README measured), models/mlx4, no drafter
#   vlm_ds   the same plus mlx-vlm's own Inkling 2 DSpark drafter (models/dspark-vlm, split from the model
#            release's mtp.safetensors with mlx_vlm.split_mtp), --draft-block-size 4
#   fink     fastink from the perf worktree (fastink/ identical to the README's 4bbd0f5), DFlash2, README settings
# NOTE: never edit this file while a run is using it (zsh reads the script as it goes).
set -u
REPO=$PWD; HERE=${0:A:h}; ENG=$REPO/bench/2026-12-05-engines
[[ -f $ENG/memwatch.py ]] || { echo "run from the repository root"; exit 1; }
WT=${WT:-$REPO/../local_llm-wt/perf}; WT=${WT:A}
OUT=${OUT:-$REPO/bench/tmp/mlxds}; mkdir -p $OUT/server
ARM=$1; RUN=$2; shift 2; TESTS=("$@")
VPY=$REPO/.venv/bin/python; TPY=$REPO/.venv/bin/python
MODELPAT="llama-server|mlx_vlm.server|fastink.server|decode_ladder.py|profile_decode.py|q4_bench.py|q4_profile.py|q4_breakdown.py|width_cost.py|toy.py"
case $ARM in
  vlm|vlm_ds)
    PORT=8096; MODEL=models/mlx4; PAT="mlx_vlm.server --model models/mlx4"
    CMD=(env HF_HUB_OFFLINE=1 $VPY -m mlx_vlm.server --model models/mlx4 --host 127.0.0.1 --port $PORT)
    if [[ $ARM == vlm_ds ]]; then
      CMD+=(--draft-model models/dspark-vlm --draft-kind dflash --draft-block-size 4)
    fi;;
  fink)
    PORT=8093; MODEL=local; PAT="fastink.server --model models/mlx4 --port 8093"
    git -C $WT diff --quiet HEAD -- fastink || { echo "worktree $WT has changes in fastink/"; exit 1; }
    FI=(.venv/bin/python -m fastink.server --model models/mlx4 --port $PORT --cache-dir $OUT/cache_$RUN
        --disk-cache-gb 1)
    CMD=(zsh -c "cd $WT && export PYTHONPATH=. && exec ${FI[*]}");;
  *) echo "unknown arm $ARM"; exit 1;;
esac

log() { echo "$(date +%T) $*" | tee -a $OUT/run.log; }
if pgrep -f "$MODELPAT" >/dev/null; then log "REFUSING: a model process is running"; pgrep -fl "$MODELPAT"; exit 1; fi
free_pct=$(memory_pressure | /usr/bin/sed -n 's/.*free percentage: \([0-9]*\)%.*/\1/p')
disk_gb=$(df -g /System/Volumes/Data | awk 'NR==2 {print $4}')
(( free_pct >= 50 )) || { log "REFUSING: memory free ${free_pct}%"; exit 1; }
(( disk_gb >= 8 )) || { log "REFUSING: disk free ${disk_gb} GB"; exit 1; }

stop_server() {
  pkill -f "$PAT"
  for i in {1..20}; do /bin/sleep 1; pgrep -f "$PAT" >/dev/null || break; done
  if pgrep -f "$PAT" >/dev/null; then pkill -9 -f "$PAT"; log "$RUN: needed kill -9"; /bin/sleep 2; fi
  pgrep -fl "$PAT" && log "$RUN: STILL RUNNING" || log "$RUN: stopped, no process left"
  /bin/sleep 3; kill $TELE 2>/dev/null
  for i in {1..10}; do pgrep -f "memwatch.py $OUT/server/mem_$RUN.jsonl" >/dev/null || break; /bin/sleep 1; done
  pkill -f "memwatch.py $OUT/server/mem_$RUN.jsonl"
  rm -rf $OUT/cache_$RUN
  vm_stat | /usr/bin/grep "wired down"; sysctl -n vm.swapusage
  /usr/bin/python3 -I $ENG/memsum.py $RUN $OUT/server/mem_$RUN.jsonl | tee -a $OUT/run.log
}
trap stop_server EXIT
trap 'exit 1' INT TERM

log "$RUN: start ($ARM; memory free ${free_pct}%, disk ${disk_gb} GB; swap $(sysctl -n vm.swapusage | awk '{print $6}'))"
log "$RUN: ${CMD[*]}"
nohup env PYTHONPATH=$REPO $TPY -m fastink.telemetry $OUT/server/power_$RUN > $OUT/server/power_$RUN.log 2>&1 &
TELE=$!
nohup "${CMD[@]}" > $OUT/server/server_$RUN.log 2>&1 &
PAT="$PAT" nohup /usr/bin/python3 -I $ENG/memwatch.py $OUT/server/mem_$RUN.jsonl > $OUT/server/memwatch_$RUN.log 2>&1 &
/bin/sleep 1; pgrep -f "$PAT" | /usr/bin/grep -q -w $$ && { log "pattern matches the runner"; exit 1; }
t0=$(date +%s); ready=0
for i in {1..300}; do
  /bin/sleep 2
  pgrep -f "$PAT" >/dev/null || { log "$RUN: server exited"; tail -20 $OUT/server/server_$RUN.log; exit 1; }
  code=$(curl -s -o /dev/null -w '%{http_code}' -m 120 http://127.0.0.1:$PORT/v1/chat/completions \
    -H 'content-type: application/json' \
    -d '{"model":"'$MODEL'","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"temperature":0}')
  if [[ $code == 200 ]]; then ready=1; break; fi
done
(( ready )) || { log "$RUN: never became ready"; exit 1; }
log "$RUN: ready after $(( $(date +%s) - t0 )) s"
PYTHONPATH=. $TPY -u tools/engine_compare.py --port $PORT --model $MODEL --label $RUN --out $OUT/server/cmp_$RUN.jsonl \
  warm "${TESTS[@]}" 2>&1 \
  | /usr/bin/grep --line-buffered -v -E "PyTorch was not found|Token indices sequence length" | tee $OUT/server/log_$RUN.txt
log "$RUN: done"
