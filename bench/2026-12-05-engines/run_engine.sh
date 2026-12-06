#!/bin/zsh
# usage: [TAG=name] run_engine.sh LABEL TESTS...  (TAG names the output files; default LABEL)   (engines are defined below, so no server path is in this script's argv)
# Starts one engine, waits until it answers a chat request, runs tools/engine_compare.py, then always stops
# it and verifies the stop (pgrep by pattern empty, wired memory back down).
# Power: fastink's own sampler (python -m fastink.telemetry, committed code, no sudo) runs alongside, 1 Hz.
# NOTE: never edit this file while a run is using it (zsh reads the script as it goes).
set -u
REPO=${REPO:-$PWD}                 # run from the repository root
WT=${WT:-$REPO}                     # fastink ran from a checkout of the committed code
T=${T:-$REPO/bench/tmp}; mkdir -p $T/cmp; HERE=${0:A:h}
LABEL=$1; shift; TESTS=("$@"); TAG=${TAG:-$LABEL}
cd $REPO
# llama.cpp's own benchmark tool on the same GGUF: shows whether llama-server's speed is the server or llama.cpp
if [[ $LABEL == llama_bench ]]; then
  $REPO/src/llama.cpp/build/bin/llama-bench -m $REPO/models/gguf/Mainline_Support/Inkling-2-Mini-UD-Q4_K_M.gguf \
      -p 2048 -n 128 -d 0,8192 -fa off,on -r 3 -o md 2>&1 | /usr/bin/grep -vE "^(load|llama_|print_info|ggml_|\.)" | cut -c1-200
  echo "llama_bench: done $(date +%T)"; exit 0
fi
if [[ $LABEL == mlxvlm_cli ]]; then $HERE/cli_check.sh $TAG "${TESTS[@]}"; echo "mlxvlm_cli: done $(date +%T)"; exit 0; fi
LB=$REPO/src/llama.cpp/build/bin/llama-server; G=$REPO/models/gguf/Mainline_Support
case $LABEL in
  llama*) PORT=8097; PAT="build/bin/llama-server";;
  mlxvlm*) PORT=8096; PAT="mlx_vlm";;
  fastink*) PORT=8093; PAT="fastink.server --model models/mlx4 --port 8093";;
  *) echo "unknown engine $LABEL"; exit 1;;
esac
MODEL=local; [[ $LABEL == mlxvlm* ]] && MODEL=models/mlx4
LLAMA=($LB -m $G/Inkling-2-Mini-UD-Q4_K_M.gguf --host 127.0.0.1 --port $PORT -np 1 -fa on --jinja)
DSPARK=(-md $G/dspark-Inkling-2-Mini-Q8_0.gguf --spec-type draft-dspark --spec-draft-n-max 3 --spec-draft-sampling probabilistic)
case $LABEL in
  llama_plain) CMD=($LLAMA -c 65536);;
  llama_plain_32k) CMD=($LLAMA -c 32768);;
  llama_dspark) CMD=($LLAMA -c 65536 $DSPARK);;
  llama_dspark_32k) CMD=($LLAMA -c 32768 $DSPARK);;
  llama_q8_64k) CMD=($LLAMA -c 65536 -ctk q8_0 -ctv q8_0);;
  llama_plain_96k) CMD=($LLAMA -c 98304);;
  llama_plain_nocram) CMD=($LLAMA -c 65536 -cram 0);;
  llama_dspark_nocram) CMD=($LLAMA -c 32768 -cram 0 $DSPARK);;
  llama_nocram_96k) CMD=($LLAMA -c 98304 -cram 0);;
  llama_q8_nocram) CMD=($LLAMA -c 65536 -cram 0 -ctk q8_0 -ctv q8_0);;
  mlxvlm) CMD=(env HF_HUB_OFFLINE=1 .venv/bin/python -m mlx_vlm.server --model models/mlx4 --host 127.0.0.1 --port $PORT);;
  mlxvlm_ps512) CMD=(env HF_HUB_OFFLINE=1 .venv/bin/python -m mlx_vlm.server --model models/mlx4 --host 127.0.0.1 --port $PORT --prefill-step-size 512);;
  mlxvlm_apc) CMD=(env HF_HUB_OFFLINE=1 APC_ENABLED=1 APC_DISK_PATH=$T/cmp/apc_$TAG APC_DISK_MAX_GB=8 .venv/bin/python -m mlx_vlm.server --model models/mlx4 --host 127.0.0.1 --port $PORT);;
  mlxvlm_apc512) CMD=(env HF_HUB_OFFLINE=1 APC_ENABLED=1 APC_DISK_PATH=$T/cmp/apc_$TAG APC_DISK_MAX_GB=8 .venv/bin/python -m mlx_vlm.server --model models/mlx4 --host 127.0.0.1 --port $PORT --prefill-step-size 512);;
  # fastink runs from $WT, a git worktree checked out at the commit under test
  fastink_plain) CMD=(zsh -c "cd $WT && export PYTHONPATH=. && exec .venv/bin/python -m fastink.server --model models/mlx4 --port $PORT --cache-dir $T/cmp/cache_$TAG --disk-cache-gb 1 --spec-k 0");;
  fastink) CMD=(zsh -c "cd $WT && export PYTHONPATH=. && exec .venv/bin/python -m fastink.server --model models/mlx4 --port $PORT --cache-dir $T/cmp/cache_$TAG --disk-cache-gb 1");;
  *) echo "unknown config $LABEL"; exit 1;;
esac
MODEL=local; [[ $LABEL == mlxvlm* ]] && MODEL=models/mlx4
PPAT="fastink.telemetry $T/cmp/power_$TAG"

free_pct=$(memory_pressure | /usr/bin/sed -n 's/.*free percentage: \([0-9]*\)%.*/\1/p')
swap_used=$(sysctl -n vm.swapusage | /usr/bin/sed -n 's/.*used = \([0-9.]*\)M.*/\1/p')
if pgrep -f "llama-server|mlx_vlm.server|fastink.server" >/dev/null; then
  echo "REFUSING: a model server is already running"; pgrep -fl "llama-server|mlx_vlm.server|fastink.server"; exit 1; fi
if (( free_pct < 50 )); then echo "REFUSING: memory free ${free_pct}%"; exit 1; fi
# A full disk stops swap from growing (macOS then kills processes). Room needed: swap growth up to the watchdog's
# 3 GB, plus mlx-vlm's prefix cache on disk (APC_DISK_MAX_GB=8). Wait up to an hour for it rather than skip the run.
need=8; [[ $LABEL == mlxvlm_apc* ]] && need=14
for i in {1..61}; do
  disk_gb=$(df -g /System/Volumes/Data | awk 'NR==2 {print $4}')
  (( disk_gb >= need )) && break
  (( i == 61 )) && { echo "REFUSING: disk free ${disk_gb} GB, need ${need}"; exit 1; }
  (( i == 1 )) && echo "WAITING: disk free ${disk_gb} GB, need ${need}"
  /bin/sleep 60
done

stop_engine() {
  pkill -f "$PAT"
  for i in {1..20}; do /bin/sleep 1; pgrep -f "$PAT" >/dev/null || break; done
  if pgrep -f "$PAT" >/dev/null; then pkill -9 -f "$PAT"; echo "$LABEL: needed kill -9"; /bin/sleep 2; fi
  pgrep -fl "$PAT" && echo "$LABEL: STILL RUNNING" || echo "$LABEL: stopped, no process left"
  /bin/sleep 5; pkill -f "$PPAT"
  rm -rf $T/cmp/apc_$TAG    # mlx-vlm's prefix cache on disk: up to APC_DISK_MAX_GB per run
  vm_stat | /usr/bin/grep "wired down"; sysctl -n vm.swapusage; df -h /System/Volumes/Data | tail -1
}
trap stop_engine EXIT

echo "$LABEL: start $(date +%T) (memory free ${free_pct}%, swap ${swap_used}M)"
nohup zsh -c "cd $WT && PYTHONPATH=. exec .venv/bin/python -m fastink.telemetry $T/cmp/power_$TAG" > $T/cmp/power_$TAG.log 2>&1 &
nohup "${CMD[@]}" > $T/cmp/server_$TAG.log 2>&1 &
PAT="$PAT" nohup /usr/bin/python3 -I $HERE/memwatch.py $T/cmp/mem_$TAG.jsonl > $T/cmp/memwatch_$TAG.log 2>&1 &
/bin/sleep 1; pgrep -f "$PAT" | /usr/bin/grep -q -w $$ && { echo "pattern matches the runner"; exit 1; }
t0=$(date +%s); ready=0
for i in {1..300}; do
  /bin/sleep 2
  pgrep -f "$PAT" >/dev/null || { echo "$LABEL: server exited"; tail -20 $T/cmp/server_$TAG.log; exit 1; }
  code=$(curl -s -o /dev/null -w '%{http_code}' -m 120 http://127.0.0.1:$PORT/v1/chat/completions \
    -H 'content-type: application/json' \
    -d '{"model":"'$MODEL'","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"temperature":0}')
  if [[ $code == 200 ]]; then ready=1; break; fi
done
(( ready )) || { echo "$LABEL: never became ready"; exit 1; }
echo "$LABEL: ready after $(( $(date +%s) - t0 )) s"
PYTHONPATH=. .venv/bin/python -u tools/engine_compare.py --port $PORT --model $MODEL --label $LABEL --out $T/cmp/cmp_$TAG.jsonl \
  warm "${TESTS[@]}" 2>&1 | /usr/bin/grep --line-buffered -v -E "PyTorch was not found|Token indices sequence length"
echo "$LABEL: done $(date +%T)"
/usr/bin/python3 -I $HERE/memsum.py $TAG $T/cmp/mem_$TAG.jsonl
