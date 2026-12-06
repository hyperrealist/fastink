#!/bin/zsh
# The run order of README.md: vlm_ds_1, fink_1, vlm_1, vlm_ds_2, 60 s apart. A run whose script fails is re-run
# once (README drop rules); the chain stops if the re-run fails too.
cd "$(dirname "$0")/../.."
D=bench/2026-12-06-mlxvlm-dspark; OUT=${OUT:-$PWD/bench/tmp/mlxds}; mkdir -p $OUT; export OUT
for RUN in vlm_ds_1 fink_1 vlm_1 vlm_ds_2; do
  ARM=${RUN%_*}
  for TRY in 1 2; do
    TAG=$RUN; [[ $TRY == 2 ]] && TAG=${RUN}_retry
    echo "$(date +%H:%M:%S) run $TAG" | tee -a $OUT/chain.log
    zsh $D/run.sh $ARM $TAG agent:3; rc=$?
    echo "$(date +%H:%M:%S) run $TAG exit $rc" | tee -a $OUT/chain.log
    /bin/sleep 60
    [[ $rc == 0 ]] && break
    [[ $TRY == 2 ]] && { echo "$(date +%H:%M:%S) chain stopped" | tee -a $OUT/chain.log; exit 1; }
  done
done
echo "$(date +%H:%M:%S) chain end" | tee -a $OUT/chain.log
