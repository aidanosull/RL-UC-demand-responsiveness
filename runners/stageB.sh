#!/bin/bash
# usage: stageA.sh "CFG ENV SEED" ...   -> one ~95 s chunk each, in parallel
cd $HOME/RL-UC-demand-responsiveness; mkdir -p budget_runs/stageB
export UC_MODELS_DIR=notebooks FUEL_MODE=dispatch OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CKPT_EVERY=25000 INIT_MODEL=$HOME/RL-UC-demand-responsiveness/budget_runs/stageB/bc_init.zip
JOBS=("$@")
for job in "${JOBS[@]}"; do set -- $job; L=budget_runs/stageB/$1_$2_seed$3.log
  grep -q "DONE" $L 2>/dev/null && continue
  ( timeout 170 $HOME/rlenv/bin/python -u scripts/train_stageA.py $1 $2 $3 1000000 budget_runs/stageB 95 2>&1 | grep -E '^\[|Error|Traceback' >> $L ) &
done; wait
for job in "${JOBS[@]}"; do set -- $job; tail -1 budget_runs/stageB/$1_$2_seed$3.log; done
