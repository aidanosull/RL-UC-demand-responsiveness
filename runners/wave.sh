#!/bin/bash
# usage: wave.sh CONFIG  -> advances seeds 42-44 of CONFIG by one ~95 s chunk each, in parallel
cd $HOME/RL-UC-demand-responsiveness
export UC_MODELS_DIR=notebooks OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; unset CKPTS
for s in 42 43 44; do
  grep -q "DONE" budget_runs/${OUT:-full}/${1}_seed${s}.log 2>/dev/null && continue
  ( $HOME/rlenv/bin/python -u scripts/train_budget.py $1 $s 1000000 budget_runs/${OUT:-full} 95 2>&1 | grep -E '^\[v|Error|Traceback' >> budget_runs/${OUT:-full}/${1}_seed${s}.log ) &
done; wait
for s in 42 43 44; do tail -1 budget_runs/${OUT:-full}/${1}_seed${s}.log 2>/dev/null; done
