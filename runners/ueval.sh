cd $HOME/RL-UC-demand-responsiveness; export UC_MODELS_DIR=notebooks LA_H=4 OMP_NUM_THREADS=1 FUEL_MODE=lookahead
for job in "$@"; do set -- $job
  if [ "$1" = "clean" ]; then X="REWARD_MODE=clean"; else X="REWARD_MODE=legacy"; fi
  ( env $X timeout 172 $HOME/rlenv/bin/python -u scripts/unified_eval.py $1 $2 $3 2>&1 | grep -E ": OR|Error|Trace" >> budget_runs/unified_log.txt ) &
done; wait; tail -4 budget_runs/unified_log.txt; cat budget_runs/unified/unified_*.csv 2>/dev/null | grep -vc "^policy"
