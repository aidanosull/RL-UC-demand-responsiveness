cd $HOME/RL-UC-demand-responsiveness; export UC_MODELS_DIR=notebooks MILP_TL=100 MILP_THREADS=1 OMP_NUM_THREADS=1 KIND=all IRANGE=${IR:-0,60}
for p in 0 1 2 3; do ( timeout 177 $HOME/rlenv/bin/python -u scripts/warm_full.py $p 4 2>&1 | grep -E "^inst|Error|Trace|rror" >> budget_runs/warm/full_log.txt ) & done; wait
echo rows $(cat budget_runs/warm/full_*_p*.csv | grep -vc "^instance") err $(grep -c "rror" budget_runs/warm/full_log.txt)
