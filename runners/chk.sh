cd $HOME/RL-UC-demand-responsiveness; export UC_MODELS_DIR=notebooks MILP_TL=100 MILP_THREADS=1 OMP_NUM_THREADS=1 STOPAFTER=${SA:-140}
for p in $PARTS; do ( IRANGE=${IR:-0,60} timeout 177 $HOME/rlenv/bin/python -u scripts/warm_check.py $p ${NP:-1} 2>&1 | grep -E "^inst|Error|Trace" | tail -1 ) & done; wait
echo rows $(cat budget_runs/warm/check_p*.csv 2>/dev/null | grep -vc ^instance)
