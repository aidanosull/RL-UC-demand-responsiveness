cd $HOME/RL-UC-demand-responsiveness; export CONF=${CONF:-none,rule,bc,ppo,ppo_scratch,bc_fix,ppo_fix} UC_MODELS_DIR=notebooks MILP_TL=60 BUDGET=100 MILP_THREADS=1 OMP_NUM_THREADS=1
for p in 0 1 2 3; do ( timeout 176 $HOME/rlenv/bin/python -u scripts/warm_pilot.py $p 4 2>&1 | grep -E "^inst|Error|Trace|rror" >> budget_runs/warm/log.txt ) & done; wait
tail -8 budget_runs/warm/log.txt; cat budget_runs/warm/pilot_p*.csv 2>/dev/null | grep -vc "^instance"
