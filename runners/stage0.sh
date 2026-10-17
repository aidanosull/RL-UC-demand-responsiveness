cd $HOME/RL-UC-demand-responsiveness; export UC_MODELS_DIR=notebooks MILP_TL=100 BUDGET=30 MILP_THREADS=1 OMP_NUM_THREADS=1
export SUBSET=$(python3 -c "print(','.join(str(i) for i in range(0,100,3)))")
for p in 0 1 2; do ( timeout 175 $HOME/rlenv/bin/python -u scripts/stage0_milp.py $p 3 2>&1 | grep "^inst" >> budget_runs/stage0/log.txt ) & done; wait
tail -3 budget_runs/stage0/log.txt | cut -c1-170; cat budget_runs/stage0/milp_part*.csv 2>/dev/null | grep -vc instance
