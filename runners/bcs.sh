cd $HOME/RL-UC-demand-responsiveness; export UC_MODELS_DIR=notebooks FUEL_MODE=econ OMP_NUM_THREADS=1 BUDGET=150
for sd in 1 2; do ( BC_SEED=$sd timeout 176 $HOME/rlenv/bin/python -u scripts/stageD_bc.py train milp std 2>&1 | grep -E "epoch|paused|DONE|Error" | tail -2 ) & done; wait
