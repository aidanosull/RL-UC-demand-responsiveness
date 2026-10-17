cd $HOME/RL-UC-demand-responsiveness; export UC_MODELS_DIR=notebooks FUEL_MODE=dispatch OMP_NUM_THREADS=1 BUDGET=60
timeout 175 $HOME/rlenv/bin/python -u scripts/m2_compare.py ${1:-agents} 2>&1 | grep -v Warning | tail -5
