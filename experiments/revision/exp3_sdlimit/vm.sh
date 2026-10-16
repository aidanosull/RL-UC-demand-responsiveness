#!/bin/bash
# VM (same hardware as the reference solves): SD model "add", 100 test instances, 4 parallel, resumable
cd $HOME/RL-UC-demand-responsiveness; export UC_MODELS_DIR=notebooks MILP_TL=100 MILP_THREADS=1 OMP_NUM_THREADS=1 REV3_OUT=results_vm BUDGET=15 CPU_TAG=vm-apple-4vcpu
for p in 0 1 2 3; do (timeout 176 $HOME/rlenv/bin/python -u experiments/revision/exp3_sdlimit/milp_sd.py solve $p 4 ${MODES:-add} >> experiments/revision/exp3_sdlimit/results_vm/log_p$p.txt 2>&1 &); done
sleep 177; cat experiments/revision/exp3_sdlimit/results_vm/milp_*_part*.csv 2>/dev/null | grep -vc instance
