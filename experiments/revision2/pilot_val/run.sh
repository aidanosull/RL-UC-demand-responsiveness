#!/bin/bash
# pilot of the warm-start study repeated on the 25 validation instances (original pilot: first 20 test instances), same settings
cd $HOME/RL-UC-demand-responsiveness; D=experiments/revision2/pilot_val
export CONF=${CONF:-none,ppo_fix,ppo_fixoff,bc_fix,bc_fixoff} UC_MODELS_DIR=notebooks MILP_TL=60 BUDGET=${BUDGET:-100} MILP_THREADS=1 OMP_NUM_THREADS=1
for p in 0 1 2 3; do ( timeout 176 $HOME/rlenv/bin/python -u $D/warm_pilot_val.py $p 4 2>&1 | grep -E "^inst|Error|Trace|rror" >> $D/log.txt ) & done; wait
cat $D/pilot_p*.csv 2>/dev/null | grep -vc "^instance"
