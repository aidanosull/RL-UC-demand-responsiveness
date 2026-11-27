#!/bin/bash
cd $HOME/RL-UC-demand-responsiveness; D=experiments/revision2/table8_adequacy
export UC_MODELS_DIR=notebooks MILP_TL=100 MILP_THREADS=1 OMP_NUM_THREADS=1 BUDGET=${BUDGET:-135} IRANGE=${IR:-0,50}
for p in 0 1 2 3; do ( timeout 177 $HOME/rlenv/bin/python -u $D/warm_adequacy.py $p 4 2>&1 | grep -E "^inst|Error|Trace|rror" >> $D/log.txt ) & done; wait
echo rows $(cat $D/adequacy_p*.csv 2>/dev/null | grep -vc "^instance") err $(grep -c "rror" $D/log.txt)
