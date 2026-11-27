#!/bin/bash
cd $HOME/RL-UC-demand-responsiveness; D=experiments/revision2/table8_adequacy
export UC_MODELS_DIR=notebooks MILP_TL=100 MILP_THREADS=1 OMP_NUM_THREADS=1 STOPAFTER=${SA:-135}
for p in 0 1 2 3; do ( timeout 177 $HOME/rlenv/bin/python -u $D/check_adequacy.py $p 4 2>&1 | grep -E "^inst|Error|Trace|rror" >> $D/log_check.txt ) & done; wait
echo rows $(cat $D/check_adequacy_p*.csv | grep -v "^instance" | cut -d, -f1,2 | sort -u | wc -l) err $(grep -c "rror" $D/log_check.txt)
