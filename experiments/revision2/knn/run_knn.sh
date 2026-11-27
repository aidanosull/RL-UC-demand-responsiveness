#!/bin/bash
cd $HOME/RL-UC-demand-responsiveness; D=experiments/revision2/knn
export UC_MODELS_DIR=notebooks MILP_TL=100 MILP_THREADS=1 OMP_NUM_THREADS=1 STOPAFTER=${SA:-135}
for p in ${PARTS:-0}; do ( timeout 177 $HOME/rlenv/bin/python -u $D/knn_fix.py $p ${NP:-1} 2>&1 | grep -E "^inst|Error|Trace|rror" >> $D/log_knn.txt ) & done; wait
echo rows $(cat $D/knn_fix_p*.csv | grep -v "^instance" | cut -d, -f1,2 | sort -u | wc -l) err $(grep -c "rror" $D/log_knn.txt)
