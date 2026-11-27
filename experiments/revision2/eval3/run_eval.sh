#!/bin/bash
cd $HOME/RL-UC-demand-responsiveness
UC_MODELS_DIR=notebooks LA_H=4 OMP_NUM_THREADS=1 BUDGET=${EB:-100} timeout 175 $HOME/rlenv/bin/python experiments/revision2/eval3/eval3.py experiments/revision2/eval3/specs_u.csv experiments/revision2/eval3/eval ${EP:-0} ${ENP:-1} 2>&1 | grep -E "OR |rror" | tail -3
