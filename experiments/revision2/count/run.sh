#!/bin/bash
# usage: run.sh SEED BUDGET   -- fleet-size (count) action, masked PPO A0 settings, clean reward, look-ahead training and selection
cd $HOME/RL-UC-demand-responsiveness; O=experiments/revision2/count/runs; mkdir -p $O
export UC_MODELS_DIR=notebooks OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NOISE_EPS=0 BLOCK_PER_ENV=576 LA_H=4 REWARD_MODE=clean FUEL_MODE=lookahead EVAL_ED=lookahead CKPT_EVERY=50000
L=$O/A0_mask_count_v3_sp3000_seed$1.log; grep -q DONE $L 2>/dev/null && exit 0
TAG_SUFFIX=_count timeout 172 $HOME/rlenv/bin/python -u experiments/revision2/count/train_count.py A0_mask v3_sp3000 $1 1000000 $O $2 2>&1 | grep -E '^\[|Error|Traceback|rror' >> $L
