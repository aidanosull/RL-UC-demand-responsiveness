#!/bin/bash
# usage: run.sh KIND SEED BUDGET  -- R4.4: separate B2's changes. Start from B3 (lr 3e-4, clip 0.2, entropy 0), change one setting.
#  lronly  : lr 1e-4 (clip 0.2)       cliponly : clip 0.1 (lr 3e-4)
cd $HOME/RL-UC-demand-responsiveness; O=experiments/revision2/b2split/runs; mkdir -p $O
export UC_MODELS_DIR=notebooks FUEL_MODE=dispatch OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NOISE_EPS=0 BLOCK_PER_ENV=576 CKPT_EVERY=25000 NOISE_AT_CKPT=1 INIT_MODEL=$HOME/RL-UC-demand-responsiveness/budget_runs/stageB/bc_init.zip
case $1 in lronly) G='{"lr": 0.0001}' ;; cliponly) G='{"clip": 0.1}' ;; esac
L=$O/B3_bc_ft_ent0_$1_v3_sp3000_seed$2.log; grep -q DONE $L 2>/dev/null && exit 0
env CFG_OVERRIDE="$G" TAG_SUFFIX=_$1 timeout 172 $HOME/rlenv/bin/python -u experiments/revision2/obs_prev/train_rev2.py B3_bc_ft_ent0 v3_sp3000 $2 1000000 $O $3 2>&1 | grep -E '^\[|Error|Traceback|rror' >> $L
