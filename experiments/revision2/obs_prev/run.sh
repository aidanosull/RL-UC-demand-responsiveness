#!/bin/bash
# usage: run.sh KIND SEED BUDGET   KIND = scratch (masked PPO A0, clean reward, look-ahead training) | final (final configuration M_milp_la)
# Both with the previous-hour dispatch added to the observation (OBS_PREV=1); everything else as in the original runs.
cd $HOME/RL-UC-demand-responsiveness; O=experiments/revision2/obs_prev/runs
export UC_MODELS_DIR=notebooks OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OBS_PREV=1 NOISE_EPS=0 BLOCK_PER_ENV=576 REWARD_MODE=clean FUEL_MODE=lookahead EVAL_ED=lookahead LA_H=4
if [ $1 = scratch ]; then C=A0_mask; S=_clean_lookahead_obsprev; X="CKPT_EVERY=50000"
else C=M_milp_la; S=_obsprev; X="INIT_MODEL=experiments/revision2/obs_prev/bc_milp_rel.zip REWARD_BASELINE=budget_runs/stageD/milp_baseline_train_la.npz CKPT_LIST=25000,50000,75000,100000,108032,200000,300000,400000,500000,600000,700000,800000,900000,1000000"; fi
L=$O/${C}${S}_v3_sp3000_seed$2.log; grep -q DONE $L 2>/dev/null && exit 0
env $X TAG_SUFFIX=$S timeout 172 $HOME/rlenv/bin/python -u experiments/revision2/obs_prev/train_rev2.py $C v3_sp3000 $2 1000000 $O $3 2>&1 | grep -E '^\[|Error|Traceback' >> $L
