#!/bin/bash
# usage: run.sh KIND SEED BUDGET
#  g1scratch : masked PPO A0 from scratch, clean reward, look-ahead training, gamma = 1 (else as Exp. 2)
#  g1final   : final configuration M_milp_la with gamma = 1 actually applied (the original runs inherited gamma = 0.99 from the imitation model)
#  baseonly  : M_milp_econ settings (8 x 32, batch 64) + MILP-relative reward baseline (value head from bc_milp_rel)
#  cfgonly   : M_milp_econ reward (no baseline) + M_milp_lownoise rollout settings (16 x 72, batch 288)
cd $HOME/RL-UC-demand-responsiveness; O=experiments/revision2/factors/runs
export UC_MODELS_DIR=notebooks OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NOISE_EPS=0 BLOCK_PER_ENV=576 LA_H=4
case $1 in
  g1scratch) C=A0_mask; X="REWARD_MODE=clean FUEL_MODE=lookahead EVAL_ED=lookahead CKPT_EVERY=50000"; G='{"gamma": 1.0}' ;;
  g1final) C=M_milp_la; X="REWARD_MODE=clean FUEL_MODE=lookahead EVAL_ED=lookahead INIT_MODEL=budget_runs/stageD/bc_milp_rel.zip REWARD_BASELINE=budget_runs/stageD/milp_baseline_train_la.npz CKPT_LIST=25000,50000,75000,100000,108032,200000,300000,400000,500000,600000,700000,800000,900000,1000000"; G='{"gamma": 1.0}' ;;
  baseonly) C=M_milp_econ; X="FUEL_MODE=econ EVAL_ED=econ CKPT_EVERY=25000 INIT_MODEL=budget_runs/stageD/bc_milp_rel.zip REWARD_BASELINE=budget_runs/stageD/milp_baseline_train.npz"; G='{}' ;;
  cfgonly) C=M_milp_econ; X="FUEL_MODE=econ EVAL_ED=econ CKPT_EVERY=25000 INIT_MODEL=budget_runs/stageD/bc_milp_std.zip"; G='{"n_envs": 16, "n_steps": 72, "batch_size": 288}' ;;
esac
L=$O/${C}_$1_v3_sp3000_seed$2.log; grep -q DONE $L 2>/dev/null && exit 0
env $X CFG_OVERRIDE="$G" TAG_SUFFIX=_$1 timeout 172 $HOME/rlenv/bin/python -u experiments/revision2/obs_prev/train_rev2.py $C v3_sp3000 $2 1000000 $O $3 2>&1 | grep -E '^\[|Error|Traceback' >> $L
