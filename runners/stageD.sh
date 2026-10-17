#!/bin/bash
# usage: stageD.sh "CFG SEED" ...  -> one ~95 s chunk each, in parallel (env v3_sp3000, economic-dispatch reward + evaluation)
cd $HOME/RL-UC-demand-responsiveness; mkdir -p budget_runs/stageD
export UC_MODELS_DIR=notebooks FUEL_MODE=econ EVAL_ED=econ OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CKPT_EVERY=25000
JOBS=("$@")
for job in "${JOBS[@]}"; do set -- $job; L=budget_runs/stageD/$1_v3_sp3000_seed$2.log
  grep -q "DONE" $L 2>/dev/null && continue
  B=95
  case $1 in
    R_rule_econ) X="INIT_MODEL=budget_runs/stageD/bc_rule_std.zip" ;;
    M_milp_econ) X="INIT_MODEL=budget_runs/stageD/bc_milp_std.zip" ;;
    M_milp_lownoise) X="INIT_MODEL=budget_runs/stageD/bc_milp_rel.zip REWARD_BASELINE=budget_runs/stageD/milp_baseline_train.npz" ;;
    M_milp_la) X="INIT_MODEL=budget_runs/stageD/bc_milp_rel.zip REWARD_BASELINE=budget_runs/stageD/milp_baseline_train_la.npz REWARD_MODE=clean FUEL_MODE=lookahead EVAL_ED=lookahead LA_H=4 CKPT_EVERY=100000"; B=75 ;;
    M_milp_clean) X="INIT_MODEL=budget_runs/stageD/bc_milp_rel.zip REWARD_BASELINE=budget_runs/stageD/milp_baseline_train_clean.npz REWARD_MODE=clean" ;;
  esac
  ( env $X timeout 170 $HOME/rlenv/bin/python -u scripts/train_stageA.py $1 v3_sp3000 $2 1000000 budget_runs/stageD $B 2>&1 | grep -E '^\[|Error|Traceback' >> $L ) &
done; wait
for job in "${JOBS[@]}"; do set -- $job; tail -1 budget_runs/stageD/$1_v3_sp3000_seed$2.log | cut -c1-180; done
