#!/bin/bash
# usage: dqn.sh "EPS SEED" ...   (500k steps, clean reward, look-ahead dispatcher)
cd $HOME/RL-UC-demand-responsiveness; mkdir -p budget_runs/dqn_bc
export UC_MODELS_DIR=notebooks FUEL_MODE=lookahead REWARD_MODE=clean EVAL_ED=lookahead LA_H=4 OMP_NUM_THREADS=1 CKPT_EVERY=50000 INIT_Q=budget_runs/dqn_bc/q_pretrained.pt DEMO_BUF=budget_runs/dqn_bc/demo_buffer.npz EPS_CONST=1 TAG_PREFIX=dqnbc
JOBS=("$@")
for job in "${JOBS[@]}"; do set -- $job; L=budget_runs/dqn_bc/dqnbc_eps$1_seed$2.log
  grep -q "DONE" $L 2>/dev/null && continue
  ( timeout 172 $HOME/rlenv/bin/python -u scripts/train_dqn.py $1 $2 300000 budget_runs/dqn_bc 95 2>&1 | grep -E '^\[|Error|Traceback' >> $L ) &
done; wait
for job in "${JOBS[@]}"; do set -- $job; tail -1 budget_runs/dqn_bc/dqnbc_eps$1_seed$2.log | cut -c1-170; done
