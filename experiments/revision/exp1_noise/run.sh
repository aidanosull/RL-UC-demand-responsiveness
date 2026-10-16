#!/bin/bash
# usage: run.sh OUTDIR BUDGET "EPS SEED" ...  -> one chunk each, in parallel. Final-configuration settings (stageD.sh M_milp_la), plus NOISE_EPS.
cd $HOME/RL-UC-demand-responsiveness; O=$1; B=$2; shift 2; mkdir -p $O
export UC_MODELS_DIR=notebooks OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export INIT_MODEL=budget_runs/stageD/bc_milp_rel.zip REWARD_BASELINE=budget_runs/stageD/milp_baseline_train_la.npz REWARD_MODE=clean FUEL_MODE=lookahead EVAL_ED=lookahead LA_H=4
export CKPT_LIST=25000,50000,75000,100000,108032,200000,300000,400000,500000,600000,700000,800000,900000,1000000
JOBS=("$@"); for job in "${JOBS[@]}"; do set -- $job; E=${1/./p}; L=$O/M_milp_la_eps${E}_v3_sp3000_seed$2.log
  grep -q "DONE" $L 2>/dev/null && continue
  ( BLOCK_PER_ENV=576 NOISE_EPS=$1 TAG_SUFFIX=_eps$E timeout 172 $HOME/rlenv/bin/python -u experiments/revision/common/train_rev.py M_milp_la v3_sp3000 $2 ${TOTAL:-1000000} $O $B 2>&1 | grep -E '^\[|Error|Traceback' >> $L ) &
done; wait
for job in "${JOBS[@]}"; do set -- $job; E=${1/./p}; tail -1 $O/M_milp_la_eps${E}_v3_sp3000_seed$2.log | cut -c1-200; done
