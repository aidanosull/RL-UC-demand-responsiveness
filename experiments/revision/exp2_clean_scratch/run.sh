#!/bin/bash
# usage: run.sh OUTDIR BUDGET "FUEL SEED" ...  FUEL = econ | lookahead. A0_mask (masked PPO, default settings, from scratch) on the clean reward.
cd $HOME/RL-UC-demand-responsiveness; O=$1; B=$2; shift 2; mkdir -p $O
export UC_MODELS_DIR=notebooks OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 REWARD_MODE=clean EVAL_ED=lookahead LA_H=4 CKPT_EVERY=50000 NOISE_EPS=0
JOBS=("$@"); for job in "${JOBS[@]}"; do set -- $job; L=$O/A0_mask_clean_$1_v3_sp3000_seed$2.log
  grep -q "DONE" $L 2>/dev/null && continue
  ( BLOCK_PER_ENV=576 FUEL_MODE=$1 TAG_SUFFIX=_clean_$1 timeout 172 $HOME/rlenv/bin/python -u experiments/revision/common/train_rev.py A0_mask v3_sp3000 $2 ${TOTAL:-1000000} $O $B 2>&1 | grep -E '^\[|Error|Traceback' >> $L ) &
done; wait
for job in "${JOBS[@]}"; do set -- $job; tail -1 $O/A0_mask_clean_$1_v3_sp3000_seed$2.log | cut -c1-200; done
