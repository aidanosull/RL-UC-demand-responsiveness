cd $HOME/RL-UC-demand-responsiveness; export UC_MODELS_DIR=notebooks LA_H=4 OMP_NUM_THREADS=1 FUEL_MODE=lookahead REWARD_MODE=clean
for job in "$@"; do set -- $job
 ( INST=$(python3 -c "print(','.join(map(str,range($2,$3))))") SUFFIX=_$2 timeout 176 $HOME/rlenv/bin/python -u scripts/warm_gen.py $1 2>&1 | grep -E "done|Error|Trace" ) &
done; wait
