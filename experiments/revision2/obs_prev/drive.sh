#!/bin/bash
# one ~175 s round: first 4 unfinished jobs
cd $HOME/RL-UC-demand-responsiveness/experiments/revision2/obs_prev; N=0
while read k s; do
  if [ $k = scratch ]; then L=runs/A0_mask_clean_lookahead_obsprev_v3_sp3000_seed$s.log; else L=runs/M_milp_la_obsprev_v3_sp3000_seed$s.log; [ -f bc_milp_rel.zip ] || continue; fi
  grep -q DONE $L 2>/dev/null && continue
  (./run.sh $k $s 110 > /dev/null 2>&1 &); N=$((N+1)); [ $N -ge ${NJ:-4} ] && break
done < queue.txt
sleep 174
for f in runs/*.log; do [ -f $f ] && echo -n "$(basename $f .log | sed 's/_v3_sp3000//;s/_seed/s/'):$(grep -E 'PAUSED|DONE' $f | tail -1 | grep -oE '(DONE|at [0-9]+)' | sed 's/at //') "; done; echo
