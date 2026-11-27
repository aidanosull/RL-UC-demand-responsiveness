#!/bin/bash
# one ~175 s round over the revision-3 training queue (count agents, B2 split): first NJ unfinished jobs
cd $HOME/RL-UC-demand-responsiveness/experiments/revision2; N=0
while read d k s; do
  if [ "$d" = count ]; then L=count/runs/A0_mask_count_v3_sp3000_seed$s.log; else L=b2split/runs/B3_bc_ft_ent0_${k}_v3_sp3000_seed$s.log; fi
  grep -q DONE $L 2>/dev/null && continue
  if [ "$d" = count ]; then (./count/run.sh $s 110 > /dev/null 2>&1 &); else (./b2split/run.sh $k $s 110 > /dev/null 2>&1 &); fi
  N=$((N+1)); [ $N -ge ${NJ:-4} ] && break
done < queue3.txt
sleep 174
for f in count/runs/*.log b2split/runs/*.log; do [ -f $f ] && echo -n "$(basename $f .log | sed 's/_v3_sp3000//;s/_seed/s/;s/B3_bc_ft_ent0_//;s/A0_mask_//'):$(grep -E 'PAUSED|DONE' $f | tail -1 | grep -oE '(DONE|at [0-9]+)' | sed 's/at //') "; done; echo
