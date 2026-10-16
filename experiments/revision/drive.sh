#!/bin/bash
# one ~172 s round: first 4 unfinished jobs of queue.txt, one chunk each
cd $HOME/RL-UC-demand-responsiveness/experiments/revision; N=0
while read x a s; do
  if [ $x = 1 ]; then L=exp1_noise/runs/M_milp_la_eps${a/./p}_v3_sp3000_seed$s.log; else L=exp2_clean_scratch/runs/A0_mask_clean_${a}_v3_sp3000_seed$s.log; fi
  grep -q DONE $L 2>/dev/null && continue
  if [ $x = 1 ]; then (exp1_noise/run.sh experiments/revision/exp1_noise/runs 110 "$a $s" > /dev/null 2>&1 &); else (exp2_clean_scratch/run.sh experiments/revision/exp2_clean_scratch/runs 110 "$a $s" > /dev/null 2>&1 &); fi
  N=$((N+1)); [ $N -ge 4 ] && break
done < queue.txt
sleep 174
for f in exp1_noise/runs/*.log exp2_clean_scratch/runs/*.log; do [ -f $f ] && echo "$(basename $f .log | sed 's/_v3_sp3000//;s/M_milp_la_//;s/A0_mask_clean_//;s/_seed/s/'):$(grep -E 'PAUSED|DONE' $f | tail -1 | grep -oE '(DONE|at [0-9]+)' | sed 's/at //' | sed 's/[0-9]\{3\}$/k/')"; done 2>/dev/null | tr '\n' ' '; echo; grep -h "Error\|Trace" exp1_noise/runs/*.log exp2_clean_scratch/runs/*.log 2>/dev/null | tail -2
