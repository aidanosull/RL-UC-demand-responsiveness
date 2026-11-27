#!/bin/bash
cd $HOME/RL-UC-demand-responsiveness/experiments/revision2
(NJ=${NJ:-3} ./drive3.sh > /tmp/d3.out 2>&1 &)
SA=${SA:-60} ./knn/run_knn.sh
sleep 2; cat /tmp/d3.out
