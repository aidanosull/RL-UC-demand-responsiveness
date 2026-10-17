cd $HOME/RL-UC-demand-responsiveness; export UC_MODELS_DIR=notebooks MILP_TL=40 BUDGET=95 MILP_THREADS=1 OMP_NUM_THREADS=1 SPLIT=${SPLIT:-train}
export SUBSET=$(python3 -c "
import csv,glob,os; s=set(); N={\"train\":300,\"valid\":25}[os.environ[\"SPLIT\"]]
for f in glob.glob(\"budget_runs/milp_\"+os.environ[\"SPLIT\"]+\"/milp_part*.csv\"):
    s|={int(r[\"instance\"]) for r in csv.DictReader(open(f))}
print(\",\".join(str(i) for i in range(N) if i not in s))")
[ -z "$SUBSET" ] && { echo ALL_DONE; exit 0; }
for p in 0 1 2; do ( timeout 172 $HOME/rlenv/bin/python -u scripts/milp_teacher.py $p 3 2>&1 | grep "^inst" >> budget_runs/milp_${SPLIT}_log.txt ) & done; wait
cat budget_runs/milp_${SPLIT}/milp_part*.csv 2>/dev/null | grep -vc instance; tail -1 budget_runs/milp_${SPLIT}_log.txt | cut -c1-160
