# Paper figures and warm-start analysis

Scripts that produce the paper's figures and the warm-start table from saved results (not from raw data).

| Script | Produces | Reads |
|---|---|---|
| `make_figs_v9.py` | Figs. 2, 3, 4, A1 | `budget_runs/unified*`, `budget_runs/insurance*`, `budget_runs/dqn*` (run from `budget_runs/`) |
| `fig5.py` | Fig. 5 (warm start) | `warm_summary*.csv` from `analyse_warm.py` |
| `fig_summary.py` | Fig. 7 (`fig_summary.png`); `python fig_summary.py ga` → graphical abstract (PNG + PDF) | `unified_all_v9.csv`, `dqn100.csv`; clean-reward points from `experiments/revision/tables/per_seed.csv` |
| `analyse_warm.py` | Table 8 summaries; quality reference = best of the reference MILP solution and the solves without fixing | `device_runs.csv`, `full_all_p*.csv`, `stage0_milp_all.csv` |

`fig5.py`, `fig_summary.py` and `analyse_warm.py` were run outside the repository; the input paths at the top of each script point to copies of the result files and need adjusting before rerunning.
