# Reproducing the Energy and AI paper

*Why reinforcement learning over-commits in unit commitment, and how imitation and conservative fine-tuning close most of the gap* (submitted to Energy and AI): results on the 51-unit EPRI AI-ccelerating Unit Commitment benchmark.

Everything except the benchmark data is in this repository. Two routes:

- **Route A, from saved results (minutes):** the result CSVs and checkpoints in `artifacts/` regenerate every table and figure, or re-evaluate any checkpoint.
- **Route B, from scratch (days of CPU):** retrain and re-solve everything with the runner scripts.

## 1. Setup

```bash
python -m venv rlenv && source rlenv/bin/activate
pip install -r requirements-paper.txt        # exact versions used (Python 3.10)
```

Solver: HiGHS 1.15.1 through `highspy`, always on one thread.

## 2. Data (not included)

The EPRI starting kit is not redistributable. Obtain it from EPRI and place `Train_Data` at `starting_kit_ai-uc_v2_warm-up/Train_Data`. Run `notebooks/00_prepare_dataset_and_eda.ipynb` once; it writes `rl_ready_competition_data/`.

`scripts/_uc_core.py` loads 300 training, 25 validation and 100 test instances from `rl_ready_competition_data/train/` with fixed seeds (42 / 43 / 99). The test set is disjoint from training and validation; validation uses the Q4 instances of 2026–2029. All scripts run from the repository root with `UC_MODELS_DIR=notebooks`.

## 3. Route A: from saved results

`artifacts/` mirrors the working layout:
- `artifacts/budget_runs/` holds the training curves, the evaluated checkpoints (best-validation and final of every run), the imitation-only models, the final DQN networks, the reference MILP commitments (`stage0/u_*.npy`), the MILP demonstrations and baselines, and all evaluation CSVs.
- `artifacts/experiments/revision/` holds the same for the revision experiments.

```bash
ln -s artifacts/budget_runs budget_runs                 # or copy
cp -rn artifacts/experiments/revision/* experiments/revision/
```

Re-evaluating a checkpoint needs the data (Section 2). Regenerating the figures and summary tables from the CSVs does not.

## 4. Where each result comes from

All evaluations use the 100 unseen test instances and the 4 h look-ahead dispatcher (`LA_H=4`, `DISP=lookahead`). The best-validation checkpoint minimises the median penalised O.R. on the 25 validation instances.

| Result | Script(s) | Runner (`runners/`) | Output |
|---|---|---|---|
| Reference MILP (thermal-only optimum; 100 s, 1 thread, 0.1% gap) | `scripts/stage0_milp.py` | `stage0.sh`, `stage0b.sh` | `budget_runs/stage0/` |
| Reference policies: MILP, merit-order rules, benchmark (table of reference policies) | `scripts/unified_eval100.py ref` | `ue100.sh` | `budget_runs/unified100_lookahead/` |
| Static-fleet control and frontier (Table B1, Fig. 2) | `scripts/unified_eval.py static` | `ueval.sh` | `budget_runs/unified/` |
| Projected-action PPO under R0 / R1 / R2 (from-scratch table, Table C1) | `scripts/train_budget.py` → `full/`, `fixed/`, `dispatchfuel/`; `unified_eval100.py sb3` | `wave.sh` (`OUT=full|fixed|dispatchfuel`) | `budget_runs/{full,fixed,dispatchfuel}/` |
| Masked PPO, default and tuning variants (A0–A7) | `scripts/train_stageA.py` | `stageA.sh` | `budget_runs/stageA/` |
| DQN from scratch, clean reward | `scripts/train_dqn.py` | `dqn.sh` | `budget_runs/dqn/` |
| Exploration noise as insurance (Fig. 3) | `scripts/insurance_test.py noise_sim EPS` (R2: `FUEL_MODE=dispatch INS_OUT=budget_runs/insurance`; clean: `REWARD_MODE=clean FUEL_MODE=lookahead LA_H=4 INS_OUT=budget_runs/insurance_clean`); `insurance_test.py agent_noise` | — | `budget_runs/insurance*/` |
| Noise-matched comparison | `scripts/m2_compare.py` | `m2.sh` | `budget_runs/m2/` |
| Imitation of the rule + fine-tuning B1–B3 (drift figure, imitation table) | `scripts/stageB_bc.py`, `train_stageA.py` | `stageB.sh` | `budget_runs/stageB/` |
| MILP demonstrations on training/validation instances | `scripts/milp_teacher.py` | `teacher.sh` | `budget_runs/milp_train/`, `milp_valid/` |
| Imitation of the MILP / rule (economic dispatch) and final configuration `M_milp_la` | `scripts/stageD_bc.py`, `train_stageA.py` | `bcs.sh`, `stageD.sh` | `budget_runs/stageD/` |
| DQN initialised by imitation | `scripts/dqn_pretrain.py`, `train_dqn.py` | `dqnbc.sh` | `budget_runs/dqn_bc/` |
| Learned policies as MILP warm starts (warm-start table and figure) | `scripts/warm_gen.py`, `warm_full.py`, `warm_check.py`; `paper_figures/analyse_warm.py` | `gen.sh`, `wfull.sh`, `chk.sh` | `budget_runs/warm/` |
| Revision Exp. 1: injected noise during fine-tuning (Table D1, noise-injection figure) | `experiments/revision/common/train_rev.py` | `experiments/revision/exp1_noise/run.sh` | `experiments/revision/exp1_noise/runs/` |
| Revision Exp. 2: masked PPO from scratch, clean reward | `experiments/revision/common/train_rev.py` | `experiments/revision/exp2_clean_scratch/run.sh` | `experiments/revision/exp2_clean_scratch/runs/` |
| Revision Exp. 3: MILP with shutdown limits | `experiments/revision/exp3_sdlimit/milp_sd.py` (`unit_limits.py` first) | `experiments/revision/exp3_sdlimit/vm.sh` | `experiments/revision/exp3_sdlimit/` |
| Revision evaluation and summaries | `experiments/revision/common/eval_rev.py`, `val_eval.py`, `experiments/revision/summarise.py` | `experiments/revision/drive.sh` | `experiments/revision/tables/` |
| Figures 2–5, A1 | `paper_figures/make_figs_v9.py` | — | `budget_runs/figs_v9/` |
| Warm-start figure | `paper_figures/fig5.py` | — | |
| Summary figure and graphical abstract | `paper_figures/fig_summary.py` (`ga` for the graphical abstract) | — | |

Full results and deviations for the revision experiments: `experiments/revision/REVISION_RESULTS.md`; software versions and hardware: `experiments/revision/ENVIRONMENT.txt`.

## 5. Route B notes

- The runner scripts train or solve in time-limited chunks and resume from saved state, so they can be called repeatedly. They `cd` into `$HOME/RL-UC-demand-responsiveness` and use the interpreter `$HOME/rlenv/bin/python`; edit those two lines for your setup.
- Training is deterministic on CPU for a given seed and is unaffected by where it pauses.
- MILP solve times, and so which instances reach proven optimality within 100 s, depend on the CPU. The reference solves ran on a 4-core Apple-silicon Linux VM.
- Expected compute: about 1 CPU-hour per 10^6 PPO steps with look-ahead dispatch; about 1.5 CPU-hours for the 100 reference MILP solves.
