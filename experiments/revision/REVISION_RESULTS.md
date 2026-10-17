# Revision experiments: results

Code is on branch `revision-experiments`. Training was launched at commit 79f79121, and the evaluation and summary code is at 9dfa996d. Everything lives in `experiments/revision/` in the repository, mirrored to `experiments_revision/` in the paper folder.

**Software and hardware**

- Python 3.10.12, HiGHS 1.15.1, SB3 2.4.1, sb3-contrib 2.4.0, torch 2.5.1, numpy 2.2.6.
- RL training and the main shutdown-limit MILP solves ran on a Linux VM (aarch64, Apple silicon, 4 vCPU). This is the same machine as the reference MILP solves; Linux does not expose the chip model.
- The paired cloud MILP run used an Intel Xeon at 2.80 GHz (2 vCPU) with Python 3.11.15.
- UnitCommitment.jl is not used anywhere in the code, so there is no version to report.

**Evaluation and conventions**

- All metrics are on the 100 test instances with the 4 h look-ahead dispatcher.
- Gaps are the mean over instances of the per-instance cost ratio to the MILP. This reproduces the published Table 6 A0 row and the Table 7 final-configuration row exactly.
- The best-validation checkpoint minimises the median penalised O.R. on the 25 validation instances, as before.
- **Own noise** is the mean over free units of min(p, 1−p), measured along the greedy trajectory on 20 test instances.
- **Total noise** is own·(1−ε) + (1−own)·ε, computed per unit-hour: the chance that the executed decision differs from the greedy one.

Per-seed values are in `tables/per_seed.csv` and mean ± SD in `tables/mean_sd.csv`. The greedy fleet, val/test metrics and noise at every checkpoint are in `tables/per_checkpoint.csv`.

---

## Experiment 1: injected noise during fine-tuning

**Setup**

- Initial policy: `bc_milp_rel`. Its policy weights are identical to the imitation-only MILP copy; only the value head differs.
- Settings are the final configuration's: conservative updates, clean relative reward, look-ahead training, 10^6 steps.
- During training only, each free unit's executed decision was flipped with probability ε. The PPO update uses the sampled action. The measured flip rate matched ε (0.1001 at ε = 0.1).
- The eps = 0 control is the existing final-configuration runs. With the noise code switched off, a rerun reproduced them exactly, including across a pause/resume.

**Summary**

The greedy fleet rises with injected noise, but not monotonically.

- Mean fleet at the final checkpoint: 15.0, 17.2, 17.0, 17.8 and 19.1 units at ε = 0, 0.02, 0.05, 0.1 and 0.2.
- The predicted (E4, clean reward) values are 14.7, 16.9, 18.0, 22.4 and 27.8.
- The step from 0.02 to 0.05 is a fall of 0.2 units, which is within the seed SD (0.2–0.3).
- Up to ε = 0.05 the fleets lie within about one unit of the prediction. At ε = 0.1 and 0.2 they lie 4.6 and 8.7 units below it.
- At ε = 0.2 the fleet was still rising steeply at 10^6 steps (Fig., panel b), from 14.8 units at 0.5M to 19.1 at 1M. The conservative step size (learning rate 10^-4, clip 0.1) limits how far the policy moves in the step budget. So the shortfall at high ε indicates slow movement, not a different optimum.

Cost and reliability deteriorate with noise even where the fleet barely changes:

- Gap to MILP rises from +2.8% to +9.6% at ε = 0.02, and to +13.9% at ε = 0.2.
- Penalised gap rises from +4.5% to +62%.
- Feasible instances fall from 75 to 44 out of 100.
- The policy's own noise rises with ε, from 0.025 to 0.069.

**Table (Table 7 columns, plus noise and feasibility). Mean ± SD over three seeds.**

| Injected ε | Checkpoint | O.R. | Gap to MILP | Penalised gap | Fulfilment | Mean fleet | Own noise | Total noise | Feasible /100 | Predicted fleet (E4) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 (control) | final | 1.115 ± 0.002 | +2.8 ± 0.2% | +4.5 ± 1.1% | 99.99 ± 0.01% | 15.0 ± 0.4 | 0.025 ± 0.001 | 0.025 | 75 ± 10 | 14.7 |
| 0 (control) | best val. | 1.113 ± 0.001 | +2.6 ± 0.05% | +5.2 ± 0.6% | 99.98 ± 0.00% | 14.8 ± 0.6 | 0.022 ± 0.002 | 0.022 | 71 ± 6 | |
| 0.02 | final | 1.185 ± 0.015 | +9.6 ± 1.6% | +13.2 ± 2.1% | 99.98 ± 0.01% | 17.2 ± 0.2 | 0.032 ± 0.003 | 0.051 ± 0.003 | 86 ± 9 | 16.9 |
| 0.02 | best val. | 1.148 ± 0.009 | +5.3 ± 0.6% | +9.0 ± 0.4% | 99.97 ± 0.01% | 15.2 ± 0.5 | 0.020 ± 0.004 | 0.039 ± 0.004 | 73 ± 1 | |
| 0.05 | final | 1.214 ± 0.011 | +11.6 ± 0.6% | +17.3 ± 1.6% | 99.97 ± 0.01% | 17.0 ± 0.3 | 0.038 ± 0.005 | 0.084 ± 0.005 | 79 ± 6 | 18.0 |
| 0.05 | best val. | 1.182 ± 0.022 | +8.4 ± 2.2% | +16.4 ± 6.8% | 99.94 ± 0.07% | 16.5 ± 0.9 | 0.030 ± 0.006 | 0.077 ± 0.005 | 67 ± 22 | |
| 0.1 | final | 1.231 ± 0.014 | +12.6 ± 1.3% | +33.2 ± 3.0% | 99.87 ± 0.01% | 17.8 ± 0.2 | 0.045 ± 0.002 | 0.136 ± 0.001 | 56 ± 3 | 22.4 |
| 0.1 | best val. | 1.207 ± 0.011 | +10.3 ± 1.1% | +22.6 ± 5.4% | 99.91 ± 0.03% | 17.2 ± 0.5 | 0.039 ± 0.003 | 0.131 ± 0.002 | 62 ± 8 | |
| 0.2 | final = best val. | 1.261 ± 0.037 | +13.9 ± 3.3% | +62 ± 26% | 99.68 ± 0.15% | 19.1 ± 1.6 | 0.069 ± 0.010 | 0.242 ± 0.006 | 44 ± 13 | 27.8 |

**Per-seed final fleet (seeds 42 / 43 / 44)**

| ε | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| 0 | 15.4 | 14.7 | 14.9 |
| 0.02 | 17.4 | 17.3 | 17.0 |
| 0.05 | 17.3 | 16.7 | 17.0 |
| 0.1 | 17.8 | 17.9 | 17.6 |
| 0.2 | 17.8 | 21.0 | 18.6 |

**Figure.** `fig_noise_injection.png`.

- Panel (a): greedy fleet against ε, with per-seed final points (filled), best-validation points (hollow), mean ± SD, and the E4 clean-reward prediction.
- Panel (b): mean greedy fleet against fine-tuning steps for each ε.

---

## Experiment 2: masked PPO from scratch on the clean reward

**Setup**

- The A0 masked agent (default settings) with the clean reward in place of R2, three seeds, 10^6 steps.
- The clean reward requires economic or look-ahead dispatch in training. A0's original training used proportional dispatch, so this is a necessary change.
- Two variants: economic dispatch in training, and look-ahead dispatch in training. Both use look-ahead evaluation and selection.
- A0's published checkpoints were selected under proportional-dispatch validation. To compare like with like, I also re-selected A0's existing R2 checkpoints under look-ahead validation and evaluated them; this was read-only.

**Summary**

The clean reward does not remove over-commitment.

- The clean-reward agents hold 27.6–29.9 units, against 25.6 for A0 under R2.
- Their gap to the MILP is +43.5% to +50.3%, against +40.9%. Under the same look-ahead selection, A0 under R2 is +46.2%.
- They are more reliable: fulfilment is 99.98–99.99%, feasible instances are 89–96 out of 100 (against 71), and the penalised gap is lower (+48% to +56%, against +55% to +57% for R2).
- Their exploration noise at the end of training is unchanged at 0.29. At that noise the clean-reward insurance curve predicts at least 27.8 units (the simulation stops at ε = 0.2), which is consistent with the fleets they hold.

**Table (Table 6 columns, plus noise and feasibility). Mean ± SD over three seeds.**

| Agent | Checkpoint | O.R. | Gap to MILP | Penalised gap | Fulfilment | Mean fleet | ρ̄ | Frontier gap | Own noise | Feasible /100 |
|---|---|---|---|---|---|---|---|---|---|---|
| A0, R2 (as published; selected under proportional validation) | best val. | 1.470 ± 0.050 | +40.9 ± 3.3% | +55 ± 9% | 99.92 ± 0.05% | 25.6 ± 1.6 | 0.847 | −1.7 ± 4.5% | 0.291 ± 0.016 | 71 ± 16 |
| A0, R2, selected under look-ahead validation | best val. | 1.540 ± 0.029 | +46.2 ± 2.6% | +57 ± 7% | 99.92 ± 0.07% | 27.5 ± 2.0 | 0.861 | +1.7 ± 4.8% | 0.282 ± 0.006 | 73 ± 22 |
| A0, R2 | final | 1.494 ± 0.023 | +43.5 ± 2.1% | +76 ± 14% | 99.83 ± 0.08% | 25.8 ± 1.0 | 0.829 | +3.3 ± 3.5% | 0.287 ± 0.002 | 34 ± 5 |
| A0, clean, economic training | best val. | 1.525 ± 0.012 | +46.4 ± 2.0% | +52 ± 2% | 99.98 ± 0.02% | 29.3 ± 0.9 | 0.859 | −3.2 ± 1.9% | 0.297 ± 0.010 | 89 ± 9 |
| A0, clean, economic training | final | 1.536 ± 0.009 | +47.8 ± 0.5% | +52 ± 2% | 99.99 ± 0.01% | 29.9 ± 0.1 | 0.839 | −5.2 ± 1.9% | 0.290 ± 0.013 | 96 ± 4 |
| A0, clean, look-ahead training | best val. | 1.499 ± 0.027 | +43.5 ± 2.4% | +48 ± 3% | 99.99 ± 0.01% | 27.6 ± 0.7 | 0.874 | −6.3 ± 1.0% | 0.286 ± 0.018 | 90 ± 5 |
| A0, clean, look-ahead training | final | 1.559 ± 0.040 | +50.3 ± 3.0% | +56 ± 2% | 99.99 ± 0.01% | 29.8 ± 2.3 | 0.805 | −4.2 ± 4.5% | 0.290 ± 0.003 | 95 ± 6 |

Per-seed best-validation fleets:

- Economic training: 30.0, 29.8 and 28.3 units.
- Look-ahead training: 28.1, 28.0 and 26.8 units.

---

## Experiment 3: thermal-only MILP with shutdown limits

**Unit data (confirmed)**

- 12 units have a shutdown limit (SD) below Pmax.
- SD equals the ramp-down limit (RD) for 49 units.
- For the other two units, 204e519c and 82daac85, SD equals Pmin, and Pmin is above RD. So Pmin is not below both limits.
- Under the environment's rule (no shutdown if Pmin > RD) these two units can never shut down. 204e519c never shuts down after hour 1 in the reference MILP solutions, and 82daac85 is never committed.
- Start-up limits equal the ramp-up limit or Pmin, which the MILP's start-up ceiling max(RU, Pmin) already enforces.

**Constraint added to a copy of the reference MILP**

For each of the 12 units with SD < Pmax:

- For t ≥ 2: p_{i,t−1} ≤ Pmax_i·u_{i,t} + SD_i·w_{i,t}.
- For hour 1: p0_i ≤ Pmax_i·u_{i,1} + SD_i·w_{i,1}, i.e. no shutdown in hour 1 if the initial output exceeds SD.
- The environment's rule was kept. This is version "add", the primary run.

The re-solves used the existing settings: HiGHS, one thread, 100 s limit, 0.1% gap, warm start from the rule. They ran on the same machine as the reference.

**Summary**

The shutdown limits change the optimum very little.

- On the 60 instances solved to proven optimality in both models, cost rises by +0.04% on average (maximum +0.24%).
- The dual bound rises by +0.05% on average (maximum +0.27%).
- The median O.R. is unchanged, and so is the mean fleet.
- The model is harder to solve: 65 instances are proven optimal against 77, and solve time rises by 17% (geometric mean).
- On six instances the rule's commitment violates the shutdown limits, so the warm start is lost.
- The largest cost increase (+7.9%, instance 67) comes from the solver not closing the gap (7.4% remaining), not from the constraint.

The existing schedules do break the limits:

- The reference MILP has 4.7 violating shutdowns per instance (of 41.0), on 91 of 100 instances.
- The final fine-tuned PPO has 1.4–1.8 per instance, on 47–63 instances.
- With the MILP's commitments held fixed, honouring the limits forces unserved energy: median +5.3%, mean +35% cost. So the violations are real, not an artefact of re-solving the dispatch.

**Table (reference vs. shutdown limits; same hardware, existing solver settings, 100 test instances)**

| | Reference MILP | With shutdown limits |
|---|---|---|
| Median O.R. | 1.090 | 1.090 |
| Mean fleet (units) | 12.94 | 12.94 (+0.003) |
| Proven optimal (of 100) | 77 | 65 |
| Largest remaining gap | 0.46% | 7.41% (next largest 1.26%) |
| Solve time, mean / median (s) | 51.9 / 52.0 | 58.4 / 66.6 (geometric-mean ratio 1.17) |
| Objective change, mean / median / max | – | +0.17% / +0.05% / +7.9% |
| Objective change, 60 instances proven optimal in both: mean / max | – | +0.04% / +0.24% |
| Dual-bound change, mean / max | – | +0.05% / +0.27% |
| Instances with objective change > 0.1% | – | 36 (2 decrease by > 0.1%, within tolerance) |
| Instances whose commitment differs in at least one unit-hour | – | 100 (mostly alternative near-optimal schedules) |
| Shutdown-limit violations per instance | 4.67 (max 20; 91 instances) | 0 |

**Violation counts in existing schedules (per instance, 100 test instances)**

| Schedule | Shutdowns | Violations | Instances with any | Excess output |
|---|---|---|---|---|
| Reference MILP (dispatch re-solved with commitment fixed) | 41.0 | 4.67 | 91 | 250 MW total |
| Final fine-tuned PPO, seeds 42 / 43 / 44, final checkpoint | 43.3 / 39.3 / 46.9 | 1.79 / 1.42 / 1.73 | 63 / 47 / 50 | 37–75 MW |

For context, from the Exp. 1 and 2 evaluations:

- Masked PPO from scratch (A0, R2): 10–16 violations per instance.
- Clean-reward agents from scratch: 6–17 per instance.

**UnitCommitment.jl-faithful version ("ucjl", run on the cloud as a paired solve with the reference model)**

- This version replaces the environment's no-shutdown rule with the shutdown limit, which frees 204e519c to shut down from Pmin. It does so 57 times over the 100 instances.
- This lowers the dual bound by 0.28% on average, and by up to 5.0% on low-load instances (instance 43, −5.0%, proven optimal in both).
- So the environment's rule over-restricts the model in one respect (one unit can never shut down), while ignoring the shutdown limits under-restricts it in another. The two effects are of opposite sign, and on average the first is larger.
- The cloud machine is about twice as slow as the VM, so with the same 100 s limit only 49 / 46 / 40 instances reached proven optimality (reference / add / ucjl). Its solve-time and optimality counts are therefore not comparable with the VM figures above. Its paired cost comparisons agree with the VM run (add: +0.07% on instances optimal in both).

---

## Deviations from plan and from expected values

1. **Exp. 2 dispatch in training.** The clean reward needs economic or look-ahead dispatch in training. A0's original R2 runs used proportional dispatch, so both clean-reward variants differ from A0 in that respect.
2. **Exp. 2 checkpoint selection.** A0's published checkpoints were selected under proportional-dispatch validation. Re-selected under look-ahead validation, A0 under R2 is +46.2% (27.5 units), not +40.9%. Both rows are reported.
3. **Exp. 1 best-validation checkpoints.** At ε = 0.2 the best-validation checkpoint is the final one for all three seeds. The same holds for two of the three economic-training seeds in Exp. 2.
4. **Exp. 1 prediction.** The E4 prediction comes from a discrete margin grid (m = 1.0–3.0), so the predicted fleet moves in steps.
5. **Pause points.** Training was paused and resumed more often than before (`BLOCK_PER_ENV=576`). This does not change training: the eps = 0 rerun reproduced the existing run exactly across a different pause point.
6. **Exp. 3 hardware.** The primary shutdown-limit solves were rerun on the VM (same hardware as the reference) after the cloud run proved hardware-limited. The cloud results are kept as the paired comparison and the source of the ucjl version.
7. **Exp. 3 commitment changes.** Every instance's commitment changes in at least one unit-hour. With a 0.1% tolerance most of these are alternative near-optimal schedules, so "instances that change" is better measured by the cost or bound change (36 instances above +0.1%).
8. **Noise in the table.** The published A0 noise figures (0.27–0.43) were measured differently from the 0.29 reported here, which uses the same 20-instance greedy-trajectory measure for every agent.
