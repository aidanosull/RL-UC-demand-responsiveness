"""gamma = 1 runs and the one-factor decomposition of the relative-reward step: Table 6/7 metrics, mean +- SD over seeds."""
import pandas as pd, numpy as np, glob, re
from pathlib import Path
ref = pd.concat([pd.read_csv(f) for f in glob.glob("budget_runs/unified100_lookahead/inst_ref_p*.csv")]); M = ref[ref.family == "MILP"].set_index("instance")
files = (glob.glob("experiments/revision2/factors/eval_inst_p*.csv") + glob.glob("experiments/revision/eval/new_inst_p*.csv") + ["experiments/revision/exp3_sdlimit/ppo_count/ppo_inst_p0.csv"]
         + [str(Path.home() / "mnt/Paper Mahrani/longer_training/stageB/inst_masked_v10.csv")])
I = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates(["policy", "instance"], keep="first")
U = pd.read_csv("budget_runs/unified/unified_all.csv"); st = U[U.family.str.startswith("static")][["ful", "OR_median"]].sort_values("ful").to_numpy()
env = []
for f, o in st[::-1]:
    if not env or o < env[-1][1]: env.append((f, o))
env = np.array(env[::-1])
GROUPS = {"A0 clean, look-ahead training, gamma 0.99 (Exp. 2)": r"^A0_mask_clean_lookahead_v3_sp3000_seed\d+ val@",
          "A0 clean, look-ahead training, gamma 1": r"^A0_mask_g1scratch_v3_sp3000_seed\d+ val@",
          "A0 clean, gamma 0.99, final ckpt": r"^A0_mask_clean_lookahead_v3_sp3000_seed\d+ final@",
          "A0 clean, gamma 1, final ckpt": r"^A0_mask_g1scratch_v3_sp3000_seed\d+ final@",
          "Final config (as run: gamma 0.99), best val.": r"^M_milp_la s4\d val@",
          "Final config, gamma 1, best val.": r"^M_milp_la_g1final_v3_sp3000_seed\d+ val@",
          "Final config (gamma 0.99), final ckpt": r"^M_milp_la s4\d (last|val@1000k)",
          "Final config, gamma 1, final ckpt": r"^M_milp_la_g1final_v3_sp3000_seed\d+ final@",
          "R2 (economic): 8x32, no baseline [Table 7]": r"^M_milp_econ s4\d val@",
          "+ baseline only (8x32)": r"^M_milp_econ_baseonly_v3_sp3000_seed\d+ val@",
          "+ 16x72 rollout only (no baseline)": r"^M_milp_econ_cfgonly_v3_sp3000_seed\d+ val@",
          "+ both = R2 (economic), relative [Table 7]": r"^M_milp_lownoise s4\d val@"}
rows = []
for lab, pat in GROUPS.items():
    g0 = I[I.policy.str.contains(pat, regex=True)]
    for p, g in g0.groupby("policy"):
        g = g.set_index("instance").loc[M.index]
        rows.append(dict(group=lab, policy=p, OR=g.OR.median(), gap=100 * (g.OR / M.OR - 1).mean(), pen_gap=100 * (g.pen / M.pen - 1).mean(), ful=g.ful.mean(), fleet=g.units.mean(),
                         rho=g.rho.mean(), feasible=int((g.unserved < 1).sum()), frontier_gap=100 * (g.OR.median() / np.interp(g.ful.mean(), env[:, 0], env[:, 1]) - 1)))
S = pd.DataFrame(rows); S.to_csv("experiments/revision2/factors/factors_per_seed.csv", index=False)
G = S.groupby("group", sort=False)[["OR", "gap", "pen_gap", "ful", "fleet", "rho", "feasible", "frontier_gap"]].agg(["mean", "std"]); G.insert(0, "n", S.groupby("group", sort=False).size())
G.round(3).to_csv("experiments/revision2/factors/factors_mean_sd.csv"); pd.set_option("display.width", 260); print(G.round(3).to_string())
