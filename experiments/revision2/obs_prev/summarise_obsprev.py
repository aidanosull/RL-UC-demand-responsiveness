"""Previous-dispatch observation: Table 6/7 metrics (100 test instances, look-ahead dispatch) beside the original runs."""
import pandas as pd, numpy as np, glob, re
ref = pd.concat([pd.read_csv(f) for f in glob.glob("budget_runs/unified100_lookahead/inst_ref_p*.csv")]); M = ref[ref.family == "MILP"].set_index("instance")
files = glob.glob("experiments/revision2/obs_prev/eval_inst_p*.csv") + glob.glob("experiments/revision/eval/new_inst_p*.csv") + ["experiments/revision/exp3_sdlimit/ppo_count/ppo_inst_p0.csv"]
I = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates(["policy", "instance"])
I = I[I.policy.str.contains("obsprev|clean_lookahead|^M_milp_la s4", regex=True)]
U = pd.concat([pd.read_csv(f) for f in glob.glob("budget_runs/unified/unified_all.csv")]); st = U[U.family.str.startswith("static")][["ful", "OR_median"]].sort_values("ful").to_numpy()
env = []
for f, o in st[::-1]:
    if not env or o < env[-1][1]: env.append((f, o))
env = np.array(env[::-1])
noise = {}
for f in glob.glob("experiments/revision2/obs_prev/runs/*_curve.csv") + glob.glob("experiments/revision/exp2_clean_scratch/runs/*lookahead*_curve.csv"):
    g = pd.read_csv(f).drop_duplicates("timesteps", keep="last"); tag = f.split("/")[-1][:-10]
    for _, r in g.iterrows(): noise[(tag, int(r.timesteps) // 1000)] = r.own_noise
C = pd.read_csv("experiments/revision/eval/control_noise_p0.csv")
for _, r in C.iterrows():
    s, t = re.search(r"s(\d+) @(\d+)", r.policy).groups(); noise[(f"M_milp_la_v3_sp3000_seed{s}", int(t) // 1000)] = r.own_noise
rows = []
for p, g in I.groupby("policy"):
    g = g.set_index("instance").loc[M.index]
    m = re.match(r"(\S+)_v3_sp3000_seed(\d+) (final|val)@(\d+)k", p) or re.match(r"(M_milp_la) s(\d+) (last|val)@(\d+)k", p)
    run, seed, ck, k = m[1], int(m[2]), {"last": "final"}.get(m[3], m[3]), int(m[4])
    tag = f"{run}_v3_sp3000_seed{seed}"
    rows.append(dict(run=run, seed=seed, ckpt=ck, kstep=k, OR=g.OR.median(), gap=100 * (g.OR / M.OR - 1).mean(), pen_gap=100 * (g.pen / M.pen - 1).mean(), ful=g.ful.mean(),
                     fleet=g.units.mean(), rho=g.rho.mean(), feasible=int((g.unserved < 1).sum()), frontier_gap=100 * (g.OR.median() / np.interp(g.ful.mean(), env[:, 0], env[:, 1]) - 1),
                     own_noise=noise.get((tag, k), np.nan)))
S = pd.DataFrame(rows)
add = []   # best-validation == final: list under both labels
for (r, s), g in S.groupby(["run", "seed"]):
    for lab in ["final", "val"]:
        if lab not in set(g.ckpt): x = g.iloc[0].copy(); x["ckpt"] = lab; add.append(x)
S = pd.concat([S, pd.DataFrame(add)]).sort_values(["run", "ckpt", "seed"]); S.to_csv("experiments/revision2/obs_prev/obsprev_per_seed.csv", index=False)
G = S.groupby(["run", "ckpt"])[["OR", "gap", "pen_gap", "ful", "fleet", "rho", "feasible", "frontier_gap", "own_noise"]].agg(["mean", "std"]).round(3)
G.to_csv("experiments/revision2/obs_prev/obsprev_mean_sd.csv"); pd.set_option("display.width", 250); print(G.to_string())
print(S[["run", "seed", "ckpt", "kstep", "fleet", "OR", "pen_gap", "feasible"]].round(3).to_string(index=False))
