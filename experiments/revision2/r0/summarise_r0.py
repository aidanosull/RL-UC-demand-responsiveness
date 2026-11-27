import pandas as pd, numpy as np, glob
I = pd.concat([pd.read_csv(f) for f in glob.glob("experiments/revision2/r0/inst_r0_p*.csv")])
ref = pd.concat([pd.read_csv(f) for f in glob.glob("budget_runs/unified100_lookahead/inst_ref_p*.csv")]); M = ref[ref.family == "MILP"].set_index("instance")
U = pd.read_csv("budget_runs/unified/unified_all.csv"); st = U[U.family.str.startswith("static")][["ful", "OR_median"]].sort_values("ful").to_numpy(); env = []
for f, o in st[::-1]:
    if not env or o < env[-1][1]: env.append((f, o))
env = np.array(env[::-1]); rows = []
for (c, s), g in I.groupby(["config", "seed"]):
    g = g.set_index("instance").loc[M.index]
    rows.append(dict(config=c, seed=s, gap=100 * (g.OR / M.OR - 1).mean(), pen=100 * (g.pen / M.pen - 1).mean(), OR=g.OR.median(), ful=g.ful.mean(), fleet=g.units.mean(), rho=g.rho.mean(),
                     frontier=100 * (g.OR.median() / np.interp(g.ful.mean(), env[:, 0], env[:, 1]) - 1), feasible=int((g.unserved < 1).sum())))
S = pd.DataFrame(rows); S.to_csv("experiments/revision2/r0/r0_per_seed.csv", index=False)
G = S.groupby("config")[["gap", "pen", "OR", "ful", "fleet", "rho", "frontier", "feasible"]].agg(["mean", "std"]).round(3); G.to_csv("experiments/revision2/r0/r0_mean_sd.csv"); print(G.to_string()); print(S.round(3).to_string(index=False))
