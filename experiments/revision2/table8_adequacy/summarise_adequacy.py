"""Table 8 adequacy: unserved energy of the restricted (fixed) MILP solutions, re-solved with the study's settings."""
import pandas as pd, numpy as np, glob
V = pd.concat([pd.read_csv(f) for f in glob.glob("adequacy_p*.csv")]).assign(machine="vm"); C = pd.read_csv("adequacy_cloud_50_69.csv")
A = pd.concat([V[(V.instance < 50) | (V.instance >= 70)], C]).drop_duplicates(["instance", "config"]); assert len(A) == 1800, len(A)
W = pd.read_csv("../heldout80/warm_full_runs.csv").set_index(["instance", "config"])
A["obj_orig"] = [W.loc[(i, c), "obj"] for i, c in zip(A.instance, A.config)]; A["obj_diff_pct"] = 100 * (A.obj / A.obj_orig - 1)
A["src"] = A.config.str.split("_").str[0]; A["thr"] = A.config.str.split("_").str[1]; A["fam"] = A.src.str.replace(r"\d+$", "", regex=True)
S = A.groupby(["fam", "src", "thr"]).agg(feasible=("unserved", lambda u: 100 * (u < 1).mean()), uns_mean=("unserved", "mean"), uns_p99=("unserved", lambda u: np.percentile(u, 99)),
        uns_max=("unserved", "max"), spill_mean=("spill", "mean"), optimal=("status", lambda s: 100 * (s == "Optimal").mean()),
        rerun_obj_diff_abs_mean=("obj_diff_pct", lambda d: d.abs().mean()), rerun_obj_diff_max=("obj_diff_pct", lambda d: d.abs().max())).reset_index()
G = S.groupby(["fam", "thr"]).agg(seeds=("src", "size"), feasible=("feasible", "mean"), feasible_min=("feasible", "min"), feasible_max=("feasible", "max"), uns_mean=("uns_mean", "mean"),
        uns_max=("uns_max", "max"), rerun_obj_diff_abs_mean=("rerun_obj_diff_abs_mean", "mean")).reset_index().round(3)
A.to_csv("adequacy_all.csv", index=False); S.round(3).to_csv("adequacy_per_seed.csv", index=False); G.to_csv("adequacy_summary.csv", index=False)
pd.set_option("display.width", 220); print(G.to_string(index=False))
H = A[A.instance >= 20].groupby(["fam", "thr"]).apply(lambda g: pd.Series(dict(feasible=100 * (g.unserved < 1).mean(), uns_mean=g.unserved.mean()))).round(2)
print("\nheld-out 80:\n", H.to_string())
