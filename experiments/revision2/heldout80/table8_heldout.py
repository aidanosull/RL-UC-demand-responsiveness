"""Table 8 recomputed on the 80 test instances not used in the warm-start pilot (instances 20-99), beside all 100.
Inputs: warm_full_runs.csv (all solves; gap and speed-up already relative to the per-instance best unrestricted solution
and to the unrestricted solve), check_runs.csv (heuristic and matched-count controls)."""
import pandas as pd, numpy as np
D = pd.read_csv("warm_full_runs.csv"); C = pd.read_csv("check_runs.csv")
C["src"] = C.config.str.split("_fo").str[0]; C["thr"] = C.config.str.extract(r"_(fo\d+)$")[0].fillna("heur")
C["fam"] = np.where(C.config.str.startswith("rulefix"), "heuristic_" + C.config.str.split("_").str[1], "bc_matched")
A = pd.concat([D[["instance", "config", "fam", "src", "thr", "gap", "speedup", "n_fixed", "status", "t"]], C[["instance", "config", "fam", "src", "thr", "gap", "speedup", "n_fixed", "status", "t"]]])
rows = []
for name, sub in [("all100", A), ("heldout80", A[A.instance >= 20]), ("pilot20", A[A.instance < 20])]:
    S = sub.groupby(["fam", "src", "thr"]).agg(n=("instance", "size"), sp_geo=("speedup", lambda v: np.exp(np.log(v).mean())), gap_mean=("gap", "mean"),
            gap_max=("gap", "max"), w01=("gap", lambda v: (v <= 0.1).mean() * 100), fixed=("n_fixed", lambda v: (v / 3672).mean() * 100),
            solved=("status", lambda v: (v == "Optimal").mean() * 100)).reset_index()
    G = S.groupby(["fam", "thr"]).agg(seeds=("src", "size"), sp_geo=("sp_geo", "mean"), sp_sd=("sp_geo", "std"), gap_mean=("gap_mean", "mean"), gap_sd=("gap_mean", "std"),
            gap_max=("gap_max", "max"), w01=("w01", "mean"), fixed=("fixed", "mean"), solved=("solved", "mean")).reset_index(); G.insert(0, "subset", name); rows.append(G)
R = pd.concat(rows); R.to_csv("table8_by_subset.csv", index=False)
P = R.pivot_table(index=["fam", "thr"], columns="subset", values=["sp_geo", "gap_mean", "gap_max", "w01"]).round(2)
pd.set_option("display.width", 250); print(P[[c for c in P.columns if c[1] != "pilot20"]].to_string())
# reference-solve timeouts on each subset
for name, sub in [("all100", D), ("heldout80", D[D.instance >= 20])]:
    n = sub[sub.config == "none"]; print(name, "unrestricted solve at time limit: %.0f%%" % (100 * (n.status != "Optimal").mean()))
