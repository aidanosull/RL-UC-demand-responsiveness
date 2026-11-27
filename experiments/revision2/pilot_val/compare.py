"""Warm-start pilot: fixing ON+OFF vs OFF-only decisions. Validation instances (revision) beside the original test-instance pilot."""
import pandas as pd, numpy as np, glob
def load(pat):
    P = pd.concat([pd.read_csv(f) for f in glob.glob(pat)]); P = P[P.instance.astype(str) != "instance"]
    for c in ["instance", "n_fixed", "t_prep", "t_solve", "obj"]: P[c] = pd.to_numeric(P[c], errors="coerce")
    return P.drop_duplicates(["instance", "config"], keep="last").reset_index(drop=True)
def summ(P, label, confs):
    P = P[P.config.isin(confs)].copy(); keep = P.groupby("instance").config.nunique(); P = P[P.instance.isin(keep[keep == len(confs)].index)]
    P["t"] = P.t_prep + P.t_solve; best = P.groupby("instance")["obj"].min(); tn = P[P.config == "none"].set_index("instance").t
    P["gap_best"] = 100 * (P.obj / P.instance.map(best) - 1); P["sp"] = P.instance.map(tn) / P.t
    S = P.groupby("config").agg(n=("instance", "size"), fixed_pct=("n_fixed", lambda v: (v / 3672).mean() * 100), sp_geo=("sp", lambda v: np.exp(np.log(v).mean())),
        gap_mean=("gap_best", "mean"), gap_max=("gap_best", "max"), solved=("status", lambda v: (v == "Optimal").mean() * 100)).round(3)
    S.insert(0, "split", label); print(S.to_string()); return S
A = summ(load("pilot_p*.csv"), "validation", ["none", "ppo_fix", "ppo_fixoff", "bc_fix", "bc_fixoff"])
B = summ(load("../../../budget_runs/warm/pilot_p*.csv"), "test_first20", ["none", "ppo_fix", "ppo_fixoff", "bc_fix"])
pd.concat([A, B]).to_csv("pilot_comparison.csv")
