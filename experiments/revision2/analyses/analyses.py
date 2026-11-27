"""Reviewer-response analyses from existing results (no new training or solves).
A1 unserved-energy distributions (R5-5, R1-4, R2-5); A2 paired, instance x seed bootstrap CIs (R5-7, R4-3, R2-5);
A3 MILP objective vs replay through the evaluation dispatcher (R5 add. 2); A4 warm-start runtimes, timeouts and time-to-target (R5-6, R1-5, R2-3)."""
import pandas as pd, numpy as np, glob, re
B = "../../../budget_runs"; rng = np.random.default_rng(0); pd.set_option("display.width", 250)
I = pd.concat([pd.read_csv(f) for f in [f"{B}/unified/inst_all.csv"] + glob.glob(f"{B}/unified100_lookahead/inst_*.csv") + glob.glob("../../revision/eval/new_inst_p*.csv")
               + ["../../revision/exp3_sdlimit/ppo_count/ppo_inst_p0.csv", str(__import__("pathlib").Path.home() / "mnt/Paper Mahrani/longer_training/stageB/inst_masked_v10.csv")]])
I = I.drop_duplicates(["policy", "instance"], keep="last")
M = I[I.policy.str.startswith("MILP commitment")].set_index("instance").sort_index()
SEL = {"MILP optimum": r"^MILP commitment", "Rule m=1.0": r"^Merit-order rule m=1\.0$", "Rule m=1.1": r"^Merit-order rule m=1\.1$", "Rule m=1.2": r"^Merit-order rule m=1\.2$",
       "Imitation-only (MILP)": r"^BC copy of MILP$", "B2 conservative": r"^B2_bc_ft_cons s4\d val@", "Conservative MILP, clean, relative": r"^M_milp_clean s4\d ",
       "Final configuration (best val.)": r"^M_milp_la s4\d val@", "Final configuration (final)": r"^M_milp_la s4\d (last|val@1000k)"}
# ---------- A1
rows = []
for lab, pat in SEL.items():
    g = I[I.policy.str.contains(pat, regex=True)]; u = g.unserved.to_numpy()
    rows.append(dict(policy=lab, runs=g.policy.nunique(), feasible_pct=100 * (u < 1).mean(), mean=u.mean(), median=np.median(u), p90=np.percentile(u, 90), p99=np.percentile(u, 99), max=u.max(),
                     share_of_demand_max_pct=np.nan))
A1 = pd.DataFrame(rows).round(2); A1.to_csv("A1_unserved_distribution.csv", index=False); print("A1 unserved energy per instance (MWh), pooled over seeds\n", A1.drop(columns="share_of_demand_max_pct").to_string(index=False))
# ---------- A2: paired differences, two-level bootstrap (instances and seeds resampled)
def per_seed(pat, col):
    g = I[I.policy.str.contains(pat, regex=True)].copy(); g["ratio"] = g[col] / g.instance.map(M[col]) - 1
    return g.pivot(index="instance", columns="policy", values="ratio").loc[M.index]
def boot_diff(a, b, nb=4000):
    a, b = a.to_numpy() * 100, b.to_numpy() * 100; n = a.shape[0]; est = a.mean() - b.mean(); bs = []
    for _ in range(nb):
        ii = rng.integers(0, n, n); sa = rng.integers(0, a.shape[1], a.shape[1]); sb = rng.integers(0, b.shape[1], b.shape[1])
        bs.append(a[ii][:, sa].mean() - b[ii][:, sb].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5]); return est, lo, hi
CMP = [("Final configuration vs B2 conservative", r"^M_milp_la s4\d val@", r"^B2_bc_ft_cons s4\d val@"),
       ("Final configuration vs conservative MILP clean relative (economic training)", r"^M_milp_la s4\d val@", r"^M_milp_clean s4\d "),
       ("Clean relative vs R2 (economic) relative", r"^M_milp_clean s4\d ", r"^M_milp_lownoise s4\d val@"),
       ("R2 (economic) relative vs R2 (economic)", r"^M_milp_lownoise s4\d val@", r"^M_milp_econ s4\d val@"),
       ("Final configuration vs rule m=1.2", r"^M_milp_la s4\d val@", r"^Merit-order rule m=1\.2$")]
rows = []
for lab, pa, pb in CMP:
    for col, name in [("OR", "gap"), ("pen", "penalised gap")]:
        e, lo, hi = boot_diff(per_seed(pa, col), per_seed(pb, col)); rows.append(dict(comparison=lab, metric=name, diff_pp=e, ci_lo=lo, ci_hi=hi))
A2 = pd.DataFrame(rows).round(2); A2.to_csv("A2_paired_bootstrap.csv", index=False); print("\nA2 paired differences in gap to MILP (percentage points), 95% CI resampling instances and seeds\n", A2.to_string(index=False))
# warm start: fine-tuned PPO vs imitation-only at matched count, per-instance gap differences
W = pd.read_csv("warm_full_runs.csv"); C = pd.read_csv("check_runs.csv")
def wpiv(df, pat): g = df[df.config.str.match(pat)]; return g.pivot(index="instance", columns="config", values="gap").sort_index()
rows = []
for thr, mc in [("fo001", "bcm\\d_fo001"), ("fo02", "bcm\\d_fo02")]:
    a = wpiv(W, rf"ppo4\d_{thr}$"); b = wpiv(C, rf"{mc}$"); b = b.loc[a.index]
    for nm, (x, y) in {"mean gap": (a, b)}.items():
        e, lo, hi = boot_diff(x / 100, y / 100); rows.append(dict(comparison=f"PPO fixing vs imitation-only matched count, {thr}", metric="mean cost above best (pp)", diff_pp=e, ci_lo=lo, ci_hi=hi))
    for s_ in a.columns: rows.append(dict(comparison=f"per-seed PPO {s_}", metric="mean / p95 / max gap (%)", diff_pp=a[s_].mean(), ci_lo=np.percentile(a[s_], 95), ci_hi=a[s_].max()))
    for s_ in b.columns: rows.append(dict(comparison=f"per-seed imitation {s_}", metric="mean / p95 / max gap (%)", diff_pp=b[s_].mean(), ci_lo=np.percentile(b[s_], 95), ci_hi=b[s_].max()))
A2w = pd.DataFrame(rows).round(3); A2w.to_csv("A2_warmstart_paired.csv", index=False); print("\nA2 warm start (columns: estimate, lo/hi CI; for per-seed rows: mean, p95, max)\n", A2w.to_string(index=False))
# ---------- A3: MILP objective vs replay through the look-ahead evaluation dispatcher
S0 = pd.concat([pd.read_csv(f) for f in glob.glob(f"{B}/stage0/milp_part*.csv")]).drop_duplicates("instance").set_index("instance").sort_index()
import os, sys; os.chdir("../../.."); sys.path.insert(0, "scripts"); exec(open("scripts/_uc_core.py").read().split("valid_episodes = load_episodes")[0] + "\ntest_episodes = load_episodes(test_dirs, max_n=N_TEST, seed=99)\n" if False else open("scripts/_uc_core.py").read()); os.chdir("experiments/revision2/analyses")
unav = pd.Series({i: 500.0 * float(np.maximum(0, -np.asarray(test_episodes[i]["net_demand"], float)[:72]).sum()) for i in range(100)})   # renewable surplus spill, priced in evaluation, outside the MILP
rep_pen = M.pen * S0.bench - unav; rep_prod = M.OR * S0.bench
d_pen = 100 * (rep_pen / S0.milp_obj - 1); d_prod = 100 * (rep_prod / (S0.milp_fuel + S0.milp_startup) - 1)
A3 = pd.DataFrame(dict(replay_minus_milp_penalised_pct=d_pen, replay_minus_milp_production_pct=d_prod, replay_unserved=M.unserved, milp_unserved=S0.milp_unserved, status=S0.milp_status, milp_gap_pct=100 * S0.milp_gap))
A3.to_csv("A3_milp_replay_per_instance.csv")
print("\nA3 replayed MILP schedule vs MILP objective (%%): penalised mean %.3f median %.3f max %.3f min %.3f | production mean %.3f max %.3f | replay unserved max %.2f MWh"
      % (d_pen.mean(), d_pen.median(), d_pen.max(), d_pen.min(), d_prod.mean(), d_prod.max(), M.unserved.max()))
# ---------- A4: runtimes, timeouts, time to target quality (incl. preparation time)
W["t"] = W.t_prep + W.t_solve
def first_time(r, target):
    if r.config != "none" and "_fo" not in r.config and r.start_obj <= target: return r.t_prep
    tr = str(r.traj)
    if tr in ("nan", ""): return np.inf
    for x in tr.split(";"):
        a, b = map(float, x.split(":"))
        if b <= target: return a + r.t_prep
    return np.inf
best = W[W.config.isin(["none", "rule", "ppo42", "bc0", "scratch42"])].groupby("instance")["obj"].min()
rows = []
for cfg in ["none", "ppo42", "ppo42_fo001", "ppo42_fo02", "ppo42_fo05", "ppo43_fo02", "ppo44_fo02", "bc0_fo001", "bc0_fo02"]:
    g = W[W.config == cfg]
    r = dict(config=cfg, t_median=g.t.median(), t_mean=g.t.mean(), timeout_pct=100 * (g.status != "Optimal").mean())
    for tol in [0.001, 0.005, 0.01]:
        tt = np.array([first_time(x, best[x.instance] * (1 + tol)) for _, x in g.iterrows()])
        r[f"reach_{tol*100:g}pct_pct"] = 100 * np.isfinite(tt).mean(); r[f"t_to_{tol*100:g}pct_median"] = np.median(np.where(np.isfinite(tt), tt, 1e9)) if np.isfinite(tt).mean() > .5 else np.inf
    rows.append(r)
A4 = pd.DataFrame(rows).round(2); A4.to_csv("A4_runtime_time_to_target.csv", index=False)
print("\nA4 warm-start runtimes (s; 100 s limit), timeouts, share reaching 0.1/0.5/1% of best and median time to reach\n", A4.to_string(index=False))
