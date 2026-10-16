import sys, os; sys.path.insert(0, "scripts"); exec(open("scripts/_uc_core.py").read())
from stageA_common import load_policy
from scipy.stats import wilcoxon
D = Path("budget_runs/stageB"); rows = []
for f in sorted(D.glob("*_curve.csv")):
    g = pd.read_csv(f).sort_values("timesteps"); s = g.loc[g.val_ORpen_median.idxmin()]; fin = g.iloc[-1]
    for lab, r in [("val-selected", s), ("last", fin)]:
        rows.append(dict(config=r.config, seed=int(r.seed), point=lab, steps=int(r.timesteps), OR=r.test_OR_median, ful=r.test_fulfilment_pct,
                         on=r.test_mean_online, rho=r.test_rho, spill=r.test_spill_MWh))
R = pd.DataFrame(rows); R.to_csv(D / "stageB_summary.csv", index=False); pd.set_option("display.width", 200)
print(R.round(3).to_string(index=False))
# per-instance comparison with the rule + training-reward check, val-selected B2 models
FL = None
e = UCOnlyEnvV3(test_episodes, spill_penalty=3000, random_reset=False, obs_window=72)
FLc = np.array([c[-1] / max(m[-1], 1e-9) for m, c in zip(e.cost_curve_mw, e.cost_curve_usd)]); ORDER = np.argsort(FLc, kind="stable")
def rule(o, m=1.1):
    req = max(0.0, float(e.net_demand[e.t])); keep = e._legalise(np.zeros(e.n_gen, int)); bl = e._legalise(np.ones(e.n_gen, int)) == 0; cap = float(e.pmax[keep == 1].sum())
    for i in ORDER:
        if cap >= m * req: break
        if keep[i] == 0 and not bl[i]: keep[i] = 1; cap += e.pmax[i]
    return keep
def per_instance(pol):
    c, tc = [], []
    for i in range(100):
        tr = apply_ed_to_uc(e, pol, dispatch_proportional, test_episodes, i); c.append(tr["fuel_cost"].sum() + tr["startup_cost"].sum())
        o = _reset(e, i); done = False; t = 0.0
        while not done: o, r, done, inf = _step(e, pol(o)); t += inf["cost"]
        tc.append(t)
    return np.array(c), np.array(tc)
cr, tr_r = per_instance(rule); out = [dict(policy="merit-order rule m=1.1", train_cost_M=tr_r.mean() / 1e6)]
for _, r in R[(R.config == "B2_bc_ft_cons") & (R.point == "val-selected")].iterrows():
    p = D / f"ppo_B2_bc_ft_cons_v3_sp3000_seed{r.seed}_{r.steps}"
    c, tc = per_instance(load_policy(str(p) + ".zip", None, e)); d = 100 * (c / cr - 1)
    out.append(dict(policy=f"B2 seed {r.seed} @ {r.steps}", train_cost_M=tc.mean() / 1e6, median_cost_vs_rule_pct=np.median(d),
                    mean_cost_vs_rule_pct=d.mean(), instances_cheaper=int((d < 0).sum()), wilcoxon_p=wilcoxon(c, cr).pvalue))
print(pd.DataFrame(out).round(4).to_string(index=False)); pd.DataFrame(out).to_csv(D / "stageB_vs_rule.csv", index=False)
