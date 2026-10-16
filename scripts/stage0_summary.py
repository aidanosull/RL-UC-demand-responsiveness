import sys, os, glob; sys.path.insert(0, "scripts"); exec(open("scripts/_uc_core.py").read())
from stageA_common import load_policy
D = Path("budget_runs/stage0"); M = pd.concat([pd.read_csv(f) for f in glob.glob(str(D / "milp_part*.csv"))]).drop_duplicates("instance").sort_values("instance").reset_index(drop=True)
inst = M.instance.tolist(); eps = [test_episodes[i] for i in inst]; B = M.bench.to_numpy()
e2 = UCOnlyEnv(eps, spill_penalty=3000, random_reset=False, state_version="v2", obs_window=72); e3 = UCOnlyEnvV3(eps, spill_penalty=3000, random_reset=False, obs_window=72)
FL = np.array([c[-1] / max(m[-1], 1e-9) for m, c in zip(e2.cost_curve_mw, e2.cost_curve_usd)]); ORDER = np.argsort(FL, kind="stable")
def rule(e, m=1.1):
    def pol(o):
        req = max(0.0, float(e.net_demand[e.t])); keep = e._legalise(np.zeros(e.n_gen, int)); bl = e._legalise(np.ones(e.n_gen, int)) == 0; cap = float(e.pmax[keep == 1].sum())
        for k in ORDER:
            if cap >= m * req: break
            if keep[k] == 0 and not bl[k]: keep[k] = 1; cap += e.pmax[k]
        return keep
    return pol
ED_FN = dispatch_economic if os.environ.get('EVAL_ED','prop')=='econ' else dispatch_proportional
def evalp(e, polf):
    R = []
    for j in range(len(eps)):
        pol = polf(j); tr = apply_ed_to_uc(e, pol, ED_FN, eps, j); nd = tr["net_demand"].to_numpy(float)
        R.append(dict(OR=(tr["fuel_cost"].sum() + tr["startup_cost"].sum()) / B[j], ful=max(0, 1 - tr["unserved"].sum() / max(np.maximum(0, nd).sum(), 1e-6)) * 100,
                      on=np.mean([o.sum() for o in tr["on"]]), overrides=0))
    return pd.DataFrame(R)
U = {i: np.load(D / f"u_{i}.npy") for i in inst}
def bench_on(ep, e):
    bo = pd.DataFrame(ep["output_json"]["Is on"]); Mx = np.zeros((72, e.n_gen), int)
    for k, g in enumerate(e.generator_names):
        if g in bo.columns: Mx[:, k] = (bo[g].to_numpy(float)[:72] > 0.5).astype(int)
    return Mx
BON = [bench_on(ep, e2) for ep in eps]
pols = {"MILP commitment (thermal-only optimum)": (e2, lambda j: (lambda o: U[inst[j]][:, e2.t])),
        **{f"Merit-order rule m={m}": (e2, lambda j, m=m: rule(e2, m)) for m in [1.0, 1.05, 1.1, 1.15, 1.2]},
        "Benchmark commitment (with hydro/storage)": (e2, lambda j: (lambda o: BON[j][e2.t]))}
SB = pd.read_csv("budget_runs/stageB/stageB_summary.csv"); SA = pd.read_csv("budget_runs/stageA/stageA_val_selected.csv")
for _, r in SB[(SB.config == "B2_bc_ft_cons") & (SB.point == "val-selected")].iterrows():
    p = f"budget_runs/stageB/ppo_B2_bc_ft_cons_v3_sp3000_seed{r.seed}_{r.steps}"; pol = load_policy(p + ".zip", None, e3)
    pols[f"B2 (BC + PPO) seed {r.seed}"] = (e3, lambda j, pol=pol: pol)
for _, r in SA[SA.config == "A0_mask"].iterrows():
    p = f"budget_runs/stageA/ppo_A0_mask_v3_sp3000_seed{r.seed}_{r.steps}"; pol = load_policy(p + ".zip", p + "_obsnorm.pkl", e3)
    pols[f"A0 (masked PPO) seed {r.seed}"] = (e3, lambda j, pol=pol: pol)
res = {}; rows = []
for name, (e, pf) in pols.items():
    res[name] = evalp(e, pf); d = res[name]
    rows.append(dict(policy=name, n=len(d), OR_median=d.OR.median(), OR_mean=d.OR.mean(), ful=d.ful.mean(), units=d.on.mean()))
T = pd.DataFrame(rows); base = res["MILP commitment (thermal-only optimum)"].OR.to_numpy()
T["mean_gap_to_MILP_pct"] = [100 * np.mean(res[k].OR.to_numpy() / base - 1) for k in T.policy]
T["median_gap_to_MILP_pct"] = [100 * np.median(res[k].OR.to_numpy() / base - 1) for k in T.policy]
extra = pd.DataFrame([dict(policy="MILP, continuous optimal dispatch", n=len(M), OR_median=M.OR_milp.median(), OR_mean=M.OR_milp.mean(), ful=100 * (1 - M.milp_unserved.sum() / M.req_MWh.sum()), units=M.milp_units.mean()),
                      dict(policy="Rule commitment, continuous optimal dispatch", n=len(M), OR_median=M.OR_rule_optED.median(), OR_mean=M.OR_rule_optED.mean(), ful=100 * (1 - M.rule_optED_unserved.sum() / M.req_MWh.sum()), units=M.rule_optED_units.mean())])
T = pd.concat([T, extra]); pd.set_option("display.width", 220); print(T.round(3).to_string(index=False))
print(f"\nMILP: optimal status on {int((M.milp_status=='Optimal').sum())}/{len(M)}, max gap {M.milp_gap.max():.4f}, median solve {M.milp_solve_s.median():.0f}s")
T.to_csv(D / f"stage0_comparison_{os.environ.get('EVAL_ED','prop')}.csv", index=False)
pd.DataFrame({k: v.OR for k, v in res.items()}, index=inst).to_csv(D / f"stage0_per_instance_OR_{os.environ.get('EVAL_ED','prop')}.csv")
