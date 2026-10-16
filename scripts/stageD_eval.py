"""Evaluate teacher-imitation policies under economic dispatch: 100 test instances + paired gap to MILP on the 34 solved ones."""
import sys, os, glob; sys.path.insert(0, "scripts"); exec(open("scripts/_uc_core.py").read())
from stageA_common import load_policy
OUT = Path("budget_runs/stageD"); WHICH = sys.argv[1] if len(sys.argv) > 1 else "all"
M = pd.concat([pd.read_csv(f) for f in glob.glob("budget_runs/stage0/milp_part*.csv")]).drop_duplicates("instance").set_index("instance")
e2 = UCOnlyEnv(test_episodes, spill_penalty=3000, random_reset=False, state_version="v2", obs_window=72); e3 = UCOnlyEnvV3(test_episodes, spill_penalty=3000, random_reset=False, obs_window=72)
def bench_cost(ep):
    g2i = {g: i for i, g in enumerate(e2.generator_names)}; oj = ep["output_json"]; b = 0.0
    bt = pd.DataFrame(oj["Thermal production (MW)"]); bo = pd.DataFrame(oj["Is on"]); gc = [c for c in bt.columns if c.lower() != "hour"]; bd, bn = bt[gc].to_numpy(float), bo[gc].to_numpy(float)
    for t in range(len(bd)):
        for j, col in enumerate(gc):
            if col in g2i:
                i = g2i[col]
                if bd[t, j] > 1e-9: b += float(np.interp(bd[t, j], np.asarray(e2.cost_curve_mw[i], float), np.asarray(e2.cost_curve_usd[i], float)))
                if t > 0 and bn[t, j] > 0.5 and bn[t-1, j] < 0.5: b += e2.startup_cost_arr[i]
    return b
BT = np.array([bench_cost(ep) for ep in test_episodes])
FL = np.array([c[-1] / max(m[-1], 1e-9) for m, c in zip(e2.cost_curve_mw, e2.cost_curve_usd)]); ORDER = np.argsort(FL, kind="stable")
def rule(m):
    def pol(o):
        e = e2; req = max(0.0, float(e.net_demand[e.t])); keep = e._legalise(np.zeros(e.n_gen, int)); bl = e._legalise(np.ones(e.n_gen, int)) == 0; cap = float(e.pmax[keep == 1].sum())
        for k in ORDER:
            if cap >= m * req: break
            if keep[k] == 0 and not bl[k]: keep[k] = 1; cap += e.pmax[k]
        return keep
    return pol
P = {}
if WHICH in ("all", "ref"):
    for m in [1.0, 1.05, 1.1]: P[f"Merit-order rule m={m}"] = (e2, rule(m))
    for f in ["bc_rule_std", "bc_milp_std"]:
        if (OUT / f"{f}.zip").exists(): P[f"Copy only: {f}"] = (e3, load_policy(str(OUT / f"{f}.zip"), None, e3))
if WHICH.startswith("rl"):
    for f in sorted(OUT.glob((WHICH.split(":")[1] if ":" in WHICH else "") + "*_curve.csv")):
        g = pd.read_csv(f); s = g.loc[g.val_ORpen_median.idxmin()]; p = OUT / f"ppo_{s.config}_{s.env}_seed{int(s.seed)}_{int(s.timesteps)}"
        P[f"{s.config} s{int(s.seed)} @{int(s.timesteps)//1000}k"] = (e3, load_policy(str(p) + ".zip", str(p) + "_obsnorm.pkl", e3))
rows = []; PEN_ALL = {}
U = {i: np.load(f'budget_runs/stage0/u_{i}.npy') for i in M.index}
if WHICH == 'milp': P = {'MILP commitment (hourly econ ED)': (e2, None)}
for name, (e, pol) in P.items():
    OR, ful, on, PEN = [], [], [], []
    rng_idx = [i for i in M.index] if name.startswith('MILP') else range(100)
    for i in range(100):
        if name.startswith('MILP') and i not in M.index: OR.append(np.nan); ful.append(np.nan); on.append(np.nan); PEN.append(np.nan); continue
        pol_i = (lambda o, i=i: U[i][:, e2.t]) if name.startswith('MILP') else pol
        tr = apply_ed_to_uc(e, pol_i, {'econ': dispatch_economic, 'lookahead': dispatch_lookahead}[os.environ.get('EVAL_ED', 'econ')], test_episodes, i); nd = tr["net_demand"].to_numpy(float)
        OR.append((tr["fuel_cost"].sum() + tr["startup_cost"].sum()) / BT[i]); ful.append(100 * max(0, 1 - tr["unserved"].sum() / max(np.maximum(0, nd).sum(), 1e-6))); on.append(np.mean([o.sum() for o in tr["on"]])); PEN.append(tr["cost"].sum() / BT[i])
    OR = np.array(OR); PEN = np.array(PEN); idx = [i for i in M.index]; milp = M.loc[idx, "OR_milp"].to_numpy()
    PEN_ALL[name] = PEN
    rows.append(dict(policy=name, OR_median_100=np.nanmedian(OR), OR_mean_100=np.nanmean(OR), ful=np.nanmean(ful), units=np.nanmean(on), pen_mean_34=np.nanmean(PEN[idx]), gap_to_MILP_mean_pct_34=100 * np.mean(OR[idx] / milp - 1), gap_to_MILP_median_pct_34=100 * np.median(OR[idx] / milp - 1)))
    print(rows[-1]["policy"], {k: round(v, 3) for k, v in rows[-1].items() if k != "policy"}, flush=True)
pd.DataFrame(rows).to_csv(OUT / f"stageD_eval_{os.environ.get('EVAL_ED','econ')}_{WHICH.replace(':','_')}.csv", index=False)
