"""Where do near-optimal policies differ from the thermal-only MILP? Economic dispatch, 34 MILP test instances."""
import sys, os, glob; sys.path.insert(0, "scripts"); exec(open("scripts/_uc_core.py").read())
from stageA_common import load_policy
D = Path("budget_runs/stage0"); M = pd.concat([pd.read_csv(f) for f in glob.glob(str(D / "milp_part*.csv"))]).drop_duplicates("instance").sort_values("instance").reset_index(drop=True)
inst = M.instance.tolist(); eps = [test_episodes[i] for i in inst]; B = M.bench.to_numpy()
e2 = UCOnlyEnv(eps, spill_penalty=3000, random_reset=False, state_version="v2", obs_window=72); e3 = UCOnlyEnvV3(eps, spill_penalty=3000, random_reset=False, obs_window=72)
n = e2.n_gen; FL = np.array([c[-1] / max(m[-1], 1e-9) for m, c in zip(e2.cost_curve_mw, e2.cost_curve_usd)]); ORDER = np.argsort(FL, kind="stable")
NOLOAD = np.array([c[0] for c in e2.cost_curve_usd])
def rule(e, m):
    def pol(o):
        req = max(0.0, float(e.net_demand[e.t])); keep = e._legalise(np.zeros(n, int)); bl = e._legalise(np.ones(n, int)) == 0; cap = float(e.pmax[keep == 1].sum())
        for k in ORDER:
            if cap >= m * req: break
            if keep[k] == 0 and not bl[k]: keep[k] = 1; cap += e.pmax[k]
        return keep
    return pol
U = {i: np.load(D / f"u_{i}.npy") for i in inst}
p = "budget_runs/stageB/ppo_B2_bc_ft_cons_v3_sp3000_seed43_325000"; b2 = load_policy(p + ".zip", None, e3)
POL = {"MILP": (e2, lambda j: (lambda o: U[inst[j]][:, e2.t])), "Rule m=1.0": (e2, lambda j: rule(e2, 1.0)), "B2 seed 43": (e3, lambda j: b2)}
S = {}; rows = []
for name, (e, pf) in POL.items():
    on_all, rec = [], []
    for j in range(len(eps)):
        tr = apply_ed_to_uc(e, pf(j), dispatch_economic, eps, j); on = np.array(list(tr["on"]))  # T x n
        req = tr["required_mw"].to_numpy(float); capon = on @ e.pmax; disp = np.array(list(tr["dispatch"]))
        noload = (on * NOLOAD).sum(); fuel = tr["fuel_cost"].sum(); su = tr["startup_cost"].sum()
        prev = np.vstack([((eps[j]["thermal_df"]["init_power"].to_numpy(float) > 1e-6) | (eps[j]["thermal_df"]["init_status"].to_numpy(float) > 0)).astype(int), on[:-1]])
        starts = ((on == 1) & (prev == 0)).sum(); stops = ((on == 0) & (prev == 1)).sum()
        rec.append(dict(OR=(fuel + su) / B[j], fuel_M=fuel / 1e6, noload_M=noload / 1e6, energy_M=(fuel - noload) / 1e6, startup_M=su / 1e6, units=on.sum(1).mean(),
                        starts=starts, stops=stops, margin_med=np.median(capon / np.maximum(req, 1)), margin_p10=np.percentile(capon / np.maximum(req, 1), 10),
                        unserved=tr["unserved"].sum(), spill=tr["spill"].sum(), avg_load_factor=(disp.sum(1) / np.maximum(capon, 1)).mean()))
        on_all.append(on)
    S[name] = np.stack(on_all); R = pd.DataFrame(rec); rows.append(dict(policy=name, **R.mean().to_dict()))
T = pd.DataFrame(rows); pd.set_option("display.width", 250); print(T.round(3).to_string(index=False)); T.to_csv(D / "diag_vs_milp_summary.csv", index=False)
# unit-level usage differences (unit-hours per instance) vs MILP
uh = {k: v.sum(1).mean(0) for k, v in S.items()}   # n
U_df = pd.DataFrame({"unit": e2.generator_names, "pmax": e2.pmax, "pmin": e2.pmin, "fullload_cost": FL.round(1), "noload_$h": NOLOAD.round(0), "startup_$": e2.startup_cost_arr.round(0),
                     "min_up": e2.min_up, "min_down": e2.min_down, "merit_rank": np.argsort(ORDER), "MILP_h": uh["MILP"].round(1),
                     "B2_minus_MILP_h": (uh["B2 seed 43"] - uh["MILP"]).round(1), "Rule_minus_MILP_h": (uh["Rule m=1.0"] - uh["MILP"]).round(1)})
U_df.to_csv(D / "diag_vs_milp_units.csv", index=False)
show = U_df.reindex(U_df.B2_minus_MILP_h.abs().sort_values(ascending=False).index).head(12)
print("\nUnits with the largest usage differences (unit-hours per 72-h instance):"); print(show.to_string(index=False))
# agreement of on/off decisions
for k in ["B2 seed 43", "Rule m=1.0"]:
    a, m_ = S[k], S["MILP"]; print(f"{k}: on/off agreement with MILP {100*(a == m_).mean():.1f}% | committed by both {((a==1)&(m_==1)).sum()/m_.sum()*100:.1f}% of MILP unit-hours | extra unit-hours not in MILP {((a==1)&(m_==0)).sum()/m_.sum()*100:.1f}%")
