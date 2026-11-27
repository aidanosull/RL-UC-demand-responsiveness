"""Revision evaluation: each listed checkpoint on the 100 test instances under the 4 h look-ahead dispatcher, exactly as
scripts/unified_eval100.py (same per-instance fields), plus shutdown-limit violations of the dispatched schedule.
usage: python eval_rev.py SPECS.csv OUTPREFIX PART NPARTS     SPECS.csv columns: policy,family,path (path without .zip)"""
import sys, os, time; sys.path.insert(0, "scripts"); exec(open("scripts/_uc_core.py").read())
if os.environ.get("OBS_PREV") == "1": exec(open("experiments/revision2/obs_prev/v3p.py").read()); UCOnlyEnvV3 = UCOnlyEnvV3P
from stageA_common import load_policy as _lp
from sb3_contrib import MaskablePPO
exec(open("experiments/revision2/eval3/count_fns.py").read())
def load_policy(path, npath, env_obj):
    return count_policy(path, env_obj) if "count" in path else _lp(path, npath, env_obj)
specs, outp, part, nparts = pd.read_csv(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); T0 = time.time(); BUD = float(os.environ.get("BUDGET", "1e9"))
res_csv, inst_csv = Path(f"{outp}_summary_p{part}.csv"), Path(f"{outp}_inst_p{part}.csv"); DONE = set(pd.read_csv(res_csv).policy) if res_csv.exists() else set()
e2 = UCOnlyEnv(test_episodes, spill_penalty=3000, random_reset=False, state_version="v2", obs_window=72)
e3 = UCOnlyEnvV3(test_episodes, spill_penalty=3000, random_reset=False, obs_window=72)
LIM = pd.read_csv("experiments/revision/exp3_sdlimit/unit_limits.csv").set_index("generator").loc[e3.generator_names]; SDL = LIM.shutdown_limit.to_numpy(float)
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
for _, sp in specs.iterrows():
    if sp.policy in DONE or (hash(sp.policy) if False else list(specs.policy).index(sp.policy)) % nparts != part: continue
    if time.time() - T0 > BUD: break
    e = e3; pol = load_policy(sp.path + ".zip", sp.path + "_obsnorm.pkl", e); rowsI = []
    for i in range(100):
        tr = apply_ed_to_uc(e, pol, dispatch_lookahead, test_episodes, i)
        n_on = np.array([a.sum() for a in tr["on"]], float); nd = tr["net_demand"].to_numpy(float)
        rho = np.corrcoef(n_on, nd)[0, 1] if n_on.std() > 1e-9 and nd.std() > 1e-9 else np.nan
        th = test_episodes[i]["thermal_df"]; p0 = th["init_power"].to_numpy(float); u0 = ((p0 > 1e-6) | (th["init_status"].to_numpy(float) > 0)).astype(int)
        on_ = np.array(list(tr["on"])); prev = np.vstack([u0, on_[:-1]]); P_ = np.array(list(tr["dispatch"])); prevP = np.vstack([np.where(u0 == 1, p0, 0.0), P_[:-1]])
        pm = np.array([e.pmax[a == 1].sum() for a in tr["on"]]); ok = nd > 1
        nl = sum(float(e.cost_curve_usd[k][0]) * on_[t, k] for t in range(len(on_)) for k in range(e.n_gen))
        w = (prev == 1) & (on_ == 0); v = w & (prevP > SDL[None, :] + 1e-3)
        rowsI.append(dict(margin=float(np.median(pm[ok] / nd[ok])), noload=nl, policy=sp.policy, family=sp.family, instance=i, OR=(tr["fuel_cost"].sum() + tr["startup_cost"].sum()) / BT[i], pen=tr["cost"].sum() / BT[i],
                          ful=100 * max(0, 1 - tr["unserved"].sum() / max(np.maximum(0, nd).sum(), 1e-6)), units=n_on.mean(), rho=rho, amp=n_on.std(),
                          spill=tr["spill"].sum(), unserved=tr["unserved"].sum(), starts=int(((on_ == 1) & (prev == 0)).sum()), fuel=tr["fuel_cost"].sum(), startup=tr["startup_cost"].sum(),
                          shutdowns=int(w.sum()), sd_viol=int(v.sum()), sd_viol_MW=float(np.maximum(0, prevP - SDL[None, :])[v].sum()), sd_viol_hour1=int(v[0].sum())))
    R = pd.DataFrame(rowsI); R.to_csv(inst_csv, mode="a", header=not inst_csv.exists(), index=False)
    row = dict(policy=sp.policy, family=sp.family, path=sp.path, n=len(R), OR_median=R.OR.median(), pen_median=R.pen.median(), ful=R.ful.mean(), units=R.units.mean(), rho=R.rho.mean(),
               unserved=R.unserved.mean(), feasible=int((R.unserved < 1).sum()), starts=R.starts.mean(), shutdowns=R.shutdowns.mean(), sd_viol=R.sd_viol.mean(), sd_viol_inst=int((R.sd_viol > 0).sum()))
    pd.DataFrame([row]).to_csv(res_csv, mode="a", header=not res_csv.exists(), index=False); print(f"{sp.policy}: OR {row['OR_median']:.4f} ful {row['ful']:.3f} units {row['units']:.2f} sdviol {row['sd_viol']:.2f} ({time.time()-T0:.0f}s)", flush=True)
