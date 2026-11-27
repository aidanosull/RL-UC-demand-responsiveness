"""How much does the unobserved previous-hour dispatch matter? For each evaluated schedule (100 test instances,
look-ahead dispatch), compare every hour's dispatch with the dispatch the same commitment would get if ramp limits
relative to the previous hour's outputs were ignored. Reports how often a ramp limit binds and the hourly cost it adds.
usage: python ramp_binding.py NAME   (NAME in POLICIES below)"""
import sys, os, glob; sys.path.insert(0, "scripts"); exec(open("scripts/_uc_core.py").read())
from stageA_common import load_policy
name = sys.argv[1]; OUT = Path("experiments/revision2/obs_prev/ramp"); OUT.mkdir(parents=True, exist_ok=True)
e2 = UCOnlyEnv(test_episodes, spill_penalty=3000, random_reset=False, state_version="v2", obs_window=72)
e3 = UCOnlyEnvV3(test_episodes, spill_penalty=3000, random_reset=False, obs_window=72)
U = {i: np.load(f"budget_runs/stage0/u_{i}.npy") for i in range(100)}
POL = {"milp": None, "final_ppo_s42": "budget_runs/stageD/ppo_M_milp_la_v3_sp3000_seed42_1000000",
       "masked_R2_s42": "budget_runs/stageA/ppo_A0_mask_v3_sp3000_seed42_400000",
       "masked_clean_la_s42": "experiments/revision/exp2_clean_scratch/runs/ppo_A0_mask_clean_lookahead_v3_sp3000_seed42_800000"}
VOLL, SPP = 12533.0, 500.0
rec = []; HC = {}
def hour_cost(d, req, env):
    fuel = sum(float(np.interp(d[i], env.cost_curve_mw[i], env.cost_curve_usd[i])) for i in np.where(d > 1e-9)[0])
    s = float(d.sum()); return fuel + VOLL * max(0.0, req - s) + SPP * max(0.0, s - req)
def make_wrapper(env, inst):
    def ed(**kw):
        d = dispatch_lookahead(**kw)
        big = np.full_like(kw["ramp_up"], 1e9, dtype=float)
        kw2 = dict(kw); kw2["ramp_up"] = big; kw2["ramp_down"] = big
        d_free = dispatch_lookahead(**kw2)
        lo, hi = _ed_bounds(kw["on"], kw["pmin"], kw["pmax"], kw["current_dispatch"], kw["ramp_up"], kw["ramp_down"], kw["status_duration"])
        on = kw["on"] == 1
        ramp_lo = on & (lo > kw["pmin"] + 1e-3); ramp_hi = on & (hi < kw["pmax"] - 1e-3)
        bind = (ramp_lo & (np.abs(d - lo) < 1e-3)) | (ramp_hi & (np.abs(d - hi) < 1e-3))
        req = kw["required_mw"]; c, cf = hour_cost(d, req, env), hour_cost(d_free, req, env)
        rec.append(dict(policy=name, instance=inst, hour=HC.setdefault(inst, [0])[0], n_on=int(on.sum()), n_ramp_limited=int((ramp_lo | ramp_hi).sum()),
                        n_ramp_binding=int(bind.sum()), cost=c, cost_free=cf, unserved=max(0.0, req - d.sum()), unserved_free=max(0.0, req - d_free.sum())))
        HC[inst][0] += 1
        return d
    return ed
for i in range(100):
    if POL[name] is None: e = e2; pol = (lambda o, i=i: U[i][:, e2.t])
    else: e = e3; pol = load_policy(POL[name] + ".zip", POL[name] + "_obsnorm.pkl", e3)
    apply_ed_to_uc(e, pol, make_wrapper(e, i), test_episodes, i)
R = pd.DataFrame(rec); R.to_csv(OUT / f"ramp_{name}.csv", index=False)
d = R.cost - R.cost_free
print(f"{name}: unit-hours ramp-limited {R.n_ramp_limited.sum()/R.n_on.sum():.3%}, ramp-binding {R.n_ramp_binding.sum()/R.n_on.sum():.3%}; "
      f"hours with any binding {(R.n_ramp_binding>0).mean():.1%}; added cost {d.sum()/R.cost.sum():.3%} of total (hours with >1% extra: {(d > 0.01*R.cost).mean():.1%}); "
      f"unserved {R.unserved.sum()/100:.1f} vs {R.unserved_free.sum()/100:.1f} MWh/inst", flush=True)
