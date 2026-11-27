"""R5-4: the look-ahead window (4 h vs 6 h) and hourly economic dispatch compared on the MILP's own schedules for the 25 validation instances
(the original comparison used the test instances)."""
import sys, os; sys.path.insert(0, "scripts"); exec(open("scripts/_uc_core.py").read())
mode = sys.argv[1]; e = UCOnlyEnv(valid_episodes, spill_penalty=3000, random_reset=False, state_version="v2", obs_window=72); out = []
for i in range(len(valid_episodes)):
    U = np.load(f"budget_runs/milp_valid/u_{i}.npy")
    tr = apply_ed_to_uc(e, lambda o, i=i: U[:, e.t], dispatch_economic if mode == "econ" else dispatch_lookahead, valid_episodes, i)
    out.append(dict(mode=mode, LA_H=os.environ.get("LA_H"), instance=i, unserved=tr.unserved.sum(), cost=tr.cost.sum(), prod=tr.fuel_cost.sum() + tr.startup_cost.sum()))
R = pd.DataFrame(out); R.to_csv(f"experiments/revision2/dispatch_val/val_{mode}_{os.environ.get('LA_H')}.csv", index=False)
print(mode, os.environ.get("LA_H"), "unserved/inst %.2f MWh, feasible %d/25, total cost %.0f" % (R.unserved.mean(), (R.unserved < 1).sum(), R.cost.sum()))
