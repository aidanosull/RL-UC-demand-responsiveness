"""R0 (Table C1) re-evaluated in the unit ordering it was trained with. The R0 runs were trained with an environment in which
every unit's marginal cost was zero, so units were ordered by start-up cost (and the fuel term vanished); the earlier
evaluation used the cost-ordered environment. Same metrics and pipeline as scripts/unified_eval100.py (look-ahead dispatch)."""
import sys, os, glob; sys.path.insert(0, "scripts")
src = open("scripts/_uc_core.py").read()
a = '    th["marginal_cost"] = th.apply(lambda r: approx_marginal_cost(r["cost_curve_mw"], r["cost_curve_usd"]), axis=1)\n'
assert src.count(a) == 1; src = src.replace(a, a + '    th["marginal_cost"] = 0.0   # R0 training environment: unit order by start-up cost, pmax\n')
exec(src)
from stable_baselines3 import PPO as SB3_PPO
part, nparts = int(sys.argv[1]), int(sys.argv[2]); OUT = Path("experiments/revision2/r0"); res = OUT / f"inst_r0_p{part}.csv"
S = pd.read_csv("budget_runs/full/budget_summary_per_seed.csv"); S = S[S.point == "val-selected"].reset_index(drop=True)
e2 = UCOnlyEnv(test_episodes, spill_penalty=3000, random_reset=False, state_version="v2", obs_window=72); e3 = UCOnlyEnvV3(test_episodes, spill_penalty=3000, random_reset=False, obs_window=72)
def bench_cost(ep, e):
    g2i = {g: i for i, g in enumerate(e.generator_names)}; oj = ep["output_json"]; b = 0.0
    bt = pd.DataFrame(oj["Thermal production (MW)"]); bo = pd.DataFrame(oj["Is on"]); gc = [c for c in bt.columns if c.lower() != "hour"]; bd, bn = bt[gc].to_numpy(float), bo[gc].to_numpy(float)
    for t in range(len(bd)):
        for j, col in enumerate(gc):
            if col in g2i:
                i = g2i[col]
                if bd[t, j] > 1e-9: b += float(np.interp(bd[t, j], np.asarray(e.cost_curve_mw[i], float), np.asarray(e.cost_curve_usd[i], float)))
                if t > 0 and bn[t, j] > 0.5 and bn[t-1, j] < 0.5: b += e.startup_cost_arr[i]
    return b
BT = np.array([bench_cost(ep, e2) for ep in test_episodes])
for k, r in S.iterrows():
    if k % nparts != part: continue
    e = e3 if r.config.startswith("v3") else e2
    m = SB3_PPO.load(f"budget_runs/full/ppo_{r.config}_seed{r.seed}_{int(r.timesteps)}", device="cpu", custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.2})
    pol = lambda o: np.asarray(m.predict(o, deterministic=True)[0]).ravel().astype(int); rows = []
    for i in range(100):
        tr = apply_ed_to_uc(e, pol, dispatch_lookahead, test_episodes, i); n_on = np.array([a.sum() for a in tr["on"]], float); nd = tr["net_demand"].to_numpy(float)
        rows.append(dict(policy=f"PPO R0 (no fuel term) {r.config} s{r.seed}", config=r.config, seed=r.seed, instance=i, OR=(tr["fuel_cost"].sum() + tr["startup_cost"].sum()) / BT[i], pen=tr["cost"].sum() / BT[i],
                         ful=100 * max(0, 1 - tr["unserved"].sum() / max(np.maximum(0, nd).sum(), 1e-6)), units=n_on.mean(), rho=np.corrcoef(n_on, nd)[0, 1] if n_on.std() > 1e-9 else np.nan, unserved=tr["unserved"].sum()))
    pd.DataFrame(rows).to_csv(res, mode="a", header=not res.exists(), index=False); print(r.config, r.seed, "done", flush=True)
