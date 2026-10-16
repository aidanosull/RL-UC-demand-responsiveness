import sys, os, glob; sys.path.insert(0, "scripts"); exec(open("scripts/_uc_core.py").read())
from stageA_common import load_policy
D = Path("budget_runs/stageA"); rows = []
for f in sorted(D.glob("*_curve.csv")):
    g = pd.read_csv(f); s = g.loc[g.val_ORpen_median.idxmin()]
    rows.append(dict(config=s.config, seed=int(s.seed), steps=int(s.timesteps), OR=s.test_OR_median, ful=s.test_fulfilment_pct,
                     on=s.test_mean_online, rho=s.test_rho, spill=s.test_spill_MWh, unserved=s.test_unserved_MWh))
R = pd.DataFrame(rows); R.to_csv(D / "stageA_val_selected.csv", index=False)
pd.set_option("display.width", 200)
agg = R.groupby("config")[["OR", "ful", "on", "rho", "spill"]].agg(["mean", "std", "count"]).round(3); print(agg.to_string()); agg.to_csv(D / "stageA_aggregate.csv")
# training-reward check (dispatch-fuel reward) on 100 test instances
def score(e, pol):
    c = []
    for i in range(100):
        o = _reset(e, i); done = False; tot = 0.0
        while not done: o, r, done, inf = _step(e, pol(o)); tot += inf["cost"]
        c.append(tot)
    return np.mean(c) / 1e6
out = []
for _, r in R[R.config.isin(["A0_mask", "A4_big_ent0"])].iterrows():
    e = UCOnlyEnvV3(test_episodes, spill_penalty=3000, random_reset=False, obs_window=72)
    p = D / f"ppo_{r.config}_v3_sp3000_seed{r.seed}_{r.steps}"
    out.append(dict(policy=f"{r.config} seed {r.seed}", train_cost_M=score(e, load_policy(str(p) + ".zip", str(p) + "_obsnorm.pkl", e))))
print(pd.DataFrame(out).round(2).to_string(index=False))
