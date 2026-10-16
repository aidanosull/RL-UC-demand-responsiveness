"""Score policies with the TRAINING reward (fixed env, per-config spill penalty) on the 100 test instances."""
import sys, os; sys.argv = ["x", "other", "/tmp/none.csv"]; __file__ = "scripts/diagnose.py"
src = open(__file__).read(); exec(src[:src.index('if part.startswith("rl_")')])
RUN = Path(os.environ.get("RUN_DIR", "budget_runs/fixed")); S = pd.read_csv(RUN / "budget_summary_per_seed.csv"); rows = []
def score(env_obj, pol):
    tot = {k: [] for k in ["cost", "fuel_proxy", "startup", "unserved_pen", "spill_pen", "other_shaping"]}
    for i in range(100):
        o = _reset(env_obj, i); done = False; acc = dict.fromkeys(tot, 0.0)
        while not done:
            o, r, done, inf = _step(env_obj, pol(o))
            acc["cost"] += inf["cost"]; acc["fuel_proxy"] += inf["fuel_proxy"]; acc["startup"] += inf["startup_cost"]
            acc["unserved_pen"] += env_obj.balance_penalty * inf["unserved_proxy"]; acc["spill_pen"] += env_obj.spill_penalty * inf["over_commit"]
        acc["other_shaping"] = acc["cost"] - acc["fuel_proxy"] - acc["startup"] - acc["unserved_pen"] - acc["spill_pen"]
        for k in tot: tot[k].append(acc[k])
    return {k: np.mean(v) / 1e6 for k, v in tot.items()}
for cfg, ver, sp in [("v2_sp1000", "v2", 1000), ("v3_sp3000", "v3", 3000)]:
    for _, r in S[(S.config == cfg) & (S.point == "val-selected")].iterrows():
        m = SB3_PPO.load(str(RUN / f"ppo_{cfg}_seed{r.seed}_{int(r.timesteps)}"), device="cpu"); e = make_env(ver, sp)
        rows.append({"config": cfg, "policy": f"PPO seed {r.seed}", **score(e, lambda o, m=m: np.asarray(m.predict(o, deterministic=True)[0]).ravel().astype(int))})
    e = make_env(ver, sp); allon = np.ones(e.n_gen, int)
    for mg in [1.0, 1.1, 1.2, 1.3, 1.5]:
        rows.append({"config": cfg, "policy": f"merit-order rule m={mg}", **score(e, lambda o, mg=mg: trim(e, allon, mg))})
    for k in [20, 25, 30]:
        mask = np.zeros(e.n_gen, int); mask[ORDERS["fl"][:k]] = 1
        rows.append({"config": cfg, "policy": f"static k={k}", **score(e, lambda o, mask=mask: mask)})
D = pd.DataFrame(rows); D.to_csv(os.environ.get("RC_OUT", "budget_runs/diag3/training_reward_check.csv"), index=False)
pd.set_option("display.width", 200); print("mean episode training cost, $M (lower = higher reward)"); print(D.round(3).to_string(index=False))
