"""R5-3: the noisy merit-order rule of Fig. 3, recording the rule's intended fleet before the flips as well as the executed fleet.
Same settings as scripts/insurance_test.py noise_sim (50 training instances; clean reward, look-ahead dispatch).  usage: python rule_noise_sim.py OUT.csv"""
import sys, os, time; sys.argv = [sys.argv[0], "none"] + sys.argv[1:]
exec(open("scripts/insurance_test.py").read().split("mode = sys.argv[1]")[0])
out = Path(sys.argv[2]); done = set(map(tuple, pd.read_csv(out)[["noise", "margin"]].to_numpy())) if out.exists() else set(); T0 = time.time(); N = 50
for eps in [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]:
    for m in [1.0, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0]:
        if (eps, m) in done or time.time() - T0 > float(os.environ.get("BUDGET", "1e9")): continue
        rng = np.random.default_rng(int(1000 * eps + 10 * m))
        e = UCOnlyEnvV3(train_episodes, spill_penalty=SP, random_reset=False, obs_window=72); C = {k: [] for k in ["cost", "on_exec", "on_intended"]}
        for i in range(N):
            o = _reset(e, i); done_ = False; acc = dict.fromkeys(C, 0.0)
            while not done_:
                a = rule_action(e, m); free = unit_masks(e).reshape(-1, 2).all(1); acc["on_intended"] += a.sum() / 72
                if eps > 0: f = (rng.random(e.n_gen) < eps) & free; a = a.copy(); a[f] = 1 - a[f]
                o, r, done_, inf = _step(e, a); acc["cost"] += inf["cost"]; acc["on_exec"] += inf["n_online"] / 72
            for k in C: C[k].append(acc[k])
        row = dict(noise=eps, margin=m, cost=np.mean(C["cost"]) / 1e6, on_exec=np.mean(C["on_exec"]), on_intended=np.mean(C["on_intended"]))
        pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False); print(row, flush=True)
