"""Stage B: behaviour cloning of the merit-order rule into the A0 MaskablePPO policy.
usage: python scripts/stageB_bc.py collect | train | eval"""
import sys, os, time; sys.path.insert(0, "scripts")
import torch; torch.set_num_threads(1)
exec(open("scripts/_uc_core.py").read())
from stageA_common import make_wrappers, cfg, unit_masks, patch_fast_bernoulli, load_policy
patch_fast_bernoulli()
OUT = Path("budget_runs/stageB"); OUT.mkdir(parents=True, exist_ok=True)
SP, M_RULE, GAMMA = 3000, 1.1, 0.99
def mk(eps): return UCOnlyEnvV3(eps, spill_penalty=SP, random_reset=False, obs_window=72)
ref = mk(train_episodes)
FL = np.array([c[-1] / max(m[-1], 1e-9) for m, c in zip(ref.cost_curve_mw, ref.cost_curve_usd)]); ORDER = np.argsort(FL, kind="stable")
def rule_action(e, m=M_RULE):
    req = max(0.0, float(e.net_demand[e.t])); keep = e._legalise(np.zeros(e.n_gen, int)); blocked = e._legalise(np.ones(e.n_gen, int)) == 0
    cap = float(e.pmax[keep == 1].sum())
    for i in ORDER:
        if cap >= m * req: break
        if keep[i] == 0 and not blocked[i]: keep[i] = 1; cap += e.pmax[i]
    return keep

mode = sys.argv[1]
if mode == "collect":
    rng = np.random.default_rng(0); D = {k: [] for k in ["obs", "act", "mask", "ret", "vmask"]}; t0 = time.time()
    for noisy in [False, True]:
        e = mk(train_episodes)
        for i in range(len(train_episodes)):
            o = _reset(e, i); done = False; rews = []
            while not done:
                mk_ = unit_masks(e); a = rule_action(e)
                D["obs"].append(o); D["act"].append(a); D["mask"].append(mk_)
                x = a.copy()
                if noisy:
                    flip = rng.random(e.n_gen) < 0.10; allowed = mk_.reshape(-1, 2).all(1)   # only units free to be on or off
                    x[flip & allowed] = 1 - x[flip & allowed]
                o, r, done, inf = _step(e, x); rews.append(r)
            G = 0.0; ret = []
            for r in rews[::-1]: G = r + GAMMA * G; ret.append(G)
            D["ret"] += ret[::-1]; D["vmask"] += [0.0 if noisy else 1.0] * len(rews)
        print(f"collected noisy={noisy}: {len(D['obs'])} samples, {time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(OUT / "bc_data.npz", **{k: np.asarray(v, np.float32) for k, v in D.items()})

elif mode == "train":
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    MaskedUC = make_wrappers(UCOnlyEnv, UCOnlyEnvV3); C = cfg("A0_mask")
    venv = DummyVecEnv([lambda: MaskedUC(train_episodes, "v3", SP, 0)])
    model = MaskablePPO("MlpPolicy", venv, seed=0, n_steps=C["n_steps"], batch_size=C["batch_size"], gamma=GAMMA, learning_rate=C["lr"],
                        ent_coef=C["ent_coef"], clip_range=C["clip"], n_epochs=C["n_epochs"], device="cpu",
                        policy_kwargs=dict(net_arch=dict(pi=C["net"], vf=C["net"])))
    Z = np.load(OUT / "bc_data.npz"); obs, act, mask, ret, vm = [torch.as_tensor(Z[k]) for k in ["obs", "act", "mask", "ret", "vmask"]]
    pol = model.policy; opt = torch.optim.Adam(pol.parameters(), lr=1e-3); n = len(obs); g = torch.Generator().manual_seed(0); t0 = time.time()
    EPOCHS = int(os.environ.get("BC_EPOCHS", "25"))
    for ep in range(EPOCHS):
        perm = torch.randperm(n, generator=g); L = []
        for b in range(0, n, 256):
            idx = perm[b:b+256]
            v, lp, _ = pol.evaluate_actions(obs[idx], act[idx], action_masks=mask[idx].numpy())
            vl = (((v.flatten() - ret[idx]) ** 2) * vm[idx]).sum() / vm[idx].sum().clamp_min(1)
            loss = -lp.mean() + 0.5 * vl; opt.zero_grad(); loss.backward(); opt.step(); L.append((lp.mean().item(), vl.item()))
        if ep % 5 == 4 or ep == EPOCHS - 1:
            with torch.no_grad():
                d = pol.get_distribution(obs[:20000], action_masks=mask[:20000].numpy()); md = d.mode()
            acc = (md == act[:20000]).float().mean().item(); hour = (md == act[:20000]).all(1).float().mean().item()
            print(f"epoch {ep+1}: logp {np.mean([x[0] for x in L]):.3f} vloss {np.mean([x[1] for x in L]):.3f} | unit acc {acc:.4f} exact-hour {hour:.3f} | {time.time()-t0:.0f}s", flush=True)
    model.save(OUT / "bc_init")

elif mode == "eval":
    def bench_cost(ep, r):
        g2i = {g: i for i, g in enumerate(r.generator_names)}; oj = ep["output_json"]; b = 0.0
        bt = pd.DataFrame(oj["Thermal production (MW)"]); bo = pd.DataFrame(oj["Is on"]); gc = [c for c in bt.columns if c.lower() != "hour"]
        bd, bn = bt[gc].to_numpy(float), bo[gc].to_numpy(float)
        for t in range(len(bd)):
            for j, col in enumerate(gc):
                if col in g2i:
                    i = g2i[col]
                    if bd[t, j] > 1e-9: b += float(np.interp(bd[t, j], np.asarray(r.cost_curve_mw[i], float), np.asarray(r.cost_curve_usd[i], float)))
                    if t > 0 and bn[t, j] > 0.5 and bn[t-1, j] < 0.5: b += r.startup_cost_arr[i]
        return b
    e = mk(test_episodes); BT = [bench_cost(x, e) for x in test_episodes]
    for name, pol in [("merit-order rule m=1.1 (v3 env)", lambda o: rule_action(e)), ("BC policy", load_policy(str(OUT / "bc_init.zip"), None, e))]:
        OR, ful, on, cost = [], [], [], []
        for i in range(100):
            tr = apply_ed_to_uc(e, pol, dispatch_proportional, test_episodes, i)
            OR.append((tr["fuel_cost"].sum() + tr["startup_cost"].sum()) / BT[i]); nd = tr["net_demand"].to_numpy(float)
            ful.append(max(0, 1 - tr["unserved"].sum() / max(np.maximum(0, nd).sum(), 1e-6)) * 100); on.append(np.mean([o.sum() for o in tr["on"]]))
        print(f"{name:35s} OR {np.median(OR):.3f} ful {np.mean(ful):.2f} on {np.mean(on):.1f}", flush=True)
