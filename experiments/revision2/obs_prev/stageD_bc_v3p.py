"""Teacher imitation under the economic-dispatch reward.
usage: FUEL_MODE=econ python scripts/stageD_bc.py collect_milp | collect_rule | train TEACHER VALUE(std|rel) | eval NAME"""
import sys, os, time, glob; sys.path.insert(0, "scripts")
import torch; torch.set_num_threads(1)
exec(open("scripts/_uc_core.py").read())
exec(open("experiments/revision2/obs_prev/v3p.py").read()); UCOnlyEnvV3 = UCOnlyEnvV3P
from stageA_common import make_wrappers, cfg, unit_masks, patch_fast_bernoulli, load_policy
patch_fast_bernoulli()
OUT = Path("experiments/revision2/obs_prev"); OUT.mkdir(parents=True, exist_ok=True); SP = 3000; GAMMA = 0.99
assert FUEL_MODE in ("econ", "lookahead")
def mk(eps): return UCOnlyEnvV3(eps, spill_penalty=SP, random_reset=False, obs_window=72)
ref = mk(train_episodes)
FL = np.array([c[-1] / max(m[-1], 1e-9) for m, c in zip(ref.cost_curve_mw, ref.cost_curve_usd)]); ORDER = np.argsort(FL, kind="stable")
def rule_action(e, m=1.0):
    req = max(0.0, float(e.net_demand[e.t])); keep = e._legalise(np.zeros(e.n_gen, int)); bl = e._legalise(np.ones(e.n_gen, int)) == 0; cap = float(e.pmax[keep == 1].sum())
    for i in ORDER:
        if cap >= m * req: break
        if keep[i] == 0 and not bl[i]: keep[i] = 1; cap += e.pmax[i]
    return keep
def disc(rews, g):
    G = 0.0; out = []
    for r in rews[::-1]: G = r + g * G; out.append(G)
    return out[::-1]
mode = sys.argv[1]
if mode == "collect_milp":
    D = {k: [] for k in ["obs", "act", "mask", "ret", "vmask"]}; base = {}; mism = 0; n_ep = 0
    e = mk(train_episodes)
    for i in range(len(train_episodes)):
        f = Path(f"budget_runs/milp_train/u_{i}.npy")
        if not f.exists(): continue
        u = np.load(f); o = _reset(e, i); done = False; rews = []; costs = []
        while not done:
            mk_ = unit_masks(e); a = u[:, e.t].astype(int)
            D["obs"].append(o); D["act"].append(a); D["mask"].append(mk_)
            o, r, done, inf = _step(e, a); mism += int((inf["on"] != a).sum()); rews.append(r); costs.append(inf["cost"])
        D["ret"] += disc(rews, GAMMA); D["vmask"] += [1.0] * len(rews); base[e.episodes[i]["instance_id"]] = np.array(costs); n_ep += 1
    np.savez_compressed(OUT / "bc_data_milp.npz", **{k: np.asarray(v, np.float32) for k, v in D.items()})
    np.savez_compressed(OUT / "milp_baseline_train.npz", **base)
    print(f"MILP episodes {n_ep}, samples {len(D['obs'])}, unit decisions changed by env legalisation: {mism}")
elif mode == "collect_rule":
    rng = np.random.default_rng(0); D = {k: [] for k in ["obs", "act", "mask", "ret", "vmask"]}
    for noisy in [False, True]:
        e = mk(train_episodes)
        for i in range(len(train_episodes)):
            o = _reset(e, i); done = False; rews = []
            while not done:
                mk_ = unit_masks(e); a = rule_action(e); D["obs"].append(o); D["act"].append(a); D["mask"].append(mk_); x = a.copy()
                if noisy:
                    fl = (rng.random(e.n_gen) < 0.10) & mk_.reshape(-1, 2).all(1); x[fl] = 1 - x[fl]
                o, r, done, inf = _step(e, x); rews.append(r)
            D["ret"] += disc(rews, GAMMA); D["vmask"] += [0.0 if noisy else 1.0] * len(rews)
    np.savez_compressed(OUT / "bc_data_rule.npz", **{k: np.asarray(v, np.float32) for k, v in D.items()}); print("rule samples", len(D["obs"]))
elif mode == "train":
    teacher, vt = sys.argv[2], sys.argv[3]
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    MaskedUC = make_wrappers(UCOnlyEnv, UCOnlyEnvV3); C = cfg("A0_mask")
    venv = DummyVecEnv([lambda: MaskedUC(train_episodes, "v3", SP, 0)])
    SEED = int(os.environ.get("BC_SEED", "0")); SUF = f"_s{SEED}" if SEED else ""
    model = MaskablePPO("MlpPolicy", venv, seed=SEED, n_steps=C["n_steps"], batch_size=C["batch_size"], gamma=GAMMA, learning_rate=C["lr"], ent_coef=0.0,
                        clip_range=0.1, n_epochs=C["n_epochs"], device="cpu", policy_kwargs=dict(net_arch=dict(pi=C["net"], vf=C["net"])))
    Z = np.load(OUT / f"bc_data_{teacher}.npz"); obs, act, mask, ret, vm = [torch.as_tensor(Z[k]) for k in ["obs", "act", "mask", "ret", "vmask"]]
    if vt == "rel": ret = torch.zeros_like(ret)          # MILP-relative reward, gamma=1: teacher's own return is 0 by construction
    pol = model.policy; opt = torch.optim.Adam(pol.parameters(), lr=1e-3); n = len(obs); g = torch.Generator().manual_seed(SEED); t0 = time.time()
    EP = int(os.environ.get("BC_EPOCHS", "100")); ST = OUT / f"bcstate_{teacher}_{vt}{SUF}.pt"; ep0 = 0
    if ST.exists():
        ck = torch.load(ST); pol.load_state_dict(ck["pol"]); opt.load_state_dict(ck["opt"]); g.set_state(ck["g"]); ep0 = ck["ep"]
    for ep in range(ep0, EP):
        if time.time() - t0 > float(os.environ.get("BUDGET", "1e9")):
            torch.save({"pol": pol.state_dict(), "opt": opt.state_dict(), "g": g.get_state(), "ep": ep}, ST); print("paused at", ep, flush=True); sys.exit()
        perm = torch.randperm(n, generator=g)
        for b in range(0, n, 256):
            idx = perm[b:b+256]; v, lp, _ = pol.evaluate_actions(obs[idx], act[idx], action_masks=mask[idx].numpy())
            vl = (((v.flatten() - ret[idx]) ** 2) * vm[idx]).sum() / vm[idx].sum().clamp_min(1); loss = -lp.mean() + 0.5 * vl
            opt.zero_grad(); loss.backward(); opt.step()
        if ep % 25 == 24:
            with torch.no_grad(): md = pol.get_distribution(obs[:20000], action_masks=mask[:20000].numpy()).mode()
            print(f"epoch {ep+1}: unit acc {(md == act[:20000]).float().mean():.4f} exact-hour {(md == act[:20000]).all(1).float().mean():.3f} vloss {vl.item():.3f} | {time.time()-t0:.0f}s", flush=True)
    model.save(OUT / f"bc_{teacher}_{vt}{SUF}"); print("DONE", flush=True)
