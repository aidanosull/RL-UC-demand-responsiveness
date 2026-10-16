"""Exploration-noise insurance test. mode: noise_sim | agent_noise"""
import sys, os, time, glob; sys.path.insert(0, "scripts")
import torch; torch.set_num_threads(1)
exec(open("scripts/_uc_core.py").read())
from stageA_common import unit_masks, patch_fast_bernoulli; patch_fast_bernoulli()
OUT = Path(os.environ.get("INS_OUT", "budget_runs/insurance")); OUT.mkdir(parents=True, exist_ok=True)
SP = 3000
ref = UCOnlyEnvV3(train_episodes, spill_penalty=SP, random_reset=False, obs_window=72)
FL = np.array([c[-1] / max(m[-1], 1e-9) for m, c in zip(ref.cost_curve_mw, ref.cost_curve_usd)]); ORDER = np.argsort(FL, kind="stable")
def rule_action(e, m):
    req = max(0.0, float(e.net_demand[e.t])); keep = e._legalise(np.zeros(e.n_gen, int)); bl = e._legalise(np.ones(e.n_gen, int)) == 0
    cap = float(e.pmax[keep == 1].sum())
    for i in ORDER:
        if cap >= m * req: break
        if keep[i] == 0 and not bl[i]: keep[i] = 1; cap += e.pmax[i]
    return keep
mode = sys.argv[1]
if mode == "noise_sim":
    eps_list = [float(x) for x in sys.argv[2].split(",")]; N = int(os.environ.get("N_EP", "50"))
    rows = []; rng = np.random.default_rng(0); t0 = time.time()
    for eps in eps_list:
        for m in [1.0, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0]:
            e = UCOnlyEnvV3(train_episodes, spill_penalty=SP, random_reset=False, obs_window=72); C = {k: [] for k in ["cost", "fuel", "uns", "spill", "on"]}
            for i in range(N):
                o = _reset(e, i); done = False; acc = dict.fromkeys(C, 0.0)
                while not done:
                    a = rule_action(e, m); free = unit_masks(e).reshape(-1, 2).all(1)
                    if eps > 0: f = (rng.random(e.n_gen) < eps) & free; a = a.copy(); a[f] = 1 - a[f]
                    o, r, done, inf = _step(e, a)
                    acc["cost"] += inf["cost"]; acc["fuel"] += inf["fuel_proxy"]; acc["uns"] += e.balance_penalty * inf["unserved_proxy"]
                    acc["spill"] += e.spill_penalty * inf["over_commit"]; acc["on"] += inf["n_online"] / 72
                for k in C: C[k].append(acc[k])
            rows.append(dict(noise=eps, margin=m, **{f"{k}": np.mean(v) / (1e6 if k != "on" else 1) for k, v in C.items()}))
            print(f"eps {eps:.3f} m {m:.2f} | cost {rows[-1]['cost']:.2f}M units {rows[-1]['on']:.1f} | {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"noise_sim_{sys.argv[2].replace(',', '_')}.csv", index=False)
elif mode == "agent_noise":
    from sb3_contrib import MaskablePPO
    import pickle
    e = UCOnlyEnvV3(test_episodes, spill_penalty=SP, random_reset=False, obs_window=72)
    specs = []
    for f in sorted(glob.glob("budget_runs/stage[AB]/*_curve.csv")):
        g = pd.read_csv(f); D = Path(f).parent
        for lab, r in [("val-sel", g.loc[g.val_ORpen_median.idxmin()]), ("last", g.sort_values("timesteps").iloc[-1])]:
            specs.append((f"{r.config} s{int(r.seed)} {lab}", D / f"ppo_{r.config}_{r.env}_seed{int(r.seed)}_{int(r.timesteps)}"))
    specs.append(("BC init", Path("budget_runs/stageB/bc_init")))
    _AN = OUT / "agent_noise.csv"; _old = pd.read_csv(_AN) if _AN.exists() else pd.DataFrame(columns=["agent"]); rows = _old.to_dict("records"); T0 = time.time()
    for name, p in specs:
        if not Path(str(p) + ".zip").exists() or name in set(_old.agent) or "stageB" not in str(p): continue
        if time.time() - T0 > 120: break
        model = MaskablePPO.load(str(p) + ".zip", device="cpu"); npk = str(p) + "_obsnorm.pkl"
        rms = pickle.load(open(npk, "rb")) if os.path.exists(npk) else None
        E, U_det, U_exp, OFFRISK = [], [], [], []
        for i in range(20):
            o = _reset(e, i); done = False
            while not done:
                x = np.asarray(o, np.float32)
                if rms is not None: x = np.clip((x - rms["mean"]) / np.sqrt(rms["var"] + rms["eps"]), -rms["clip"], rms["clip"]).astype(np.float32)
                mk = unit_masks(e)
                with torch.no_grad():
                    d = model.policy.get_distribution(torch.as_tensor(x)[None], action_masks=mk[None]); pon = d._dist.probs[0, :, 1].numpy()
                free = mk.reshape(-1, 2).all(1); det = (pon > 0.5).astype(int)
                E.append(np.mean(np.minimum(pon, 1 - pon)[free]) if free.any() else 0.0)
                U_det.append(det.sum()); U_exp.append(pon.sum())
                OFFRISK.append(float(np.sum((1 - pon)[(det == 1) & free])))   # expected number of 'on' units randomly switched off
                o, r, done, inf = _step(e, det)
        rows.append(dict(agent=name, noise_eps=np.mean(E), units_det=np.mean(U_det), units_expected_sampled=np.mean(U_exp), exp_random_offs_per_hour=np.mean(OFFRISK)))
        print(rows[-1], flush=True); pd.DataFrame(rows).to_csv(_AN, index=False)
