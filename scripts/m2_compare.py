"""M2: agent's stochastic policy vs merit-order rule under the same per-unit noise, on the agent's own training reward (R2, v3, 3000 $/MWh).
Resumable: one row per agent appended to budget_runs/m2/m2_compare.csv"""
import sys, os, time, glob, pickle; sys.path.insert(0, "scripts")
import torch; torch.set_num_threads(1)
exec(open("scripts/_uc_core.py").read())
from stageA_common import unit_masks, patch_fast_bernoulli; patch_fast_bernoulli()
from sb3_contrib import MaskablePPO
OUT = Path("budget_runs/m2"); OUT.mkdir(parents=True, exist_ok=True); CSV = OUT / "m2_compare.csv"
done = set(pd.read_csv(CSV).agent) if CSV.exists() else set()
SP = 3000; N = int(os.environ.get("N_EP", "30")); BUDGET = float(os.environ.get("BUDGET", "100")); T0 = time.time()
e = UCOnlyEnvV3(train_episodes, spill_penalty=SP, random_reset=False, obs_window=72)
FL = np.array([c[-1] / max(m[-1], 1e-9) for m, c in zip(e.cost_curve_mw, e.cost_curve_usd)]); ORDER = np.argsort(FL, kind="stable")
def rule_action(m):
    req = max(0.0, float(e.net_demand[e.t])); keep = e._legalise(np.zeros(e.n_gen, int)); bl = e._legalise(np.ones(e.n_gen, int)) == 0
    cap = float(e.pmax[keep == 1].sum())
    for i in ORDER:
        if cap >= m * req: break
        if keep[i] == 0 and not bl[i]: keep[i] = 1; cap += e.pmax[i]
    return keep
def run_rule(m, eps, seed=0, q=None):
    rng = np.random.default_rng(seed); C = []; U = []
    for i in range(N):
        o = _reset(e, i); done_ = False; c = 0.0; u = 0.0
        while not done_:
            a = rule_action(m); free = unit_masks(e).reshape(-1, 2).all(1)
            if q is not None: pr = np.where(a == 1, q[0], q[1]); f = (rng.random(e.n_gen) < pr) & free; a = a.copy(); a[f] = 1 - a[f]
            elif eps > 0: f = (rng.random(e.n_gen) < eps) & free; a = a.copy(); a[f] = 1 - a[f]
            o, r, done_, inf = _step(e, a); c += inf["cost"]; u += inf["n_online"] / 72
        C.append(c); U.append(u)
    return np.mean(C) / 1e6, np.mean(U)
def run_agent(model, rms, stochastic, seed=0):
    rng = np.random.default_rng(seed); C, U, E = [], [], []; global QOFF, QON; QOFF, QON = [], []
    for i in range(N):
        o = _reset(e, i); done_ = False; c = 0.0; u = 0.0
        while not done_:
            x = np.asarray(o, np.float32)
            if rms is not None: x = np.clip((x - rms["mean"]) / np.sqrt(rms["var"] + rms["eps"]), -rms["clip"], rms["clip"]).astype(np.float32)
            mk = unit_masks(e)
            with torch.no_grad(): pon = model.policy.get_distribution(torch.as_tensor(x)[None], action_masks=mk[None])._dist.probs[0, :, 1].numpy()
            free = mk.reshape(-1, 2).all(1); dd = pon > 0.5
            if (dd & free).any(): QOFF.append(np.mean((1 - pon)[dd & free]))
            if (~dd & free).any(): QON.append(np.mean(pon[~dd & free]))
            E.append(np.mean(np.minimum(pon, 1 - pon)[free]) if free.any() else 0.0)
            a = (rng.random(e.n_gen) < pon).astype(int) if stochastic else (pon > 0.5).astype(int)
            o, r, done_, inf = _step(e, a); c += inf["cost"]; u += inf["n_online"] / 72
        C.append(c); U.append(u)
    return np.mean(C) / 1e6, np.mean(U), float(np.mean(E))
if sys.argv[1] == "rule0":   # noise-free rule, all margins
    rows = [dict(m=m, **dict(zip(["cost", "units"], run_rule(m, 0.0)))) for m in [1.0, 1.05, 1.1, 1.2, 1.3, 1.5]]
    pd.DataFrame(rows).to_csv(OUT / "rule_noisefree.csv", index=False); print(pd.DataFrame(rows)); sys.exit()
MODE = sys.argv[1]
if MODE == "matched": CSV = OUT / "m2_matched.csv"; done = set(pd.read_csv(CSV).agent) if CSV.exists() else set()
specs = []
for f in sorted(glob.glob("budget_runs/stageA/*_curve.csv")):
    g = pd.read_csv(f); r = g.loc[g.val_ORpen_median.idxmin()]
    specs.append((f"{r.config} s{int(r.seed)}", Path(f).parent / f"ppo_{r.config}_{r.env}_seed{int(r.seed)}_{int(r.timesteps)}"))
for name, p in specs:
    if name in done or not Path(str(p) + ".zip").exists(): continue
    if time.time() - T0 > BUDGET: break
    model = MaskablePPO.load(str(p) + ".zip", device="cpu"); npk = str(p) + "_obsnorm.pkl"; rms = pickle.load(open(npk, "rb")) if os.path.exists(npk) else None
    if MODE == "matched":
        cs, us, eps = run_agent(model, rms, True); q = (float(np.mean(QOFF)), float(np.mean(QON)))
        best = min((run_rule(m, 0, q=q) + (m,) for m in [1.0, 1.05, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0]), key=lambda z: z[0])
        row = dict(agent=name, noise=eps, q_off=q[0], q_on=q[1], agent_stoch_cost=cs, agent_stoch_units=us, rule_matched_best_cost=best[0], rule_matched_best_units=best[1], rule_matched_best_m=best[2])
        pd.DataFrame([row]).to_csv(CSV, mode="a", header=not CSV.exists(), index=False); print(row, flush=True); continue
    cs, us, eps = run_agent(model, rms, True); cg, ug, _ = run_agent(model, rms, False)
    best = min((run_rule(m, eps) + (m,) for m in [1.0, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0]), key=lambda z: z[0])
    row = dict(agent=name, noise=eps, agent_stoch_cost=cs, agent_stoch_units=us, agent_greedy_cost=cg, agent_greedy_units=ug,
               rule_noisy_best_cost=best[0], rule_noisy_best_units=best[1], rule_noisy_best_m=best[2])
    pd.DataFrame([row]).to_csv(CSV, mode="a", header=not CSV.exists(), index=False); print(row, flush=True)
