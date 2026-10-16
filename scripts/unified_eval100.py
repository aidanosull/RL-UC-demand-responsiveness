"""Unified evaluation for the paper: every policy on the 100 test instances under the 4 h look-ahead dispatcher.
Writes one row per policy (resumable) + per-instance arrays. usage: python scripts/unified_eval.py GROUP PART NPARTS"""
import sys, os, glob, pickle; sys.path.insert(0, "scripts"); exec(open("scripts/_uc_core.py").read())
from stageA_common import load_policy, unit_masks
from stable_baselines3 import PPO as SB3_PPO
group, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); DISP = os.environ.get("DISP", "lookahead"); OUT = Path(f"budget_runs/unified100_{DISP}"); OUT.mkdir(exist_ok=True)
res_csv = OUT / f"unified_{group}_p{part}.csv"; DONE = set(pd.read_csv(res_csv).policy) if res_csv.exists() else set()
M = pd.concat([pd.read_csv(f) for f in glob.glob("budget_runs/stage0/milp_part*.csv")]).drop_duplicates("instance").set_index("instance"); IDX34 = list(M.index)
e2 = UCOnlyEnv(test_episodes, spill_penalty=3000, random_reset=False, state_version="v2", obs_window=72)
e3 = UCOnlyEnvV3(test_episodes, spill_penalty=3000, random_reset=False, obs_window=72)
def bench_cost(ep):
    g2i = {g: i for i, g in enumerate(e2.generator_names)}; oj = ep["output_json"]; b = 0.0
    bt = pd.DataFrame(oj["Thermal production (MW)"]); bo = pd.DataFrame(oj["Is on"]); gc = [c for c in bt.columns if c.lower() != "hour"]; bd, bn = bt[gc].to_numpy(float), bo[gc].to_numpy(float)
    for t in range(len(bd)):
        for j, col in enumerate(gc):
            if col in g2i:
                i = g2i[col]
                if bd[t, j] > 1e-9: b += float(np.interp(bd[t, j], np.asarray(e2.cost_curve_mw[i], float), np.asarray(e2.cost_curve_usd[i], float)))
                if t > 0 and bn[t, j] > 0.5 and bn[t-1, j] < 0.5: b += e2.startup_cost_arr[i]
    return b
BT = np.array([bench_cost(ep) for ep in test_episodes])
FL = np.array([c[-1] / max(m[-1], 1e-9) for m, c in zip(e2.cost_curve_mw, e2.cost_curve_usd)]); FS = np.array([(c[1]-c[0]) / max(m[1]-m[0], 1e-9) if len(m) > 1 else 0.0 for m, c in zip(e2.cost_curve_mw, e2.cost_curve_usd)])
ORD = {"fl": np.argsort(FL, kind="stable"), "fs": np.argsort(FS, kind="stable")}
def rule(m):
    def pol(o):
        e = e2; req = max(0.0, float(e.net_demand[e.t])); k = e._legalise(np.zeros(e.n_gen, int)); bl = e._legalise(np.ones(e.n_gen, int)) == 0; cap = float(e.pmax[k == 1].sum())
        for j in ORD["fl"]:
            if cap >= m * req: break
            if k[j] == 0 and not bl[j]: k[j] = 1; cap += e.pmax[j]
        return k
    return pol
U = {i: np.load(f"budget_runs/stage0/u_{i}.npy") for i in IDX34}
def bench_on(ep):
    bo = pd.DataFrame(ep["output_json"]["Is on"]); X = np.zeros((72, e2.n_gen), int)
    for k, g in enumerate(e2.generator_names):
        if g in bo.columns: X[:, k] = (bo[g].to_numpy(float)[:72] > 0.5).astype(int)
    return X
def sb3(path):
    m = SB3_PPO.load(path, device="cpu", custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.2}); return lambda o: np.asarray(m.predict(o, deterministic=True)[0]).ravel().astype(int)
P = []   # (name, family, env, policy_factory(i) or None, only34)
if group == "ref":
    P.append(("MILP commitment (thermal-only optimum)", "MILP", e2, lambda i: (lambda o, i=i: U[i][:, e2.t]), False))
    BON = {}
    P.append(("Benchmark commitment (incl. hydro/storage)", "benchmark", e2, lambda i: (lambda o, i=i: BON.setdefault(i, bench_on(test_episodes[i]))[e2.t]), False))
    for m in [1.0, 1.05, 1.1, 1.2]: P.append((f"Merit-order rule m={m}", "rule", e2, lambda i, m=m: rule(m), False))
elif group == "static":
    for o_ in ["fl", "fs"]:
        for k in range(8, 52):
            mask = np.zeros(e2.n_gen, int); mask[ORD[o_][:k]] = 1
            P.append((f"Static {o_} k={k}", "static_" + o_, e2, lambda i, mask=mask: (lambda o: mask), False))
elif group == "sb3":
    for d, lab in [("full", "PPO R0 (no fuel term)"), ("fixed", "PPO R1 (Pmin fuel proxy)"), ("dispatchfuel", "PPO R2 (dispatched fuel)")]:
        S = pd.read_csv(f"budget_runs/{d}/budget_summary_per_seed.csv"); S = S[S.point == "val-selected"]
        for _, r in S.iterrows():
            e = e3 if r.config.startswith("v3") else e2
            P.append((f"{lab} {r.config} s{r.seed}", lab, e, lambda i, p=f"budget_runs/{d}/ppo_{r.config}_seed{r.seed}_{int(r.timesteps)}", e=e: sb3(p) if False else None, False))
elif group == "dqn":
    import torch, torch.nn as nn
    class BDQ(nn.Module):
        def __init__(s, d, n, h=256):
            super().__init__(); s.n = n
            s.shared = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU()); s.head = nn.Linear(h, n * 2)
        def forward(s, x): return s.head(s.shared(x)).view(-1, s.n, 2)
    def dqn_pol(path):
        q = BDQ(e3.obs_dim, e3.n_gen); q.load_state_dict(torch.load(path)); q.eval()
        def pol(o):
            with torch.no_grad(): Q = q(torch.as_tensor(np.asarray(o, np.float32))[None])[0].numpy()
            return np.where(unit_masks(e3).reshape(e3.n_gen, 2), Q, -1e9).argmax(1)
        return pol
    for ef in ["0.02", "0.05", "0.1"]:
        P.append((f"DQN eps{ef} s42 last@500k", "DQN", e3, (lambda i, p=f"budget_runs/dqn/q_dqn_eps{ef}_seed42_500000.pt": POLC.setdefault(p, dqn_pol(p))), False))
    POLC = {}
elif group in ("masked", "clean"):
    if group == "masked": P = []
    rows = []
    for D_ in ["stageA", "stageB", "stageD"]:
        for f in sorted(glob.glob(f"budget_runs/{D_}/*_curve.csv")):
            g = pd.read_csv(f).sort_values("timesteps"); s = g.loc[g.val_ORpen_median.idxmin()]; last = g.iloc[-1]
            for lab, r in [("val", s)] + ([("last", last)] if s.config.startswith("B1") or s.config.startswith("B3") else []):
                rows.append((D_, r.config, int(r.seed), int(r.timesteps), lab, r.env))
    for D_, c, sd, ts, lab, env_ in rows:
        is_clean = c in ("M_milp_clean", "M_milp_la")
        if (group == "clean") != is_clean: continue
        if group == "masked" or c != "M_milp_la": continue
        p = f"budget_runs/{D_}/ppo_{c}_{env_}_seed{sd}_{ts}"
        P.append((f"{c} s{sd} {lab}@{ts//1000}k", c, e3, lambda i, p=p: None, False)); P[-1] = P[-1] + (p,)
    if group == "masked":
        for p, nm in [("budget_runs/stageD/bc_milp_std", "BC copy of MILP")]:
            P.append((nm, "BC", e3, None, False, p))
P = [x for k, x in enumerate(P) if k % nparts == part and x[0] not in DONE]
POLCACHE = {}
for spec in P:
    name, fam, e, pf, only34 = spec[:5]
    if group == "sb3":
        p = [x for x in ["full", "fixed", "dispatchfuel"]]; # path rebuilt below
    rowsI = []
    if group == "sb3":
        d = {"PPO R0 (no fuel term)": "full", "PPO R1 (Pmin fuel proxy)": "fixed", "PPO R2 (dispatched fuel)": "dispatchfuel"}[fam]
        cfg, sd = name.split()[-2], int(name.split()[-1][1:]); S = pd.read_csv(f"budget_runs/{d}/budget_summary_per_seed.csv")
        ts = int(S[(S.point == "val-selected") & (S.config == cfg) & (S.seed == sd)].timesteps.iloc[0]); pol_fixed = sb3(f"budget_runs/{d}/ppo_{cfg}_seed{sd}_{ts}")
    elif len(spec) > 5:
        pol_fixed = load_policy(spec[5] + ".zip", spec[5] + "_obsnorm.pkl", e)
    else: pol_fixed = None
    insts = IDX34 if only34 else range(100)
    for i in insts:
        pol = pol_fixed if pol_fixed is not None else pf(i)
        tr = apply_ed_to_uc(e, pol, {"lookahead": dispatch_lookahead, "econ": dispatch_economic, "prop": dispatch_proportional}[DISP], test_episodes, i)
        n_on = np.array([a.sum() for a in tr["on"]], float); nd = tr["net_demand"].to_numpy(float)
        rho = np.corrcoef(n_on, nd)[0, 1] if n_on.std() > 1e-9 and nd.std() > 1e-9 else np.nan
        on_ = np.array(list(tr["on"])); prev = np.vstack([((test_episodes[i]["thermal_df"]["init_power"].to_numpy(float) > 1e-6) | (test_episodes[i]["thermal_df"]["init_status"].to_numpy(float) > 0)).astype(int), on_[:-1]])
        pm = np.array([e.pmax[a == 1].sum() for a in tr["on"]]); ok = nd > 1
        nl = sum(float(e.cost_curve_usd[k][0]) * on_[t, k] for t in range(len(on_)) for k in range(e.n_gen))
        rowsI.append(dict(margin=float(np.median(pm[ok] / nd[ok])), noload=nl, policy=name, family=fam, instance=i, OR=(tr["fuel_cost"].sum() + tr["startup_cost"].sum()) / BT[i], pen=tr["cost"].sum() / BT[i],
                          ful=100 * max(0, 1 - tr["unserved"].sum() / max(np.maximum(0, nd).sum(), 1e-6)), units=n_on.mean(), rho=rho, amp=n_on.std(),
                          spill=tr["spill"].sum(), unserved=tr["unserved"].sum(), starts=int(((on_ == 1) & (prev == 0)).sum()), fuel=tr["fuel_cost"].sum(), startup=tr["startup_cost"].sum()))
    R = pd.DataFrame(rowsI); R.to_csv(OUT / f"inst_{group}_p{part}.csv", mode="a", header=not (OUT / f"inst_{group}_p{part}.csv").exists(), index=False)
    s = R.set_index("instance")
    row = dict(policy=name, family=fam, n=len(R), OR_median=R.OR.median(), OR_p25=R.OR.quantile(.25), OR_p75=R.OR.quantile(.75), pen_median=R.pen.median(), ful=R.ful.mean(),
               units=R.units.mean(), rho=R.rho.mean(), n_flat=int(R.rho.isna().sum()), amp=R.amp.mean(), spill=R.spill.mean(), unserved=R.unserved.mean(), starts=R.starts.mean(),
               pen34_mean=s.loc[IDX34, "pen"].mean(), OR34_mean=s.loc[IDX34, "OR"].mean())
    pd.DataFrame([row]).to_csv(res_csv, mode="a", header=not res_csv.exists(), index=False); print(f"{name}: OR {row['OR_median']:.3f} ful {row['ful']:.2f} units {row['units']:.1f} pen34 {row['pen34_mean']:.3f}", flush=True)
