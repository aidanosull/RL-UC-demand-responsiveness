"""Item 1+2 diagnostics for the converged PPO policies (proportional ED, 100 test instances).
Every commitment policy is passed through the same UCOnlyEnv (legalisation of min up/down) and the same ED.
usage: python scripts/diagnose.py PART OUTCSV   PART in {rl_v2, rl_v3, static, other}"""
import sys, os
exec(open(os.path.join(os.path.dirname(__file__), "_uc_core.py")).read())
from stable_baselines3 import PPO as SB3_PPO
part, out = sys.argv[1], Path(sys.argv[2])
RUN = Path(os.environ.get("RUN_DIR", "budget_runs/full"))
MARGINS = [1.0, 1.1, 1.2, 1.3]

def make_env(ver, sp):
    if ver == "v3": return UCOnlyEnvV3(test_episodes, spill_penalty=sp, random_reset=False, obs_window=72)
    return UCOnlyEnv(test_episodes, spill_penalty=sp, random_reset=False, state_version="v2", obs_window=72)

def bench_cost(ep, ref):
    g2i = {g: i for i, g in enumerate(ref.generator_names)}; oj = ep.get("output_json"); b = 0.0
    bt = pd.DataFrame(oj.get("Thermal production (MW)", {})); bo = pd.DataFrame(oj.get("Is on", {}))
    gc = [c for c in bt.columns if c.lower() != "hour"]; bd = bt[gc].to_numpy(float); bn = bo[gc].to_numpy(float)
    for t in range(len(bd)):
        for j, col in enumerate(gc):
            if col in g2i:
                i = g2i[col]
                if bd[t, j] > 1e-9: b += float(np.interp(bd[t, j], np.asarray(ref.cost_curve_mw[i], float), np.asarray(ref.cost_curve_usd[i], float)))
                if t > 0 and bn[t, j] > 0.5 and bn[t-1, j] < 0.5: b += ref.startup_cost_arr[i]
    return b

def bench_on_matrix(ep, ref):
    bo = pd.DataFrame(ep["output_json"]["Is on"]); M = np.zeros((72, ref.n_gen), int)
    for i, g in enumerate(ref.generator_names):
        if g in bo.columns: M[:, i] = (bo[g].to_numpy(float)[:72] > 0.5).astype(int)
    return M

def trim(env_obj, desired, m, order=None):
    """keep units the env will force on, then add the policy's chosen units in merit order until
    committed Pmax >= m * required net demand this hour"""
    req = max(0.0, float(env_obj.net_demand[env_obj.t]))
    forced = env_obj._legalise(np.zeros(env_obj.n_gen, int))           # min-up / ramp-down forced units
    blocked = env_obj._legalise(np.ones(env_obj.n_gen, int)) == 0       # min-down blocked units
    keep = forced.copy(); cap = float(env_obj.pmax[keep == 1].sum())
    for i in (ORDERS["fl"] if order is None else order):
        if cap >= m * req: break
        if desired[i] == 1 and keep[i] == 0 and not blocked[i]:
            keep[i] = 1; cap += env_obj.pmax[i]
    return keep

DONE = set(pd.read_csv(out).policy) if out.exists() else set()

def run(label, env_obj, policy_factory, ref, bench, meta):
    if label in DONE: return
    R = {k: [] for k in ["rho", "amp", "on", "OR", "ful", "uns", "spl", "feas", "su_share", "starts", "margin"]}
    for i in range(len(test_episodes)):
        pol = policy_factory(i)
        tr = apply_ed_to_uc(env_obj, pol, dispatch_proportional, test_episodes, i)
        n_on = np.array([o.sum() for o in tr["on"]], float); nd = tr["net_demand"].to_numpy(float)
        if n_on.std() > 1e-9 and nd.std() > 1e-9: R["rho"].append(np.corrcoef(n_on, nd)[0, 1])
        c = tr["fuel_cost"].sum() + tr["startup_cost"].sum()
        R["amp"].append(n_on.std()); R["on"].append(n_on.mean()); R["OR"].append(c / bench[i])
        u = tr["unserved"].sum(); dem = np.maximum(0, nd).sum()
        R["ful"].append(max(0, 1 - u / max(dem, 1e-6)) * 100); R["uns"].append(u); R["spl"].append(tr["spill"].sum())
        R["feas"].append(u < 1.0); R["su_share"].append(tr["startup_cost"].sum() / max(c, 1e-9))
        R["starts"].append(sum(int(((a == 1) & (b == 0)).sum()) for a, b in zip(tr["on"][1:], tr["on"][:-1])))
        capon = np.array([ref.pmax[o == 1].sum() for o in tr["on"]]); req = np.maximum(nd, 1.0)
        R["margin"].append(np.median(capon / req))
    row = dict(policy=label, **meta, OR_median=np.median(R["OR"]), OR_p25=np.percentile(R["OR"], 25), OR_p75=np.percentile(R["OR"], 75),
               fulfilment_pct=np.mean(R["ful"]), feasible_pct=100*np.mean(R["feas"]), unserved_MWh=np.mean(R["uns"]),
               spill_MWh=np.mean(R["spl"]), mean_online=np.mean(R["on"]), rho=np.nanmean(R["rho"]) if R["rho"] else np.nan,
               n_flat=100-len(R["rho"]), amplitude=np.mean(R["amp"]), startups=np.mean(R["starts"]),
               startup_cost_share=np.mean(R["su_share"]), median_cap_margin=np.median(R["margin"]))
    pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
    print(f"{label:45s} OR {row['OR_median']:.3f} ful {row['fulfilment_pct']:.2f} feas {row['feasible_pct']:.0f}% on {row['mean_online']:.1f} rho {row['rho']:.3f}", flush=True)

ref = make_env("v2", 1000)
# NB: env.marginal_cost is 0 for every unit (double _as_float_array bug in parse_generators), so build true merit orders here
FL = np.array([c[-1] / max(m[-1], 1e-9) for m, c in zip(ref.cost_curve_mw, ref.cost_curve_usd)])          # full-load average $/MWh
FS = np.array([(c[1]-c[0]) / max(m[1]-m[0], 1e-9) if len(m) > 1 else 0.0 for m, c in zip(ref.cost_curve_mw, ref.cost_curve_usd)])  # first-segment
ORDERS = {"fl": np.argsort(FL, kind="stable"), "fs": np.argsort(FS, kind="stable")}
pd.DataFrame({"generator": ref.generator_names, "pmin": ref.pmin, "pmax": ref.pmax, "fullload_avg_cost": FL, "first_seg_mc": FS,
              "env_marginal_cost": ref.marginal_cost, "startup_cost": ref.startup_cost_arr}).to_csv(out.parent / "unit_costs.csv", index=False)
BENCH = [bench_cost(e, ref) for e in test_episodes]

if part.startswith("rl_"):
    ver = part[3:]; cfg = {"v2": "v2_sp1000", "v3": "v3_sp3000"}[ver]; sp = int(cfg.split("_sp")[1])
    S = pd.read_csv(RUN / "budget_summary_per_seed.csv")
    for _, r in S[(S.config == cfg) & (S.point != "108k (paper budget)")].iterrows():
        model = SB3_PPO.load(str(RUN / f"ppo_{cfg}_seed{r.seed}_{int(r.timesteps)}"), device="cpu")
        e = make_env(ver, sp); pt = "val" if r.point == "val-selected" else "final"
        meta = dict(config=cfg, seed=r.seed, checkpoint=pt, timesteps=int(r.timesteps), margin=np.nan)
        agent = lambda o, m=model: np.asarray(m.predict(o, deterministic=True)[0]).ravel().astype(int)
        run(f"PPO {cfg} s{r.seed} {pt}", e, lambda i: agent, ref, BENCH, meta)
        for mg in MARGINS:
            run(f"PPO {cfg} s{r.seed} {pt} trimmed m={mg}", e,
                lambda i, mg=mg, e=e: (lambda o: trim(e, agent(o), mg)), ref, BENCH, {**meta, "margin": mg})
elif part == "static":
    e = make_env("v2", 1000)
    for on_, order in ORDERS.items():
        for k in range(8, 52):
            mask = np.zeros(e.n_gen, int); mask[order[:k]] = 1
            run(f"static {on_} k={k}", e, lambda i, mask=mask: (lambda o: mask), ref, BENCH, dict(config="static", order=on_, k=k, margin=np.nan))
else:
    e = make_env("v2", 1000)
    BON = [bench_on_matrix(ep, e) for ep in test_episodes]
    run("benchmark commitment replayed", e, lambda i: (lambda o: BON[i][e.t]), ref, BENCH, dict(config="benchmark", order="", margin=np.nan))
    allon = np.ones(e.n_gen, int)
    for on_, order in ORDERS.items():
        for mg in MARGINS + [1.4, 1.5]:
            run(f"merit-order heuristic {on_} m={mg}", e, lambda i, mg=mg, order=order: (lambda o: trim(e, allon, mg, order)), ref, BENCH, dict(config="heuristic", order=on_, margin=mg))
