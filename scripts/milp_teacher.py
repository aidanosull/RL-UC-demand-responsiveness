"""Stage 0: thermal-only UC MILP optimum on the test instances (same units, net demand, min up/down, ramps, penalties
as the RL environment; continuous dispatch). Results appended per instance; resumable.
usage: python scripts/stage0_milp.py PART NPARTS"""
import sys, os, time; sys.path.insert(0, "scripts")
exec(open("scripts/_uc_core.py").read())
import highspy
part, nparts = int(sys.argv[1]), int(sys.argv[2]); SPLIT = os.environ.get("SPLIT", "train"); OUT = Path(f"budget_runs/milp_{SPLIT}"); OUT.mkdir(parents=True, exist_ok=True)
EPS = {"train": train_episodes, "valid": valid_episodes, "test": test_episodes}[SPLIT]
res_csv = OUT / f"milp_part{part}.csv"; done = set(pd.read_csv(res_csv).instance) if res_csv.exists() else set()
TL = float(os.environ.get("MILP_TL", "60")); GAP = float(os.environ.get("MILP_GAP", "1e-3")); SPILL_PEN = 500.0
e = UCOnlyEnv(EPS, spill_penalty=1000, random_reset=False, state_version="v2", obs_window=72)
n, T = e.n_gen, 72
def bench_cost(ep):
    g2i = {g: i for i, g in enumerate(e.generator_names)}; oj = ep["output_json"]; b = 0.0
    bt = pd.DataFrame(oj["Thermal production (MW)"]); bo = pd.DataFrame(oj["Is on"]); gc = [c for c in bt.columns if c.lower() != "hour"]
    bd, bn = bt[gc].to_numpy(float), bo[gc].to_numpy(float)
    for t in range(len(bd)):
        for j, col in enumerate(gc):
            if col in g2i:
                i = g2i[col]
                if bd[t, j] > 1e-9: b += float(np.interp(bd[t, j], np.asarray(e.cost_curve_mw[i], float), np.asarray(e.cost_curve_usd[i], float)))
                if t > 0 and bn[t, j] > 0.5 and bn[t-1, j] < 0.5: b += e.startup_cost_arr[i]
    return b
def solve(ep, ur):
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("time_limit", TL); h.setOptionValue("mip_rel_gap", GAP); h.setOptionValue("threads", int(os.environ.get("MILP_THREADS", "4")))
    th = ep["thermal_df"]; p0 = th["init_power"].to_numpy(float); s0 = th["init_status"].to_numpy(float); u0 = (p0 > 1e-6) | (s0 > 0)
    req = np.maximum(0.0, np.asarray(ep["net_demand"], float)[:T]); VoLL = float(ep.get("balance_penalty", 12533.0))
    U = [[h.addVariable(lb=0, ub=1, type=highspy.HighsVarType.kInteger, obj=float(e.cost_curve_usd[i][0])) for t in range(T)] for i in range(n)]
    V = [[h.addVariable(lb=0, ub=1, obj=float(e.startup_cost_arr[i])) for t in range(T)] for i in range(n)]
    W = [[h.addVariable(lb=0, ub=1) for t in range(T)] for i in range(n)]
    D = []; P = []
    for i in range(n):
        mw = np.asarray(e.cost_curve_mw[i], float); c = np.asarray(e.cost_curve_usd[i], float); L = np.diff(mw); S = np.diff(c) / np.maximum(L, 1e-9)
        Di = [[h.addVariable(lb=0, obj=float(S[s])) for s in range(len(L))] for t in range(T)]; D.append(Di)
        for t in range(T):
            for s in range(len(L)): h.addConstr(Di[t][s] - float(L[s]) * U[i][t] <= 0)
        P.append([float(mw[0]) * U[i][t] + (sum(Di[t]) if len(L) else 0) for t in range(T)])
    UNS = [h.addVariable(lb=0, obj=VoLL) for t in range(T)]; SPL = [h.addVariable(lb=0, obj=SPILL_PEN) for t in range(T)]
    for t in range(T): h.addConstr(sum(P[i][t] for i in range(n)) + UNS[t] - SPL[t] == float(req[t]))
    for i in range(n):
        UT, DT, RU, RD, pmin = int(e.min_up[i]), int(e.min_down[i]), float(e.ramp_up[i]), float(e.ramp_down[i]), float(e.pmin[i])
        for t in range(T):
            prev_u = U[i][t-1] if t > 0 else float(u0[i])
            h.addConstr(U[i][t] - prev_u - V[i][t] + W[i][t] == 0)
            h.addConstr(V[i][t] + W[i][t] <= 1)
            h.addConstr(sum(V[i][tt] for tt in range(max(0, t - UT + 1), t + 1)) - U[i][t] <= 0)
            h.addConstr(sum(W[i][tt] for tt in range(max(0, t - DT + 1), t + 1)) + U[i][t] <= 1)
            prev_p = P[i][t-1] if t > 0 else float(p0[i] if u0[i] else 0.0)
            h.addConstr(P[i][t] - prev_p - RU * prev_u - max(RU, pmin) * V[i][t] <= 0)       # ramp-up / start-up ceiling as in the env's ED
            h.addConstr(prev_p - P[i][t] - float(e.pmax[i]) * W[i][t] <= RD)                    # ramp-down while running (shut-down handled as in the env)
            if (t > 0 and pmin > RD + 1e-9) or (t == 0 and u0[i] and p0[i] > RD + 1e-9): h.addConstr(W[i][t] <= 0)   # env: cannot shut down if dispatch > ramp-down
        if u0[i] and 0 < s0[i] < UT:
            for t in range(int(UT - s0[i])): h.addConstr(U[i][t] >= 1)
        if (not u0[i]) and s0[i] < 0 and -s0[i] < DT:
            for t in range(int(DT + s0[i])): h.addConstr(U[i][t] <= 0)
    def extract():
        sol = h.getSolution().col_value; val = lambda x: sol[x.index]
        u = np.array([[round(val(U[i][t])) for t in range(T)] for i in range(n)])
        p = np.array([[float(e.cost_curve_mw[i][0]) * u[i, t] + sum(val(d) for d in D[i][t]) for t in range(T)] for i in range(n)])
        fuel = sum(np.interp(p[i, t], e.cost_curve_mw[i], e.cost_curve_usd[i]) for i in range(n) for t in range(T) if u[i, t])
        st = [(u[i, t] and not (u[i, t-1] if t > 0 else u0[i])) for i in range(n) for t in range(T)]
        su = sum(e.startup_cost_arr[k // T] * st[k] for k in range(len(st)))
        return dict(fuel=fuel, startup=su, unserved=sum(val(x) for x in UNS), spill=sum(val(x) for x in SPL), units=u.sum(0).mean(), starts=int(sum(st))), u, list(sol)
    # (a) rule commitment with optimal (continuous) dispatch: fix U, solve
    for i in range(n):
        for t in range(T): h.changeColBounds(U[i][t].index, float(ur[i, t]), float(ur[i, t]))
    h.setOptionValue("time_limit", 60.0); h.run(); ra, _, start = extract(); ra["status"] = h.modelStatusToString(h.getModelStatus())
    for i in range(n):
        for t in range(T): h.changeColBounds(U[i][t].index, 0.0, 1.0)
    # (b) full MILP warm-started from the rule solution
    hs = highspy.HighsSolution(); hs.col_value = start; hs.value_valid = True; h.setSolution(hs)
    h.setOptionValue("time_limit", TL); t0 = time.time(); h.run(); info = h.getInfo()
    rb, u, _ = extract(); rb.update(status=h.modelStatusToString(h.getModelStatus()), gap=info.mip_gap, bound=info.mip_dual_bound, obj=info.objective_function_value, solve_s=time.time() - t0)
    return ra, rb, u, req.sum()
FLc = np.array([c[-1] / max(m[-1], 1e-9) for m, c in zip(e.cost_curve_mw, e.cost_curve_usd)]); ORDER = np.argsort(FLc, kind="stable")
def rule_u(i, m=1.1):
    o = _reset(e, i); done = False; cols = []
    while not done:
        req_ = max(0.0, float(e.net_demand[e.t])); keep = e._legalise(np.zeros(n, int)); bl = e._legalise(np.ones(n, int)) == 0; cap = float(e.pmax[keep == 1].sum())
        for k in ORDER:
            if cap >= m * req_: break
            if keep[k] == 0 and not bl[k]: keep[k] = 1; cap += e.pmax[k]
        o, r, done, inf = _step(e, keep); cols.append(inf["on"])
    return np.array(cols).T
SUBSET = [int(x) for x in os.environ.get("SUBSET", "").split(",") if x] or list(range(len(EPS)))
idx = [i for k, i in enumerate(SUBSET) if k % nparts == part and i not in done]; T0 = time.time()
for i in idx:
    if time.time() - T0 > float(os.environ.get("BUDGET", "140")): break
    ep = EPS[i]; ur = rule_u(i); ra, rb, u, reqsum = solve(ep, ur); b = bench_cost(ep); b = b if b > 1 else float("nan"); np.save(OUT / f"u_{i}.npy", u)
    row = dict(instance=i, bench=b, req_MWh=reqsum, **{f"rule_optED_{k}": v for k, v in ra.items()}, **{f"milp_{k}": v for k, v in rb.items()})
    row["OR_rule_optED"] = (ra["fuel"] + ra["startup"]) / b; row["OR_milp"] = (rb["fuel"] + rb["startup"]) / b
    # lower bound on (fuel+startup): dual bound minus penalty terms of the incumbent is not valid; report bound on the full objective
    row["OR_bound_fullobj"] = rb["bound"] / b; row["OR_milp_fullobj"] = rb["obj"] / b
    pd.DataFrame([row]).to_csv(res_csv, mode="a", header=not res_csv.exists(), index=False)
    print(f"inst {i}: rule+optED OR {row['OR_rule_optED']:.3f} uns {ra['unserved']:.0f} | MILP {rb['status']} gap {rb['gap']:.3f} {rb['solve_s']:.0f}s OR {row['OR_milp']:.3f} "
          f"(full-obj {row['OR_milp_fullobj']:.3f}, bound {row['OR_bound_fullobj']:.3f}) units {rb['units']:.1f} starts {rb['starts']} uns {rb['unserved']:.0f}", flush=True)
