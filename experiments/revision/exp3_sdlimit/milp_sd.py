"""Experiment 3: thermal-only reference MILP (copy of scripts/stage0_milp.py) with optional shutdown-limit constraints.
SD modes:  none = reference model unchanged (paired re-solve, same machine/load)
           add  = reference model + shutdown limit  p[i,t-1] <= Pmax_i*u[i,t] + SD_i*w[i,t]  (t>=2), and for hour 1
                  p0_i <= Pmax_i*u[i,1] + SD_i*w[i,1]  (i.e. w[i,1]=0 if p0_i > SD_i); env-mimicking rule "w=0 if Pmin>RD" kept
           ucjl = as add, but the env-mimicking rule is removed (shutdown governed by SD only, as in UnitCommitment.jl)
usage: python milp_sd.py solve PART NPARTS MODES(comma)      -> paired solves of the 100 test instances, resumable
       python milp_sd.py count PART NPARTS                   -> SD violations of the existing reference MILP schedules
Solver settings identical to the reference run: HiGHS, 1 thread, MILP_TL=100 s, mip_rel_gap=1e-3, warm start from rule (m=1.1)."""
import sys, os, time; sys.path.insert(0, "scripts")
exec(open("scripts/_uc_core.py").read())
import highspy
HERE = Path(os.environ.get("REV3_DIR", "experiments/revision/exp3_sdlimit")); OUT = HERE / os.environ.get("REV3_OUT", "results"); OUT.mkdir(parents=True, exist_ok=True)
TL = float(os.environ.get("MILP_TL", "100")); GAP = float(os.environ.get("MILP_GAP", "1e-3")); SPILL_PEN = 500.0
e = UCOnlyEnv(test_episodes, spill_penalty=1000, random_reset=False, state_version="v2", obs_window=72)
n, T = e.n_gen, 72
LIM = pd.read_csv(HERE / "unit_limits.csv").set_index("generator").loc[e.generator_names]; SDL = LIM.shutdown_limit.to_numpy(float)
assert np.allclose(LIM.pmax.to_numpy(float), e.pmax) and np.allclose(LIM.ramp_down.to_numpy(float), e.ramp_down)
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
def init_state(ep):
    th = ep["thermal_df"]; p0 = th["init_power"].to_numpy(float); s0 = th["init_status"].to_numpy(float); return p0, s0, (p0 > 1e-6) | (s0 > 0)
def sd_violations(u, p, ep, tol=1e-3):
    """Shutdown hours (w=1) at which output in the previous hour exceeds SD; hour 1 uses the initial output."""
    p0, s0, u0 = init_state(ep); prev_u = np.hstack([u0[:, None].astype(int), u[:, :-1]]); prev_p = np.hstack([np.where(u0, p0, 0.0)[:, None], p[:, :-1]])
    w = (prev_u == 1) & (u == 0); v = w & (prev_p > SDL[:, None] + tol)
    return int(w.sum()), int(v.sum()), float(np.maximum(0, prev_p - SDL[:, None])[v].sum()), int(v[:, 0].sum())
def build(ep, mode):
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("time_limit", TL); h.setOptionValue("mip_rel_gap", GAP); h.setOptionValue("threads", int(os.environ.get("MILP_THREADS", "1")))
    p0, s0, u0 = init_state(ep)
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
    nsd = 0
    for i in range(n):
        UT, DT, RU, RD, pmin, pmax, SD = int(e.min_up[i]), int(e.min_down[i]), float(e.ramp_up[i]), float(e.ramp_down[i]), float(e.pmin[i]), float(e.pmax[i]), float(SDL[i])
        for t in range(T):
            prev_u = U[i][t-1] if t > 0 else float(u0[i])
            h.addConstr(U[i][t] - prev_u - V[i][t] + W[i][t] == 0)
            h.addConstr(V[i][t] + W[i][t] <= 1)
            h.addConstr(sum(V[i][tt] for tt in range(max(0, t - UT + 1), t + 1)) - U[i][t] <= 0)
            h.addConstr(sum(W[i][tt] for tt in range(max(0, t - DT + 1), t + 1)) + U[i][t] <= 1)
            prev_p = P[i][t-1] if t > 0 else float(p0[i] if u0[i] else 0.0)
            h.addConstr(P[i][t] - prev_p - RU * prev_u - max(RU, pmin) * V[i][t] <= 0)       # ramp-up / start-up ceiling (unchanged)
            h.addConstr(prev_p - P[i][t] - pmax * W[i][t] <= RD)                               # ramp-down while running (unchanged)
            if mode != "ucjl":
                if (t > 0 and pmin > RD + 1e-9) or (t == 0 and u0[i] and p0[i] > RD + 1e-9): h.addConstr(W[i][t] <= 0)   # reference: env shut-down rule
            if mode in ("add", "ucjl") and SD < pmax - 1e-9:                                   # NEW: shutdown limit
                if t > 0: h.addConstr(P[i][t-1] - pmax * U[i][t] - SD * W[i][t] <= 0); nsd += 1
                elif u0[i] and p0[i] > SD + 1e-9: h.addConstr(W[i][t] <= 0); nsd += 1     # hour 1: p0 <= Pmax*u1 + SD*w1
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
        return dict(fuel=fuel, startup=su, unserved=sum(val(x) for x in UNS), spill=sum(val(x) for x in SPL), units=u.sum(0).mean(), starts=int(sum(st)), obj=h.getInfo().objective_function_value), u, p, list(sol)
    return h, U, extract, nsd, req
def fix_u_lp(h, U, extract, u):
    for i in range(n):
        for t in range(T): h.changeColBounds(U[i][t].index, float(u[i, t]), float(u[i, t]))
    h.setOptionValue("time_limit", 60.0); h.run(); st = h.modelStatusToString(h.getModelStatus())
    r, uu, p, sol = extract() if st == "Optimal" else (None, None, None, None)
    for i in range(n):
        for t in range(T): h.changeColBounds(U[i][t].index, 0.0, 1.0)
    return st, r, p, sol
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
what, part, nparts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); T0 = time.time(); BUD = float(os.environ.get("BUDGET", "1e9"))
SUBSET = [int(x) for x in os.environ.get("SUBSET", "").split(",") if x] or list(range(len(test_episodes)))
if what == "solve":
    modes = sys.argv[4].split(",")
    for i in [k for j, k in enumerate(SUBSET) if j % nparts == part]:
        ep = test_episodes[i]; ur = None; b = None
        for mode in modes:
            res_csv = OUT / f"milp_{mode}_part{part}.csv"
            if res_csv.exists() and i in set(pd.read_csv(res_csv).instance): continue
            if time.time() - T0 > BUD: sys.exit(0)
            ur = rule_u(i) if ur is None else ur; b = bench_cost(ep) if b is None else b
            h, U, extract, nsd, req = build(ep, mode)
            st_a, ra, _, start = fix_u_lp(h, U, extract, ur)                     # (a) rule commitment, optimal dispatch -> warm start
            if start is not None: hs = highspy.HighsSolution(); hs.col_value = start; hs.value_valid = True; h.setSolution(hs)
            h.setOptionValue("time_limit", TL); t0 = time.time(); h.run(); info = h.getInfo(); ss = time.time() - t0
            rb, u, p, _ = extract(); w_, v_, vmw, v1 = sd_violations(u, p, ep)
            np.save(OUT / f"u_{mode}_{i}.npy", u); np.save(OUT / f"p_{mode}_{i}.npy", p.astype(np.float32))
            row = dict(instance=i, mode=mode, n_sd_constr=nsd, bench=b, warm_start_status=st_a, status=h.modelStatusToString(h.getModelStatus()), gap=info.mip_gap,
                       bound=info.mip_dual_bound, solve_s=ss, OR=(rb["fuel"] + rb["startup"]) / b, OR_fullobj=rb["obj"] / b, shutdowns=w_, sd_viol=v_, sd_viol_MW=vmw, cpu=os.environ.get("CPU_TAG", ""), **rb)
            pd.DataFrame([row]).to_csv(res_csv, mode="a", header=not res_csv.exists(), index=False)
            print(f"inst {i} {mode}: {row['status']} gap {row['gap']:.4f} {ss:.0f}s OR {row['OR']:.4f} obj {rb['obj']:.0f} units {rb['units']:.2f} viol {v_}/{w_}", flush=True)
elif what == "count":
    U0dir = Path(os.environ.get("U0_DIR", "budget_runs/stage0")); res_csv = OUT / f"count_ref_milp_part{part}.csv"
    done = set(pd.read_csv(res_csv).instance) if res_csv.exists() else set()
    for i in [k for j, k in enumerate(SUBSET) if j % nparts == part and k not in done]:
        if time.time() - T0 > BUD: break
        ep = test_episodes[i]; u = np.load(U0dir / f"u_{i}.npy")
        h, U, extract, _, _ = build(ep, "none"); st0, r0, p0_, _ = fix_u_lp(h, U, extract, u); w_, v_, vmw, v1 = sd_violations(u, p0_, ep)
        h2, U2, ex2, _, _ = build(ep, "add"); st1, r1, p1_, _ = fix_u_lp(h2, U2, ex2, u); w1, v1b, _, _ = sd_violations(u, p1_, ep) if p1_ is not None else (0, -1, 0, 0)
        row = dict(instance=i, shutdowns=w_, viol_ref_dispatch=v_, viol_MW=vmw, viol_hour1=v1, lp_ref_status=st0, lp_sd_status=st1, obj_ref=r0["obj"], obj_sd=r1["obj"] if r1 else np.nan,
                   unserved_ref=r0["unserved"], unserved_sd=r1["unserved"] if r1 else np.nan, viol_after_sd=v1b)
        pd.DataFrame([row]).to_csv(res_csv, mode="a", header=not res_csv.exists(), index=False)
        print(f"inst {i}: shutdowns {w_} viol {v_} ({vmw:.0f} MW) | SD-feasible dispatch cost +{100*(row['obj_sd']/row['obj_ref']-1):.3f}%", flush=True)
