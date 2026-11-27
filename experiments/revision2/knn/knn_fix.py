"""Revision 3 (R1.2): nearest-neighbour fixing (knn_g: p = 0, i.e. tau = 0.001; knn_pg: per-generator thresholds tuned on validation),
warm-started from the merit-order rule (m = 1.1) and fixing only unit-hours that schedule leaves off, as for the other policies;
plus the unrestricted reference (none_vm) re-solved on this machine for the instances whose original reference ran elsewhere.
Copy of check_adequacy.py. Revision (R5-5): control configurations of the warm-start study re-solved with identical settings, recording unserved energy and spill."""
"""Stage 0: thermal-only UC MILP optimum on the test instances (same units, net demand, min up/down, ramps, penalties
as the RL environment; continuous dispatch). Results appended per instance; resumable.
usage: python scripts/stage0_milp.py PART NPARTS"""
import sys, os, time; sys.path.insert(0, "scripts")
exec(open("scripts/_uc_core.py").read())
import highspy
part, nparts = int(sys.argv[1]), int(sys.argv[2]); OUT = Path("budget_runs/warm"); res_csv = OUT / f"pilot_p{part}.csv"
done = set(zip(pd.read_csv(res_csv).instance, pd.read_csv(res_csv).config)) if res_csv.exists() else set()
TL = float(os.environ.get("MILP_TL", "60")); GAP = float(os.environ.get("MILP_GAP", "1e-3")); SPILL_PEN = 500.0
e = UCOnlyEnv(test_episodes, spill_penalty=1000, random_reset=False, state_version="v2", obs_window=72)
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
def build(ep):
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
    return h, U, UNS, SPL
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

SRC = ["ppo42", "ppo43", "ppo44", "bc0", "bc1", "bc2", "scratch42"]
POL = {k: np.load(f"budget_runs/warm/full_{k}.npz") for k in SRC}
THR = {"fo001": 0.001, "fo01": 0.01, "fo02": 0.02, "fo05": 0.05}; USE = ["fo001", "fo02", "fo05"]
KN = np.load("experiments/revision2/knn/knn_pred.npz"); TAU = KN["tau"]
CHECK = ["knn_g", "knn_pg"]
TL = float(os.environ.get("MILP_TL", "100")); res_csv = Path("experiments/revision2/knn") / f"knn_fix_p{part}.csv"
done = set(zip(pd.read_csv(res_csv).instance, pd.read_csv(res_csv).config)) if res_csv.exists() else set()
kind = "short"; CONF = CHECK
I0, I1 = map(int, os.environ.get("IRANGE", "0,100").split(",")); jobs = [(i, c) for i in range(I0, I1) for c in CONF]
_W = pd.read_csv("experiments/revision2/heldout80/warm_full_runs.csv"); BI = sorted(_W[(_W.config == "none") & (_W.machine == "B")].instance)
jobs = jobs + [(i, "none_vm") for i in BI]
done = set(zip(pd.read_csv(res_csv).instance, pd.read_csv(res_csv).config)) if res_csv.exists() else set()
import glob as _g
_F = [pd.read_csv(f) for f in _g.glob("experiments/revision2/knn/knn_fix_p*.csv")]; done = set().union(*[set(zip(d.instance, d.config)) for d in _F]) if _F else set()
jobs = [j for j in jobs if j not in done][part::nparts]; T0 = time.time()
for i, c in jobs:
    if time.time() - T0 > float(os.environ.get("STOPAFTER", "60" if kind == "long" else "150")): break
    ep = test_episodes[i]; h, U, UNS, SPL = build(ep); t_prep = 0.0; nfix = 0
    if c not in ("none", "none_vm"):
        if c.startswith("knn"): src = "rule"; ur = rule_u(i, m=1.1)
        elif c.startswith("rulefix"): src = "rule"; ur = rule_u(i, m=float(c.split("_m")[1]))
        elif c.startswith("bcm"): k_ = int(c[3]); src = f"bc{k_}"; ur = POL[src][f"u_{i}"]
        else: src = c.split("_fo")[0]; ur = rule_u(i) if src == "rule" else POL[src][f"u_{i}"]
        t1 = time.time()
        for a in range(n):
            for t in range(T): h.changeColBounds(U[a][t].index, float(ur[a, t]), float(ur[a, t]))
        h.setOptionValue("time_limit", 60.0); h.run(); start = list(h.getSolution().col_value); fixed_obj = h.getInfo().objective_function_value
        for a in range(n):
            for t in range(T): h.changeColBounds(U[a][t].index, 0.0, 1.0)
        if c.startswith("knn"):
            pk = KN[f"p_{i}"]; thr = TAU[:, None] if c == "knn_pg" else 0.001
            fx = (pk < thr) & (ur == 0)
            for a, t in zip(*np.nonzero(fx)): h.changeColBounds(U[a][t].index, 0.0, 0.0); nfix += 1
        elif c.startswith("rulefix"):
            for a in range(n):
                for t in range(T):
                    if ur[a, t] == 0: h.changeColBounds(U[a][t].index, 0.0, 0.0); nfix += 1
        elif c.startswith("bcm"):
            tau = THR[c.split("_")[-1]]; pp = POL[f"ppo{42 + k_}"][f"p_{i}"]; up = POL[f"ppo{42 + k_}"][f"u_{i}"]
            target = int(((pp < tau) & (up == 0)).sum()); p = POL[src][f"p_{i}"]
            cand = [(p[a, t], a, t) for a in range(n) for t in range(T) if ur[a, t] == 0]; cand.sort()
            for _, a, t in cand[:target]: h.changeColBounds(U[a][t].index, 0.0, 0.0); nfix += 1
        elif "_fo" in c:
            p = POL[src][f"p_{i}"]
            for a in range(n):
                for t in range(T):
                    if p[a, t] < THR[c.split("_")[-1]] and ur[a, t] == 0:
                        h.changeColBounds(U[a][t].index, float(ur[a, t]), float(ur[a, t])); nfix += 1
        hs = highspy.HighsSolution(); hs.col_value = start; hs.value_valid = True; h.setSolution(hs); t_prep = time.time() - t1
    else: fixed_obj = np.nan
    traj = []; tm = [0.0]
    def cb(ctype, msg, dout, din, ud): traj.append((time.time() - tm[0], dout.objective_function_value))
    h.setCallback(cb, None); h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution)
    h.setOptionValue("time_limit", TL); tm[0] = time.time(); h.run(); ts = time.time() - tm[0]; info = h.getInfo()
    row = dict(instance=i, config=c, n_fixed=nfix, t_prep=t_prep, t_solve=ts, status=h.modelStatusToString(h.getModelStatus()), obj=info.objective_function_value,
               bound=info.mip_dual_bound, gap=info.mip_gap, unserved=sum(h.getSolution().col_value[x.index] for x in UNS), spill=sum(h.getSolution().col_value[x.index] for x in SPL), start_obj=fixed_obj, traj=";".join(f"{a:.2f}:{b:.1f}" for a, b in traj))
    pd.DataFrame([row]).to_csv(res_csv, mode="a", header=not res_csv.exists(), index=False)
    print(f"inst {i} {c}: {row['status']} {ts:.1f}s obj {row['obj']:.0f} gap {row['gap']:.4f} fixed {nfix} start {fixed_obj:.0f}", flush=True)
