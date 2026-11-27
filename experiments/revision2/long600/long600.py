"""Revision (R5-5): the reported fixing configurations of the warm-start study re-solved with identical settings, recording unserved energy and spill of the solution."""
"""Stage 0: thermal-only UC MILP optimum on the test instances (same units, net demand, min up/down, ramps, penalties
as the RL environment; continuous dispatch). Results appended per instance; resumable.
usage: python scripts/stage0_milp.py PART NPARTS"""
import sys, os, time, glob; sys.path.insert(0, "scripts")
exec(open("scripts/_uc_core.py").read())
import highspy
part, nparts = int(sys.argv[1]), int(sys.argv[2]); OUT = Path("experiments/revision2/table8_adequacy"); res_csv = OUT / f"long600_p{part}.csv"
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

TO = [0, 5, 6, 9, 17, 18, 27, 31, 35, 36, 37, 40, 45, 50, 51, 57, 58, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 74, 76, 78, 80, 81, 83, 84, 86, 87, 88, 89, 93, 97, 98]
TL = 600.0; done = set(pd.read_csv(res_csv).instance) if res_csv.exists() else set()
for i in [x for x in TO if x not in done][part::nparts]:
    ep = test_episodes[i]; h, U, UNS, SPL = build(ep); h.setOptionValue("threads", 1)
    traj = []; tm = [0.0]
    def cb(ctype, msg, dout, din, ud): traj.append((time.time() - tm[0], dout.objective_function_value))
    h.setCallback(cb, None); h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution)
    h.setOptionValue("time_limit", TL); tm[0] = time.time(); h.run(); ts = time.time() - tm[0]; info = h.getInfo()
    row = dict(instance=i, config="none600", t_solve=ts, status=h.modelStatusToString(h.getModelStatus()), obj=info.objective_function_value,
               bound=info.mip_dual_bound, gap=info.mip_gap, unserved=sum(h.getSolution().col_value[x.index] for x in UNS), traj=";".join(f"{a:.2f}:{b:.1f}" for a, b in traj))
    pd.DataFrame([row]).to_csv(res_csv, mode="a", header=not res_csv.exists(), index=False)
    print(f"inst {i}: {row['status']} {ts:.1f}s obj {row['obj']:.0f} gap {row['gap']:.4f}", flush=True)
