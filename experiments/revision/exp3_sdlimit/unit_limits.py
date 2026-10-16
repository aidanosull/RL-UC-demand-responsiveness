"""Extract shutdown / start-up limits per thermal unit from the raw instance inputs (env unit order)."""
import sys, os; sys.path.insert(0, "scripts")
exec(open("scripts/_uc_core.py").read())
OUT = Path("experiments/revision/exp3_sdlimit"); rows = []; var = {}
names = test_episodes[0]["thermal_df"]["generator"].tolist()
for split, dirs in [("test", test_dirs[:0] or None)]: pass
ids = [ep["instance_id"] for ep in test_episodes]; D = {d.name: d for d in test_dirs}
for k, ep in enumerate(test_episodes):
    b = load_single_bundle(D[ep["instance_id"]] if ep["instance_id"] in D else [d for d in test_dirs if ep["instance_id"] in str(d)][0]); G = b["input_json"]["Generators"]
    for g in names:
        r = G[g]; sd = r.get("Shutdown limit (MW)"); su = r.get("Startup limit (MW)")
        var.setdefault(g, set()).add((str(sd), str(su)))
th = test_episodes[0]["thermal_df"]
for i, g in enumerate(names):
    (sd, su), = [tuple(float(x) if x not in ("None",) else np.nan for x in v) for v in [sorted(var[g])[0]]]
    rows.append(dict(idx=i, generator=g, pmin=th.pmin[i], pmax=th.pmax[i], ramp_up=th.ramp_up[i], ramp_down=th.ramp_down[i], shutdown_limit=sd, startup_limit=su, n_distinct_over_test=len(var[g])))
U = pd.DataFrame(rows); U.to_csv(OUT / "unit_limits.csv", index=False)
print("units varying across instances:", int((U.n_distinct_over_test > 1).sum()))
print("SD < Pmax:", int((U.shutdown_limit < U.pmax - 1e-6).sum()), "| SD == RD:", int((abs(U.shutdown_limit - U.ramp_down) < 1e-6).sum()), "| SD < Pmin:", int((U.shutdown_limit < U.pmin - 1e-6).sum()))
x = U[abs(U.shutdown_limit - U.ramp_down) > 1e-6]; print("SD != RD units:\n", x[["generator", "pmin", "pmax", "ramp_down", "shutdown_limit", "startup_limit"]].to_string())
print("SU < Pmax:", int((U.startup_limit < U.pmax - 1e-6).sum()), "| SU == RU:", int((abs(U.startup_limit - U.ramp_up) < 1e-6).sum()), "| SU < Pmin:", int((U.startup_limit < U.pmin - 1e-6).sum()))
print(U[U.shutdown_limit < U.pmax - 1e-6][["generator", "pmin", "pmax", "ramp_down", "shutdown_limit"]].to_string())
