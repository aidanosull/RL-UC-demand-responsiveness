"""Summaries for experiments 1 and 2 (per seed, mean +- SD), per-checkpoint fleet/noise CSV."""
import pandas as pd, numpy as np, glob, re
from pathlib import Path
B = Path("budget_runs"); R = Path("experiments/revision"); O = R / "tables"; O.mkdir(exist_ok=True)
ref = pd.concat([pd.read_csv(f) for f in glob.glob(str(B / "unified100_lookahead/inst_ref_p*.csv"))]); M = ref[ref.family == "MILP"].set_index("instance")
I = pd.concat([pd.read_csv(f) for f in glob.glob(str(R / "eval/new_inst_p*.csv")) + glob.glob(str(R / "eval/r2_inst_p*.csv")) + [str(R / "exp3_sdlimit/ppo_count/ppo_inst_p0.csv")]]).drop_duplicates(["policy", "instance"])
_pub = pd.read_csv(Path.home() / "mnt/Paper Mahrani/longer_training/stageB/inst_masked_v10.csv"); _pub = _pub[_pub.policy.str.match(r"A0_mask s\d+ val@")].copy(); _pub["policy"] = "A0_mask_R2pub " + _pub.policy.str[8:]
I = pd.concat([I, _pub])
U = pd.read_csv(B / "unified/unified_all.csv"); st = U[U.family.str.startswith("static")][["ful", "OR_median"]].sort_values("ful").to_numpy()
env = []
for f, o in st[::-1]:
    if not env or o < env[-1][1]: env.append((f, o))
env = np.array(env[::-1])
def frontier_gap(orm, ful): return 100 * (orm / np.interp(ful, env[:, 0], env[:, 1]) - 1)
rows = []
for p, g in I.groupby("policy"):
    g = g.set_index("instance").loc[M.index]
    rows.append(dict(policy=p, OR=g.OR.median(), gap=100 * (g.OR / M.OR - 1).mean(), pen_gap=100 * (g.pen / M.pen - 1).mean(), ful=g.ful.mean(), fleet=g.units.mean(), rho=g.rho.mean(),
                     feasible=int((g.unserved < 1).sum()), frontier_gap=frontier_gap(g.OR.median(), g.ful.mean()), sd_viol=g.sd_viol.mean(), sd_viol_inst=int((g.sd_viol > 0).sum())))
S = pd.DataFrame(rows)
def parse(p):
    m = re.match(r"M_milp_la_eps(\S+)_v3_sp3000_seed(\d+) (final|val)@(\d+)k", p)
    if m: return ("exp1", float(m[1].replace("p", ".")), int(m[2]), m[3], int(m[4]))
    m = re.match(r"M_milp_la s(\d+) (last|val)@(\d+)k", p)
    if m: return ("exp1", 0.0, int(m[1]), "final" if m[2] == "last" else "val", int(m[3]))
    m = re.match(r"A0_mask_clean_(econ|lookahead)_v3_sp3000_seed(\d+) (final|val)@(\d+)k", p)
    if m: return ("exp2", "clean, " + m[1] + " training", int(m[2]), m[3], int(m[4]))
    m = re.match(r"A0_mask_R2pub s(\d+) val@(\d+)k", p)
    if m: return ("exp2", "R2 (A0 as published, proportional-dispatch selection)", int(m[1]), "val", int(m[2]))
    m = re.match(r"A0_mask_R2 s(\d+) (final|valLA)@(\d+)k", p)
    if m: return ("exp2", "R2 (existing A0)", int(m[1]), "final" if m[2] == "final" else "val", int(m[3]))
S[["exp", "variant", "seed", "ckpt", "kstep"]] = pd.DataFrame([parse(p) for p in S.policy], index=S.index)
# checkpoints where val-selected == final appear once: duplicate them under both labels
add = []
for (e, v, s), g in S.groupby(["exp", "variant", "seed"]):
    for lab in ["final", "val"]:
        if lab not in set(g.ckpt) and "published" not in str(v):
            r = g[g.ckpt == ({"final": "val", "val": "final"}[lab])].iloc[0].copy(); r["ckpt"] = lab; add.append(r)
S = pd.concat([S, pd.DataFrame(add)], ignore_index=True)
# seed-42 control: val == final (1000k) -> evaluated once as 'val'
# noise
def curve(f): return pd.read_csv(f).drop_duplicates("timesteps", keep="last").sort_values("timesteps")
nz = {}
for f in glob.glob(str(R / "exp1_noise/runs/*_curve.csv")) + glob.glob(str(R / "exp2_clean_scratch/runs/*_curve.csv")):
    g = curve(f); tag = Path(f).name.replace("_curve.csv", "")
    for _, r in g.iterrows(): nz[(tag, int(r.timesteps))] = (r.own_noise, r.total_noise)
C = pd.concat([pd.read_csv(f) for f in glob.glob(str(R / "eval/control_noise_p*.csv"))])
for _, r in C.iterrows():
    s, t = re.search(r"s(\d+) @(\d+)", r.policy).groups(); nz[(f"M_milp_la_eps0_v3_sp3000_seed{s}", int(t))] = (r.own_noise, r.own_noise)
A = pd.concat([pd.read_csv(f) for f in glob.glob(str(R / "eval/A0_val_la_p*.csv"))])
for _, r in A.iterrows():
    s, t = re.search(r"s(\d+) @(\d+)", r.policy).groups(); nz[(f"A0R2_seed{s}", int(t))] = (r.own_noise, r.own_noise)
def key(r):
    if r.exp == "exp1": return (f"M_milp_la_eps{str(r.variant).replace('.', 'p').replace('p0', 'p0') if r.variant else '0'}_v3_sp3000_seed{r.seed}", r.kstep * 1000)
    if r.variant.startswith("R2"): return (f"A0R2_seed{r.seed}", r.kstep * 1000)
    return (f"A0_mask_clean_{r.variant.split(', ')[1].split()[0]}_v3_sp3000_seed{r.seed}", r.kstep * 1000)
def eps_tag(v): return "0" if v == 0 else ("%g" % v).replace(".", "p")
S["noise_key"] = [(f"M_milp_la_eps{eps_tag(r.variant)}_v3_sp3000_seed{r.seed}", r.kstep * 1000) if r.exp == "exp1" else key(r) for _, r in S.iterrows()]
for k in [0, 1]:
    S[["own_noise", "total_noise"][k]] = [nz.get(tuple(x), (np.nan, np.nan))[k] if tuple(x) in nz or (x[0], x[1] + 1088) not in nz else nz[(x[0], x[1] + 1088)][k] for x in S.noise_key]
S = S.drop(columns="noise_key").sort_values(["exp", "variant", "ckpt", "seed"]); S.to_csv(O / "per_seed.csv", index=False)
cols = ["OR", "gap", "pen_gap", "ful", "fleet", "rho", "feasible", "frontier_gap", "own_noise", "total_noise", "sd_viol"]
G = S.groupby(["exp", "variant", "ckpt"])[cols].agg(["mean", "std"]); G.columns = [f"{a}_{b}" for a, b in G.columns]; G.to_csv(O / "mean_sd.csv"); print(G.round(3).to_string())
# per-checkpoint fleet / noise (exp1 incl. control, exp2)
P = []
for f in glob.glob(str(R / "exp1_noise/runs/*_curve.csv")) + glob.glob(str(R / "exp2_clean_scratch/runs/*_curve.csv")) + glob.glob(str(B / "stageD/M_milp_la_v3_sp3000_seed*_curve.csv")):
    g = curve(f); tag = Path(f).name.replace("_curve.csv", "")
    if "stageD" in f:
        g["noise_eps"] = 0.0; tag0 = tag.replace("M_milp_la", "M_milp_la_eps0"); g["own_noise"] = [nz.get((tag0, int(t)), (np.nan,))[0] for t in g.timesteps]; g["total_noise"] = g.own_noise; g["source"] = "existing final configuration (eps=0 control)"
    else: g["source"] = "revision"
    g["run"] = tag; P.append(g)
P = pd.concat(P); P.to_csv(O / "per_checkpoint.csv", index=False)
print(S[["policy", "fleet", "OR", "own_noise", "total_noise"]].round(3).to_string())
