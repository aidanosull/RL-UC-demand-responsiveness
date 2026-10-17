import pandas as pd, numpy as np, glob, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#555", "axes.labelcolor": "#222", "xtick.color": "#333", "ytick.color": "#333"})
INK, MUTED, A, B, G, GR, PU = "#222", "#777", "#1f5fa8", "#c2551f", "#8a8a8a", "#2e8b57", "#7b4fa0"
U = pd.read_csv("unified/unified_all.csv")
_m = pd.concat([pd.read_csv(f) for f in glob.glob("unified100_lookahead/unified_ref_p*.csv")]); _m = _m[_m.family == "MILP"].iloc[0]
for c in ["units", "OR_median", "ful"]: U.loc[U.family == "MILP", c] = _m[c]
st = U[U.family.str.startswith("static")][["ful", "OR_median", "units"]].sort_values("ful").to_numpy()
env = []
for f, o, k in st[::-1]:
    if not env or o < env[-1][1]: env.append((f, o, k))
env = np.array(env[::-1])
# DQN (look-ahead basis, from training logs)
dq = pd.concat([pd.read_csv(x) for x in glob.glob("dqn/*_curve.csv")]); dq = dq[dq.timesteps == 500000]
dqb = pd.concat([pd.read_csv(x) for x in glob.glob("dqn_bc/*_curve.csv")])
# ---------------- Fig 2: overview
def fam(p):
    if p.startswith("PPO R2"): return ("Standard PPO (R2, 2 observations)", A, "o")
    if p.startswith("PPO R"): return None
    if p.startswith("A"): return ("Masked PPO (default and tuned)", "#5b9bd5", "s")
    if p.startswith(("B2", "R_rule", "M_milp")): return ("Imitation + conservative PPO", GR, "D")
    if p.startswith("Merit"): return ("Merit-order rule", INK, "P")
    if p.startswith("MILP"): return ("Thermal-only MILP optimum", B, "*")
    return None
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axs[0]; m = env[:, 0] >= 98.8
ax.plot(env[m, 0], env[m, 1], color=G, lw=1.2, zorder=1, label="Static-fleet frontier")
for kk in (20, 22, 25, 28, 30):
    r = U[(U.policy == f"Static fl k={kk}")].iloc[0]
    ax.annotate(f"k={kk}", (r.ful, r.OR_median), xytext=(-3, 5), textcoords="offset points", fontsize=6, color=MUTED, ha="right")
seen = set()
for _, r in U.iterrows():
    if "[last]" in str(r.get("group", "")) or "last@" in r.policy: continue
    f_ = fam(r.policy)
    if f_ is None or r.ful < 98.8: continue
    lab, c, mk = f_; ax.scatter(r.ful, r.OR_median, color=c, marker=mk, s=60 if mk == "*" else 22, edgecolor="white", linewidth=0.5, zorder=3, label=None if lab in seen else lab); seen.add(lab)
for _, r in dq.iterrows():
    ax.scatter(r.test_fulfilment_pct, r.test_OR_median, color=PU, marker="^", s=24, edgecolor="white", linewidth=0.5, zorder=3, label=None if "DQN" in seen else "DQN from scratch"); seen.add("DQN")
ax.set_xlim(98.8, 100.05); ax.set_ylim(1.0, 1.75); ax.set_xlabel("Demand fulfilment (%)"); ax.set_ylabel("Median O.R. (look-ahead dispatch)")
ax.grid(color="#eee", lw=0.6); ax.legend(fontsize=6.2, frameon=False, loc="upper left"); ax.set_title("(a)", loc="left", fontsize=9)
ax = axs[1]
rows = [("Standard PPO", U[U.policy.str.startswith("PPO R2")].units), ("Masked PPO, tuned", U[U.policy.str.match(r"^A\d")].units),
        ("DQN from scratch", dq.test_mean_online), ("Imitation + PPO", U[U.policy.str.startswith(("B2", "R_rule", "M_milp"))].units),
        ("Merit-order rule (m 1.0–1.2)", U[U.family == "rule"].units)]
for y, (lab, v) in enumerate(rows[::-1]):
    v = np.asarray(v, float); ax.plot([v.min(), v.max()], [y, y], color=G, lw=1); ax.scatter(v, [y] * len(v), s=14, color=A if "PPO" in lab and "Imitation" not in lab else (PU if "DQN" in lab else (GR if "Imitation" in lab else INK)), zorder=3)
milp_u = U[U.family == "MILP"].units.iloc[0]; ax.axvline(milp_u, color=B, lw=1, ls="--"); ax.text(milp_u + 0.4, len(rows) - 0.55, "MILP", color=B, fontsize=7)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=7); ax.set_xlabel("Mean committed units"); ax.set_xlim(10, 34)
ax.grid(axis="x", color="#eee", lw=0.6); ax.set_title("(b)", loc="left", fontsize=9)
fig.tight_layout(); fig.savefig("figs_v9/fig2_overview.png", dpi=400, bbox_inches="tight"); plt.close(fig)
# ---------------- Fig 3: exploration-noise insurance
Sc = pd.concat([pd.read_csv(f) for f in glob.glob("insurance_clean/noise_sim_*.csv")]).drop_duplicates(["noise", "margin"]).sort_values(["noise", "margin"]).reset_index(drop=True)
Sl = pd.read_csv("insurance/noise_sim_all.csv"); AN = pd.read_csv("insurance/agent_noise.csv")
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.1))
ax = axs[0]; cm = plt.get_cmap("viridis"); eps = sorted(Sc.noise.unique())
for k, e in enumerate(eps):
    g = Sc[Sc.noise == e]; c = cm(k / max(len(eps) - 1, 1)); ax.plot(g.on, g.cost / g.cost.min(), "-o", ms=2.3, lw=1, color=c, label=f"ε = {e:g}")
    b = g.loc[g.cost.idxmin()]; ax.plot(b.on, 1.0, "*", ms=8, color=c, mec="k", mew=0.4)
ax.set_ylim(0.98, 1.6); ax.set_xlabel("Mean committed units"); ax.set_ylabel("Training cost / minimum at that ε"); ax.legend(fontsize=6.2, frameon=False, ncol=2)
ax.grid(color="#eee", lw=0.6); ax.set_title("(a)", loc="left", fontsize=9)
ax = axs[1]
for S, lab, ls in [(Sl, "Reward-optimal fleet, reward R2", "--"), (Sc, "Reward-optimal fleet, clean reward", "-")]:
    o = S.loc[S.groupby("noise").cost.idxmin()].sort_values("noise"); ax.plot(o.noise, o.on, ls, color=INK, marker="s", ms=3, lw=1, label=lab)
seen = set()
for _, r in AN.iterrows():
    key = "B" if r.agent.startswith(("B", "BC")) else "A"; lab = "PPO, imitation-initialised (B1–B3)" if key == "B" else "PPO from scratch, masked"
    ax.scatter(r.noise_eps, r.units_det, s=16, color=GR if key == "B" else A, alpha=0.85, label=None if lab in seen else lab); seen.add(lab)
for _, r in dqb[dqb.timesteps >= 200000].groupby(["eps_final", "seed"]).exec_units_recent.mean().reset_index().iterrows():
    ax.scatter(r.eps_final, r.exec_units_recent, marker="^", s=24, color=PU, label=None if "dqn" in seen else "DQN, imitation-initialised (executed)"); seen.add("dqn")
ax.set_xlabel("Per-unit exploration noise ε"); ax.set_ylabel("Committed units"); ax.legend(fontsize=6, frameon=False, loc="lower right"); ax.grid(color="#eee", lw=0.6)
ax.set_title("(b)", loc="left", fontsize=9)
fig.tight_layout(); fig.savefig("figs_v9/fig3_insurance.png", dpi=400, bbox_inches="tight"); plt.close(fig)
# ---------------- Fig 4: drift during fine-tuning
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
ax = axs[0]
for pat, lab, c in [("B1_bc_ft_*", "B1: lr 3×10⁻⁴, clip 0.2, entropy 0.01", B), ("B3_bc_ft_ent0_*", "B3: lr 3×10⁻⁴, clip 0.2, entropy 0", "#e0a030"), ("B2_bc_ft_cons_*", "B2: lr 10⁻⁴, clip 0.1, entropy 0", GR)]:
    for k, f in enumerate(sorted(glob.glob(f"stageB/{pat}_curve.csv"))):
        g = pd.read_csv(f).sort_values("timesteps"); ax.plot(g.timesteps / 1e3, g.test_mean_online, color=c, lw=1, label=lab if k == 0 else None)
ax.axhline(13.8, color=INK, lw=0.8, ls=":"); ax.text(20, 12.0, "rule copied (13.8)", ha="left", fontsize=6.5, color=MUTED)
ax.set_xlabel("Fine-tuning steps (×10³)"); ax.set_ylabel("Mean committed units (greedy)"); ax.legend(fontsize=6.2, frameon=False, loc="upper left"); ax.grid(color="#eee", lw=0.6); ax.set_title("(a) PPO", loc="left", fontsize=9)
ax = axs[1]; cs = {0.005: GR, 0.02: "#e0a030", 0.1: B}; mks = {42: "o", 43: "s", 44: "^"}
for e, c in cs.items():
    for sd, mk in mks.items():
        g = dqb[(dqb.eps_final == e) & (dqb.seed == sd)].sort_values("timesteps")
        ax.plot(g.timesteps / 1e3, g.test_mean_online, "-", marker=mk, ms=2.5, color=c, lw=0.9, label=f"ε = {e:g}" if sd == 42 else None)
        ax.plot(g.timesteps / 1e3, g.exec_units_recent, ":", color=c, lw=0.9)
ax.plot([], [], "k-", lw=0.9, label="greedy (one marker per seed)"); ax.plot([], [], "k:", lw=0.9, label="executed")
ax.axhline(12.7, color=INK, lw=0.8, ls=":"); ax.set_xlabel("Fine-tuning steps (×10³)"); ax.legend(fontsize=5.8, frameon=False, ncol=2, loc="upper left"); ax.grid(color="#eee", lw=0.6); ax.set_title("(b) DQN (three seeds)", loc="left", fontsize=9)
ax.set_ylim(10, 50)
fig.tight_layout(); fig.savefig("figs_v9/fig4_drift.png", dpi=400, bbox_inches="tight"); plt.close(fig)
# ---------------- Fig A1: learning curves (fleet size)
fig, ax = plt.subplots(figsize=(6.4, 3.0))
for pat, lab, c in [("dispatchfuel/v2_sp1000_seed*_curve.csv", "Standard PPO, R2, basic obs.", A), ("dispatchfuel/v3_sp3000_seed*_curve.csv", "Standard PPO, R2, balance-aware obs.", "#5b9bd5"),
                    ("stageA/A0_mask_*_curve.csv", "Masked PPO (default)", PU), ("stageD/M_milp_la_*_curve.csv", "Imitation + PPO (MILP teacher, final)", GR)]:
    for k, f in enumerate(sorted(glob.glob(pat))):
        g = pd.read_csv(f).sort_values("timesteps"); ax.plot(g.timesteps / 1e3, g.test_mean_online, color=c, lw=0.9, alpha=0.9, label=lab if k == 0 else None)
ax.axhline(U[U.family == "MILP"].units.iloc[0], color=B, ls="--", lw=0.8); ax.text(1000, 12.2, "MILP", color=B, fontsize=7, ha="right")
ax.set_xlabel("Training steps (×10³)"); ax.set_ylabel("Mean committed units (test)"); ax.legend(fontsize=6.5, frameon=False, loc="upper right", ncol=2); ax.grid(color="#eee", lw=0.6); ax.set_ylim(8, 42)
fig.tight_layout(); fig.savefig("figs_v9/figA1_curves.png", dpi=400, bbox_inches="tight"); plt.close(fig)
print("ok")
