"""Revised Figs. 3-6 (revision 1): 190 mm wide, all text >= 7 pt at print size; like-for-like noise accounting in Figs. 3b and 4a.
Run from the repository root. Fig. 6 reads the warm-start summaries given by WARM_DIR."""
import os, glob, pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7, "axes.titlesize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#555", "axes.labelcolor": "#222", "xtick.color": "#333", "ytick.color": "#333", "pdf.fonttype": 42})
INK, MUTED, A, B, G, GR, PU, OR = "#222", "#777", "#1f5fa8", "#c2551f", "#8a8a8a", "#2e8b57", "#7b4fa0", "#e0a030"
W = 190 / 25.4; OUT = "paper_figures/rev"; BR = "budget_runs"; N2 = "experiments/revision2/noise"
def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=600, bbox_inches="tight"); fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------- Fig. 3
Sc = pd.concat([pd.read_csv(f) for f in glob.glob(f"{BR}/insurance_clean/noise_sim_*.csv")]).drop_duplicates(["noise", "margin"]).sort_values(["noise", "margin"]).reset_index(drop=True)
Sl = pd.read_csv(f"{BR}/insurance/noise_sim_all.csv"); RC = pd.read_csv(f"{N2}/rule_noise_sim.csv"); BN = pd.read_csv(f"{N2}/behaviour_noise_all.csv")
dqb = pd.concat([pd.read_csv(x) for x in glob.glob(f"{BR}/dqn_bc/*_curve.csv")])
fig, axs = plt.subplots(1, 2, figsize=(W, 3.3))
ax = axs[0]; cm = plt.get_cmap("viridis"); eps = [e for e in sorted(Sc.noise.unique()) if e in (0, 0.02, 0.05, 0.1, 0.2)]
for k, e in enumerate(eps):   # revision: panel (a) uses the same rule simulation as panel (b) and Table D3
    g = RC[RC.noise == e].sort_values("margin"); c = cm(k / max(len(eps) - 1, 1)); ax.plot(g.on_exec, g.cost / g.cost.min(), "-o", ms=2.5, lw=1.1, color=c, label=f"ε = {e:g}")
    b = g.loc[g.cost.idxmin()]; ax.plot(b.on_exec, 1.0, "*", ms=9, color=c, mec="k", mew=0.4)
ax.set_ylim(0.98, 1.8); ax.set_xlabel("Mean committed units (executed)"); ax.set_ylabel("Training cost / minimum at that ε")
ax.legend(frameon=False, ncol=3, loc="upper right", title="Injected noise", title_fontsize=7); ax.grid(color="#eee", lw=0.6); ax.set_title("(a) Noisy merit-order rule, clean reward", loc="left")
ax = axs[1]
o = Sl.loc[Sl.groupby("noise").cost.idxmin()].sort_values("noise"); ax.plot(o.noise, o.on, "--", color=INK, marker="s", ms=3, lw=1, label="Rule optimum, R2")
o = RC.loc[RC.groupby("noise").cost.idxmin()].sort_values("noise"); ax.plot(o.noise, o.on_exec, "-", color=INK, marker="s", ms=3, lw=1, label="Rule optimum, clean reward")
def grp(n):
    if n.startswith("exp1"): return None
    if n.startswith(("B1", "B2", "B3")): return ("PPO, imitation-initialised (B1–B3)", GR, "o") if n.endswith("last") else None
    if n.startswith("A4_big_ent0"): return ("PPO from scratch, entropy 0", OR, "D") if n.endswith("val-sel") else None
    if n.startswith(("A0", "A1", "A2", "A3", "A5", "A6", "A7", "clean")): return ("PPO from scratch, masked", A, "o") if ("val" in n) else None
    return None
seen = set()
for _, r in BN.iterrows():
    gg = grp(r["name"])
    if gg is None: continue
    lab, c, mk = gg; ax.scatter(r.q_eff_behaviour, r.executed_fleet, s=18, color=c, marker=mk, alpha=0.85, lw=0, label=None if lab in seen else lab); seen.add(lab)
dd = dqb[dqb.timesteps >= 200000].groupby(["eps_final", "seed"]).exec_units_recent.mean().reset_index()
ax.scatter(dd.eps_final, dd.exec_units_recent, marker="^", s=24, color=PU, lw=0, label="DQN, imitation-initialised")
ax.set_xlabel("Total noise $q_{\\mathrm{eff}}$ on training states"); ax.set_ylabel("Mean committed units (executed in training)")
ax.legend(frameon=False, loc="lower right"); ax.grid(color="#eee", lw=0.6); ax.set_title("(b) Agents against the rule optimum", loc="left"); ax.set_xlim(-0.01, 0.45)
fig.tight_layout(); save(fig, "fig3_insurance")

# ---------------- Fig. 4
E = BN[BN["name"].str.startswith("exp1")].copy()
P = pd.read_csv("experiments/revision/tables/per_checkpoint.csv"); P = P[P.run.str.startswith("M_milp_la")].copy(); P["eps"] = P.noise_eps.fillna(0.0)
fig, axs = plt.subplots(1, 2, figsize=(W, 3.2))
ax = axs[0]; o = RC.loc[RC.groupby("noise").cost.idxmin()].sort_values("noise")
ax.plot(o.noise, o.on_exec, "-", color=INK, marker="s", ms=3.5, lw=1, label="Rule optimum, clean reward (executed)")
ax.scatter(E.q_eff_behaviour, E.executed_fleet, s=18, color=GR, lw=0, alpha=0.9, label="Fine-tuned PPO, executed (per seed)", zorder=3)
ax.scatter(E.q_eff_behaviour, E.greedy_fleet_on_behaviour_states, s=18, facecolors="none", edgecolors=GR, lw=0.9, label="Fine-tuned PPO, greedy (per seed)", zorder=3)
m = E.groupby("eps").agg(x=("q_eff_behaviour", "mean"), y=("executed_fleet", "mean"), s=("executed_fleet", "std")).reset_index()
ax.errorbar(m.x, m.y, yerr=m.s, fmt="D", ms=5, color=GR, mec="k", mew=0.5, lw=1, capsize=2.5, label="Executed, mean ± SD", zorder=4)
for _, r in m.iterrows(): ax.annotate(f"ε = {r.eps:g}", (r.x, r.y), xytext=(6, -10), textcoords="offset points", fontsize=7, color=MUTED)
ax.set_xlabel("Total noise $q_{\\mathrm{eff}}$ on training states"); ax.set_ylabel("Mean committed units"); ax.set_ylim(12, 28)
ax.legend(frameon=False, loc="upper left"); ax.grid(color="#eee", lw=0.6); ax.set_title("(a) Fleet against total noise", loc="left")
ax = axs[1]; cm = plt.get_cmap("viridis"); EE = sorted(P.eps.unique())
for k, e in enumerate(EE):
    g = P[P.eps == e].groupby("timesteps").test_mean_online.mean().reset_index(); c = cm(k / max(len(EE) - 1, 1))
    ax.plot(g.timesteps / 1e6, g.test_mean_online, "-o", ms=2.5, lw=1.1, color=c, label=f"ε = {e:g}" + (" (control)" if e == 0 else ""))
ax.set_xlabel("Fine-tuning steps (millions)"); ax.set_ylabel("Greedy fleet on test instances"); ax.legend(frameon=False, loc="upper left", title="Injected noise", title_fontsize=7)
ax.grid(color="#eee", lw=0.6); ax.set_title("(b) Greedy fleet during fine-tuning", loc="left"); ax.set_ylim(12, 28)
fig.tight_layout(); save(fig, "fig4_noise_injection")

# ---------------- Fig. 5
fig, axs = plt.subplots(1, 2, figsize=(W, 3.2), sharey=True)
ax = axs[0]
for pat, lab, c in [("B1_bc_ft_*", "B1: standard", B), ("B3_bc_ft_ent0_*", "B3: standard, no entropy bonus", OR), ("B2_bc_ft_cons_*", "B2: conservative", GR)]:
    for k, f in enumerate(sorted(glob.glob(f"{BR}/stageB/{pat}_curve.csv"))):
        g = pd.read_csv(f).sort_values("timesteps"); ax.plot(g.timesteps / 1e3, g.test_mean_online, color=c, lw=1.1, label=lab if k == 0 else None)
ax.axhline(13.8, color=INK, lw=0.8, ls=":"); ax.text(20, 12.2, "rule imitated (13.8)", ha="left", fontsize=7, color=MUTED)
ax.set_xlabel("Fine-tuning steps (×10³)"); ax.set_ylabel("Mean committed units (greedy)"); ax.legend(frameon=False, loc="upper left"); ax.grid(color="#eee", lw=0.6); ax.set_title("(a) PPO, one line per seed", loc="left")
ax = axs[1]; cs = {0.005: GR, 0.02: OR, 0.1: B}
for e, c in cs.items():
    for sd in (42, 43, 44):
        g = dqb[(dqb.eps_final == e) & (dqb.seed == sd)].sort_values("timesteps")
        ax.plot(g.timesteps / 1e3, g.test_mean_online, "-", color=c, lw=1, alpha=0.9, label=f"ε = {e:g}" if sd == 42 else None)
        ax.plot(g.timesteps / 1e3, g.exec_units_recent, ":", color=c, lw=1.1)
ax.plot([], [], "k-", lw=1, label="greedy"); ax.plot([], [], "k:", lw=1.1, label="executed")
ax.axhline(12.7, color=INK, lw=0.8, ls=":"); ax.set_xlabel("Fine-tuning steps (×10³)"); ax.legend(frameon=False, ncol=2, loc="upper left"); ax.grid(color="#eee", lw=0.6)
ax.set_title("(b) DQN, one line per seed", loc="left"); ax.set_ylim(10, 50)
fig.tight_layout(); save(fig, "fig5_drift")

# ---------------- Fig. 6
WD = os.environ.get("WARM_DIR", os.path.expanduser("~/mnt/Paper Mahrani/longer_training/warm_full"))
S = pd.read_csv(f"{WD}/warm_summary_seed.csv"); C = pd.read_csv(f"{WD}/check_runs.csv")
gm = lambda v: np.exp(np.log(v).mean())
CS = C.groupby("config").agg(sp=("speedup", gm), gap_mean=("gap", "mean")).reset_index()
lab = {"fo001": "0.001", "fo02": "0.02", "fo05": "0.05"}; col = "gap_mean"
fig, ax = plt.subplots(figsize=(W, 3.9))
for fam, c, mk, name in [("ppo", GR, "D", "Fine-tuned PPO, fixing (3 seeds)"), ("bc", B, "o", "Imitation-only policy, fixing (3 seeds)")]:
    g = S[(S.fam == fam) & (S.thr != "warm")].groupby("thr").agg(sx=("sp_geo", "mean"), sxs=("sp_geo", "std"), my=(col, "mean"), ylo=(col, "min"), yhi=(col, "max")).reindex(["fo001", "fo02", "fo05"])
    ax.errorbar(g.sx, g.my, yerr=[g.my - g.ylo, g.yhi - g.my], xerr=g.sxs, color=c, marker=mk, ms=5.5, lw=1.3, capsize=2, label=name)
    for t, r in g.iterrows(): ax.annotate(f"τ = {lab[t]}", (r.sx, r.my), xytext=((5, -11) if fam == "ppo" else {"fo001": (-48, 4), "fo02": (9, -4), "fo05": (-52, -3)}[t]), textcoords="offset points", fontsize=7, color=c)
m = CS[CS.config.str.startswith("bcm")]
g = m.groupby(m.config.str.split("_").str[-1]).agg(sx=("sp", "mean"), my=(col, "mean"), ylo=(col, "min"), yhi=(col, "max")).reindex(["fo001", "fo02"])
ax.errorbar(g.sx, g.my, yerr=[g.my - g.ylo, g.yhi - g.my], color=B, marker="o", mfc="white", ms=5.5, lw=1.1, ls="--", capsize=2, label="Imitation-only, matched to PPO's count")
r = CS[CS.config.str.startswith("rulefix")].copy(); r["m"] = r.config.str.split("_m").str[1].astype(float); r = r.sort_values("m")
ax.plot(r.sp, r[col], color=A, marker="P", ms=5.5, lw=1.1, label="Merit-order heuristic fixing")
for _, rr in r.iterrows(): ax.annotate(f"m = {rr.m:g}", (rr.sp, rr[col]), xytext=(0, 7), textcoords="offset points", fontsize=7, color=A, ha="center")
rr = S[(S.src == "scratch42") & (S.thr == "fo02")].iloc[0]; ax.scatter(rr.sp_geo, rr[col], color=PU, marker="v", s=34, zorder=3, label="PPO from scratch, fixing τ = 0.02")
for cfg, c, mk, name in [("none", INK, "x", "No warm start"), ("rule", G, "P", "Rule warm start"), ("ppo42", GR, "s", "PPO warm start"), ("bc0", B, "s", "Imitation-only warm start"), ("scratch42", PU, "^", "PPO from scratch, warm start")]:
    rr = S[(S.src == cfg) & (S.thr == "warm")].iloc[0]; ax.scatter(rr.sp_geo, rr[col], color=c, marker=mk, s=30, zorder=3, label=name)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Speed-up over no warm start (geometric mean over instances)"); ax.set_ylabel("Mean cost above best solution found (%)")
ax.grid(color="#eee", lw=0.6, which="both"); ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))
fig.tight_layout(); save(fig, "fig6_warmstart")
print("done")
