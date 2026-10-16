"""Exp. 1 figure: greedy fleet of the fine-tuned policy against injected noise, with the E4 clean-reward prediction (style of Fig. 3)."""
import pandas as pd, numpy as np, glob, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#555", "axes.labelcolor": "#222", "xtick.color": "#333", "ytick.color": "#333"})
INK, MUTED, A, B, G, GR, PU = "#222", "#777", "#1f5fa8", "#c2551f", "#8a8a8a", "#2e8b57", "#7b4fa0"
R = "experiments/revision"
Sc = pd.concat([pd.read_csv(f) for f in glob.glob("budget_runs/insurance_clean/noise_sim_*.csv")]).drop_duplicates(["noise", "margin"]).reset_index(drop=True)
pred = Sc.loc[Sc.groupby("noise").cost.idxmin()].sort_values("noise"); pred = pred[pred.noise <= 0.2]
S = pd.read_csv(f"{R}/tables/per_seed.csv"); S = S[S.exp == "exp1"].copy(); S["eps"] = S.variant.astype(float)
P = pd.read_csv(f"{R}/tables/per_checkpoint.csv"); P = P[P.run.str.startswith("M_milp_la")].copy()
P["eps"] = P.noise_eps.fillna(0.0)
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.1))
ax = axs[0]
ax.plot(pred.noise, pred.on, "-", color=INK, marker="s", ms=3, lw=1, label="Reward-optimal fleet, clean reward (E4)")
off = {42: -0.0035, 43: 0.0, 44: 0.0035}
for ck, mk, fc, lab in [("final", "o", GR, "Fine-tuned PPO, final checkpoint (per seed)"), ("val", "o", "none", "Fine-tuned PPO, best-validation checkpoint (per seed)")]:
    g = S[S.ckpt == ck]
    ax.scatter(g.eps + g.seed.map(off) + (0.0 if ck == "final" else 0.0), g.fleet, s=16, marker=mk, facecolors=fc, edgecolors=GR, lw=0.9, alpha=0.9, label=lab, zorder=3)
m = S[S.ckpt == "final"].groupby("eps").fleet.agg(["mean", "std"]).reset_index()
ax.errorbar(m.eps, m["mean"], yerr=m["std"], fmt="D", ms=4.5, color=GR, mec="k", mew=0.5, lw=1, capsize=2.5, label="Mean ± SD over seeds, final", zorder=4)
ax.set_xlabel("Injected per-unit noise ε during training"); ax.set_ylabel("Greedy fleet (mean committed units)")
ax.set_xticks([0, 0.02, 0.05, 0.1, 0.2]); ax.set_xticklabels(["0", "0.02", "0.05", "0.1", "0.2"], fontsize=7.5)
ax.legend(fontsize=6, frameon=False, loc="upper left"); ax.grid(color="#eee", lw=0.6); ax.set_title("(a)", loc="left", fontsize=9); ax.set_ylim(12, 30)
ax = axs[1]; cm = plt.get_cmap("viridis"); E = sorted(P.eps.unique())
for k, e in enumerate(E):
    g = P[P.eps == e].groupby("timesteps").test_mean_online.mean().reset_index(); c = cm(k / max(len(E) - 1, 1))
    ax.plot(g.timesteps / 1e6, g.test_mean_online, "-o", ms=2.3, lw=1, color=c, label=f"ε = {e:g}" + (" (control)" if e == 0 else ""))
ax.set_xlabel("Fine-tuning steps (millions)"); ax.set_ylabel("Greedy fleet, mean of three seeds"); ax.legend(fontsize=6.2, frameon=False, ncol=1, loc="upper left")
ax.grid(color="#eee", lw=0.6); ax.set_title("(b)", loc="left", fontsize=9); ax.set_ylim(12, 30)
fig.tight_layout(); fig.savefig(f"{R}/exp1_noise/fig_noise_injection.png", dpi=400, bbox_inches="tight"); plt.close(fig)
print(m.round(2).to_string()); print(P.groupby(["eps"]).apply(lambda g: g[g.timesteps.isin([500000, 1000000])].groupby("timesteps").test_mean_online.mean().round(2).to_dict()))
