"""Revision 3 (R1.5, R2.3): performance profile of the warm-start study, with the unrestricted reference re-solved with a
600 s limit on the 42 instances where the 100 s solve timed out (long600.py). Reads long600.csv and best_and_bounds.csv
(best known solution and best lower bound per instance, updated with the 600 s runs). Run from the repository root; long600.csv and best_and_bounds.csv are read from artifacts/experiments/revision2/long600/."""
import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7, "axes.titlesize": 8.5, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
W=pd.read_csv("artifacts/experiments/revision2/heldout80/warm_full_runs.csv"); L=pd.read_csv("artifacts/experiments/revision2/long600/long600.csv").set_index('instance'); zs=pd.read_csv("artifacts/experiments/revision2/long600/best_and_bounds.csv",index_col=0).zstar_new
def ttt(traj, z, tol):
    if not isinstance(traj,str) or not traj: return np.inf
    for p in traj.split(';'):
        t,o=map(float,p.split(':'))
        if o<=z*(1+tol/100)+1e-6: return t
    return np.inf
N=W[W.config=='none'].set_index('instance')
cfgs=[("No warm start or fixing (600 s limit where 100 s timed out)",None,"#222","-"),
      ("Fine-tuned PPO fixing, τ = 0.001","ppo4[234]_fo001","#2e8b57","-"),("Fine-tuned PPO fixing, τ = 0.02","ppo4[234]_fo02","#2e8b57","--"),("Fine-tuned PPO fixing, τ = 0.05","ppo4[234]_fo05","#2e8b57",":"),
      ("Imitation-only fixing, τ = 0.001","bc[012]_fo001","#c2551f","-"),("Imitation-only fixing, τ = 0.02","bc[012]_fo02","#c2551f","--")]
fig,axs=plt.subplots(1,2,figsize=(190/25.4,3.4),sharey=True); tg=np.logspace(0,np.log10(600),300)
for ax,tol in zip(axs,[0.5,0.1]):
    for lab,pat,c,ls in cfgs:
        if pat is None: T=np.array([ttt(L.loc[i,'traj'] if i in L.index else N.loc[i,'traj'], zs[i], tol) for i in range(100)])
        else:
            g=W[W.config.str.fullmatch(pat)]; T=np.array([ttt(r.traj, zs[r.instance], tol) for r in g.itertuples()])
        ax.plot(tg,[100*(T<=t).mean() for t in tg],ls,color=c,lw=1.3,label=lab)
    ax.set_xscale('log'); ax.set_xlabel('Solve time (s)'); ax.grid(color="#eee",lw=0.6,which='both'); ax.set_title(f"({'a' if tol==0.5 else 'b'}) Within {tol}% of the best solution", loc='left')
axs[0].set_ylabel('Share of instances (%)')
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(0.5,-0.08))
fig.tight_layout(rect=(0,0.1,1,1)); fig.savefig("artifacts/experiments/revision2/long600/figG1_profile.png",dpi=600,bbox_inches='tight'); fig.savefig("artifacts/experiments/revision2/long600/figG1_profile.pdf",bbox_inches='tight')
from PIL import Image; im=Image.open('figG1_profile.png'); im.thumbnail((1300,1300)); im.save('p.png')
