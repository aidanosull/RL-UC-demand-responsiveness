import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#555"})
S=pd.read_csv("warm_summary_seed.csv"); C=pd.read_csv("check_runs.csv")
INK,B,GR,PU,G,BL="#222","#c2551f","#2e8b57","#7b4fa0","#8a8a8a","#1f5fa8"
gm=lambda v:np.exp(np.log(v).mean())
CS=C.groupby("config").agg(sp=("speedup",gm),gap_mean=("gap","mean"),gap_p95=("gap",lambda v:np.percentile(v,95))).reset_index()
lab={"fo001":"0.001","fo02":"0.02","fo05":"0.05"}; OFF={1.3:(0,7,"center"),1.5:(0,7,"center"),2.0:(0,7,"center")}
fig,ax0=plt.subplots(figsize=(7.4,3.3)); axs=[ax0]
for k,(ax,col,yl) in enumerate([(axs[0],"gap_mean","Mean cost above best solution (%)")]):
    for fam,c,mk,name in [("ppo",GR,"D","Fine-tuned PPO (3 seeds)"),("bc",B,"o","Imitation-only policy (3 seeds)")]:
        g=S[(S.fam==fam)&(S.thr!="warm")].groupby("thr").agg(sx=("sp_geo","mean"),sxs=("sp_geo","std"),my=(col,"mean"),ylo=(col,"min"),yhi=(col,"max")).reindex(["fo001","fo02","fo05"])
        ax.errorbar(g.sx,g.my,yerr=[g.my-g.ylo,g.yhi-g.my],xerr=g.sxs,color=c,marker=mk,ms=5,lw=1.2,capsize=2,label=name+", fixing")
        if k==0:
            for t,r in g.iterrows(): ax.annotate(f"τ = {lab[t]}",(r.sx,r.my),xytext=(4,-10 if fam=="ppo" else (-30 if t=="fo02" else 5)),textcoords="offset points",fontsize=6.3,color=c)
    m=CS[CS.config.str.startswith("bcm")]
    g=m.groupby(m.config.str.split("_").str[-1]).agg(sx=("sp","mean"),my=(col,"mean"),ylo=(col,"min"),yhi=(col,"max")).reindex(["fo001","fo02"])
    ax.errorbar(g.sx,g.my,yerr=[g.my-g.ylo,g.yhi-g.my],color=B,marker="o",mfc="white",ms=5,lw=1,ls="--",capsize=2,label="Imitation-only, matched to PPO's fixing count")
    r=CS[CS.config.str.startswith("rulefix")].copy(); r["m"]=r.config.str.split("_m").str[1].astype(float); r=r.sort_values("m")
    ax.plot(r.sp,r[col],color=BL,marker="P",ms=5,lw=1,label="Merit-order heuristic fixing (margin m)")
    if k==0:
        for _,rr in r.iterrows():
            dx,dy,ha=OFF[rr.m]; ax.annotate(f"m = {rr.m:g}",(rr.sp,rr[col]),xytext=(dx,dy),textcoords="offset points",fontsize=6.3,color=BL,ha=ha)
    rr=S[(S.src=="scratch42")&(S.thr=="fo02")].iloc[0]; ax.scatter(rr.sp_geo,rr[col],color=PU,marker="v",s=30,zorder=3,label="PPO from scratch, fixing (τ = 0.02)")
    for cfg,c,mk,name in [("none",INK,"x","No warm start"),("rule",G,"P","Rule warm start"),("ppo42",GR,"s","PPO warm start"),("bc0",B,"s","Imitation warm start"),("scratch42",PU,"^","PPO from scratch, warm start")]:
        rr=S[(S.src==cfg)&(S.thr=="warm")].iloc[0]; ax.scatter(rr.sp_geo,rr[col],color=c,marker=mk,s=26,zorder=3,label=name)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Speed-up over no warm start (geometric mean)"); ax.set_ylabel(yl); ax.grid(color="#eee",lw=0.6,which="both")
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=3,fontsize=6.2,frameon=False,bbox_to_anchor=(0.5,-0.1))
fig.tight_layout(rect=(0,0.12,1,1)); fig.savefig("fig5_warmstart.png",dpi=400,bbox_inches="tight")
