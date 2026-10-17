import pandas as pd, numpy as np, glob
U="/mnt/user-data/uploads/Paper Mahrani/longer_training/warm_full/"
dev=pd.read_csv(U+"device_runs.csv"); dev["machine"]="A"
cl=pd.concat([pd.read_csv(f) for f in glob.glob("/home/claude/warm/budget_runs/warm/full_all_p*.csv")]); cl["machine"]="B"
dev=dev[(dev.instance<60)|(dev.instance>=95)]; cl=cl[(cl.instance>=60)&(cl.instance<95)]
D=pd.concat([dev,cl]).drop_duplicates(["instance","config"]); print("rows",len(D), D.groupby("config").size().min())
M=pd.read_csv(U+"stage0_milp_all.csv").drop_duplicates("instance"); mo=dict(zip(M.instance.astype(int),M.milp_obj.astype(float)))
FREE=["none","rule","ppo42","bc0","scratch42"]
ref={i:min(D[(D.instance==i)&D.config.isin(FREE)].obj.min(), mo[i]) for i in range(100)}
D["t"]=D.t_prep+D.t_solve; D["gap"]=[(o/ref[i]-1)*100 for o,i in zip(D.obj,D.instance)]
D["src"]=D.config.str.split("_fo").str[0]; D["thr"]=D.config.str.extract(r"_(fo\d+)$")[0].fillna("warm")
D["fam"]=D.src.str.replace(r"\d+$","",regex=True)
tn=D[D.config=="none"].set_index("instance").t; D["speedup"]=[tn[i]/t for i,t in zip(D.instance,D.t)]
def tt(r,tol):
    R=ref[r.instance]; tr=str(r.traj)
    if "_fo" not in r.config and r.config!="none" and r.start_obj<=R*(1+tol): return r.t_prep
    if tr not in ("nan",""):
        for x in tr.split(";"):
            a,b=map(float,x.split(":"))
            if b<=R*(1+tol): return a+r.t_prep
    return np.nan
D["t01"]=[tt(r,0.001) for _,r in D.iterrows()]
D.to_csv("/home/claude/warm/an/warm_full_runs.csv",index=False)
# per-config (per seed) summary
S=D.groupby(["fam","src","thr"]).agg(n=("instance","size"),t_mean=("t","mean"),t_med=("t","median"),sp_med=("speedup","median"),sp_geo=("speedup",lambda v:np.exp(np.log(v).mean())),
    gap_mean=("gap","mean"),gap_med=("gap","median"),gap_p95=("gap",lambda v:np.percentile(v,95)),gap_max=("gap","max"),w01=("gap",lambda v:(v<=0.1).mean()*100),
    fixed=("n_fixed",lambda v:(v/3672).mean()*100),solved=("status",lambda v:(v=="Optimal").mean()*100),t01=("t01",lambda v:v.fillna(100).mean())).reset_index()
pd.set_option("display.width",260); print(S.round(3).to_string())
# seed-aggregated
G=S.groupby(["fam","thr"]).agg(seeds=("src","size"),**{f"{c}":(c,"mean") for c in ["t_mean","t_med","sp_med","sp_geo","gap_mean","gap_med","gap_p95","gap_max","w01","fixed","solved"]},gap_sd=("gap_mean","std"),sp_sd=("sp_geo","std")).reset_index()
print(G.round(3).to_string()); G.to_csv("/home/claude/warm/an/warm_summary.csv",index=False); S.to_csv("/home/claude/warm/an/warm_summary_seed.csv",index=False)
# machine check
print(D[D.config=="none"].groupby("machine").t.median())
