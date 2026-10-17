import sys, pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
GA = len(sys.argv) > 1 and sys.argv[1] == "ga"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#555"})
V="/mnt/user-data/uploads/Paper Mahrani/Figures/v9/"
U=pd.read_csv(V+"unified_all_v9.csv"); U=U[~U.family.str.startswith("static")]
R=lambda pg:1+np.asarray(pg,float)/100
pts={}
s_=U[U.policy.str.startswith("PPO R2")]; pts["Standard PPO"]=(s_.units,R(s_.pengap100))
A=U[U.policy.str.match(r"^A\d")]; pts["Masked PPO"]=(A.units,R(A.pengap100))
D=pd.read_csv(V+"dqn100.csv"); pts["DQN"]=(D.units,R(D.pgap))
r=U[U.family=="rule"]; pts["Rule"]=(r.units,R(r.pengap100))
b=U[U.family=="BC"]; pts["Imitation only"]=(b.units,R(b.pengap100))
c=U[U.policy.str.match(r"^(B2_|R_rule|M_milp)")]; pts["Conservative"]=(c.units,R(c.pengap100))
CL=pd.DataFrame(dict(units=[29.965,29.796,28.264,28.060,28.047,26.838],pen=[49.471,53.902,51.563,51.931,47.089,46.388]))  # Exp.2 per_seed.csv: econ s42-44, look-ahead s42-44, best val.
pts["Masked PPO, clean"]=(CL.units,R(CL.pen))
pts["B1"]=([22.59,22.56,24.89],R([93.6,79.6,47.7])); pts["B3"]=([18.77,15.83,15.86],R([18.9,20.8,21.4]))
if GA:
    pts["Masked PPO"]=(np.r_[np.asarray(pts["Masked PPO"][0],float),CL.units],np.r_[np.asarray(pts["Masked PPO"][1],float),R(CL.pen)]); del pts["Masked PPO, clean"], pts["B1"], pts["B3"]
INK,BL,LB,PU,GR,OR,AM,RED,GY="#222","#1f5fa8","#6aa0d8","#7b4fa0","#2e8b57","#c2551f","#d9a02a","#b2182b","#9a9a9a"
YMAX=3.9
if not GA:
    fig,ax=plt.subplots(figsize=(8.2,3.9 if GA else 3.6))
    st={"Standard PPO":dict(c=BL,m="o",s=26),"Masked PPO":dict(c=LB,m="s",s=24),"DQN":dict(c=PU,m="^",s=36),
        "Rule":dict(c=INK,m="P",s=50),"Imitation only":dict(c=GY,m="o",s=32,hollow=True),"Conservative":dict(c=GR,m="D",s=28),
        "Masked PPO, clean":dict(c=LB,m="s",s=24,hollow=True),"B1":dict(c=OR,m="v",s=40),"B3":dict(c=AM,m="v",s=40)}
    for k,(x,y) in pts.items():
        s=st[k]; x=np.asarray(x,float); y=np.asarray(y,float); clip=y>YMAX
        ax.scatter(x[~clip],y[~clip],s=s["s"],marker=s["m"],facecolors="white" if s.get("hollow") else s["c"],edgecolors=s["c"],linewidths=1.1 if s.get("hollow") else 0.6,zorder=3)
        for xx,yy in zip(x[clip],y[clip]):
            ax.scatter([xx],[YMAX*0.985],s=s["s"],marker=s["m"],color=s["c"],zorder=3,clip_on=False)
            ax.annotate(f"{yy:.1f}×",(xx,YMAX*0.985),xytext=(6,-2),textcoords="offset points",fontsize=6.8,color=s["c"],va="center")
    ax.scatter([12.94],[1.0],marker="*",s=190,color=RED,edgecolor="white",linewidth=0.6,zorder=5)
    ax.set_yscale("log"); ax.set_ylim(0.925,YMAX); ax.set_xlim(11.0,37.5)
    ax.set_yticks([1,1.1,1.25,1.5,2,3]); ax.set_yticklabels(["1.0","1.1","1.25","1.5","2","3"]); ax.minorticks_off()
    ax.set_xlabel("Mean committed units"); ax.set_ylabel("Penalised cost relative to\nthermal-only MILP optimum"); ax.grid(color="#eee",lw=0.6)
    T=dict(fontsize=7.6)
    ax.text(31.0,3.0,"Trained from scratch: about twice\nthe optimal fleet, 1.5–8× the optimal cost",ha="center",va="center",color=BL,**T)
    leg=[Line2D([],[],ls="",marker="o",color=BL,ms=5,label="PPO"),Line2D([],[],ls="",marker="s",color=LB,ms=5,label="Masked PPO"),Line2D([],[],ls="",marker="^",color=PU,ms=5,label="DQN")]
    L1=ax.legend(handles=leg,loc="upper right",bbox_to_anchor=(1.0,1.02),fontsize=7,frameon=False,ncol=3,handletextpad=0.2,columnspacing=0.8)
    ax.add_artist(L1); ax.legend(handles=[Line2D([],[],ls="",marker="s",color=LB,mfc="white",mew=1.1,ms=5,label="Masked PPO, clean reward")],loc="upper right",bbox_to_anchor=(1.0,0.95),fontsize=7,frameon=False,handletextpad=0.2)
    ax.text(13.25,0.985,"MILP optimum",color=RED,ha="left",va="top",fontsize=7.2)
    ax.annotate("Merit-order rule\n(within 10–24%)",(12.71,1.243),xytext=(11.3,1.52),color=INK,ha="left",arrowprops=dict(arrowstyle="-",color=INK,lw=0.7),**T)
    ax.annotate("Imitation + conservative\nfine-tuning (within 5–14%)",(16.5,1.12),xytext=(17.6,1.045),color=GR,ha="left",va="center",arrowprops=dict(arrowstyle="-",color=GR,lw=0.7),**T)
    ax.annotate("Imitation only:\nlarge shortfalls",(12.9,3.53),xytext=(13.9,3.3),color=GY,ha="left",va="center",arrowprops=dict(arrowstyle="-",color=GY,lw=0.7),**T)
    ax.annotate("",xy=(22.1,1.78),xytext=(14.6,1.22),arrowprops=dict(arrowstyle="-|>",color=OR,lw=1.2,connectionstyle="arc3,rad=-0.2"))
    ax.text(17.3,1.78,"Standard fine-tuning\ndrifts back to over-commitment",color=OR,ha="center",**T)
    ax.annotate("Without entropy\nbonus: smaller drift",(18.77,1.19),xytext=(20.0,1.32),color=AM,ha="left",arrowprops=dict(arrowstyle="-",color=AM,lw=0.7),fontsize=7.2)
    if GA:
        fig.suptitle("Why reinforcement learning over-commits in unit commitment, and how to fix it",fontsize=10.5,fontweight="bold",x=0.02,ha="left",y=0.995)
        ax.text(0.985,0.06,"Fine-tuned policy as a MILP guide:\n3.8–8.5× faster solves within 0.10–0.25%",transform=ax.transAxes,ha="right",va="bottom",fontsize=7.6,color=GR,
                bbox=dict(boxstyle="round,pad=0.4",fc="white",ec=GR,lw=0.8))
    fig.tight_layout(); fig.savefig("graphical_abstract.png" if GA else "fig_summary.png",dpi=400,bbox_inches="tight")

else:
    CM = 1/2.54; plt.rcParams.update({"font.size":7})
    fig,ax=plt.subplots(figsize=(13*CM,5*CM)); fig.subplots_adjust(left=0.105,right=0.985,bottom=0.17,top=0.97)
    st={"Standard PPO":dict(c=BL,m="o",s=11),"Masked PPO":dict(c=LB,m="s",s=10),"DQN":dict(c=PU,m="^",s=14),
        "Rule":dict(c=INK,m="P",s=20),"Imitation only":dict(c=GY,m="o",s=13,hollow=True),"Conservative":dict(c=GR,m="D",s=11)}
    for k,(x,y) in pts.items():
        s=st[k]; x=np.asarray(x,float); y=np.asarray(y,float); clip=y>YMAX
        ax.scatter(x[~clip],y[~clip],s=s["s"],marker=s["m"],facecolors="white" if s.get("hollow") else s["c"],edgecolors=s["c"],linewidths=0.8 if s.get("hollow") else 0.4,zorder=3)
        for xx,yy in zip(x[clip],y[clip]):
            ax.scatter([xx],[YMAX*0.985],s=s["s"],marker=s["m"],color=s["c"],zorder=3,clip_on=False)
            ax.annotate(f"{yy:.1f}×",(xx,YMAX*0.985),xytext=(3.5,-1.5),textcoords="offset points",fontsize=7,color=s["c"],va="center")
    ax.scatter([12.94],[1.0],marker="*",s=70,color=RED,edgecolor="white",linewidth=0.4,zorder=5)
    ax.set_yscale("log"); ax.set_ylim(0.87,YMAX); ax.set_xlim(11.0,37.5)
    ax.set_yticks([1,1.1,1.25,1.5,2,3]); ax.set_yticklabels(["1.0","1.1","1.25","1.5","2","3"]); ax.minorticks_off()
    ax.tick_params(labelsize=7,length=2.5,pad=1.5)
    ax.set_xlabel("Mean committed units",fontsize=7,labelpad=1); ax.set_ylabel("Penalised cost / MILP optimum",fontsize=7,labelpad=2); ax.grid(color="#eee",lw=0.5)
    T=dict(fontsize=7)
    ax.text(25.8,2.95,"Trained from scratch: about twice the\noptimal fleet, 1.5–8× the optimal cost",ha="right",va="center",color=BL,**T)
    ax.text(25.8,2.3,"Cause: spares insure against own exploration.\nInjected noise enlarges the fleet.",ha="right",va="center",color=BL,**T)
    leg=[Line2D([],[],ls="",marker="o",color=BL,ms=3.2,label="PPO"),Line2D([],[],ls="",marker="s",color=LB,ms=3.2,label="Masked PPO"),Line2D([],[],ls="",marker="^",color=PU,ms=3.6,label="DQN")]
    ax.legend(handles=leg,loc="upper right",bbox_to_anchor=(1.0,0.88),fontsize=7,frameon=False,ncol=1,handletextpad=0.1,labelspacing=0.25,borderaxespad=0.2)
    ax.text(13.4,0.985,"MILP optimum",color=RED,ha="left",va="top",fontsize=7)
    ax.annotate("Merit-order rule (within 10–24%)",(12.71,1.243),xytext=(11.3,1.40),color=INK,ha="left",va="center",arrowprops=dict(arrowstyle="-",color=INK,lw=0.5),**T)
    ax.annotate("Imitation + conservative\nfine-tuning (within 5–14%)",(16.6,1.12),xytext=(17.0,1.11),color=GR,ha="left",va="center",arrowprops=dict(arrowstyle="-",color=GR,lw=0.5),**T)
    ax.annotate("Imitation only: large shortfalls",(12.9,3.53),xytext=(13.9,3.5),color=GY,ha="left",va="center",arrowprops=dict(arrowstyle="-",color=GY,lw=0.5),**T)
    ax.text(0.985,0.035,"Fine-tuned policy as a MILP guide:\n3.8–8.5× faster solves within 0.10–0.25%",transform=ax.transAxes,ha="right",va="bottom",fontsize=7,color=GR,
            bbox=dict(boxstyle="round,pad=0.3",fc="white",ec=GR,lw=0.6))
    fig.savefig("graphical_abstract.png",dpi=600); fig.savefig("graphical_abstract.pdf")
