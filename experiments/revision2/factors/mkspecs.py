import pandas as pd, glob
from pathlib import Path
rows = []
for f in sorted(glob.glob("experiments/revision2/factors/runs/*_curve.csv")):
    tag = Path(f).name[:-10]
    if "DONE" not in (Path(f).parent / (tag + ".log")).read_text(): continue
    g = pd.read_csv(f).drop_duplicates("timesteps", keep="last"); v = g.loc[g.val_ORpen_median.idxmin()]; l = g.loc[g.timesteps.idxmax()]
    for lab, r in [("final", l), ("val", v)]: rows.append(dict(policy=f"{tag} {lab}@{int(r.timesteps)//1000}k", family=tag.split("_v3")[0], path=f"experiments/revision2/factors/runs/ppo_{tag}_{int(r.timesteps)}"))
pd.DataFrame(rows).drop_duplicates("path").to_csv("experiments/revision2/factors/specs.csv", index=False); print(len(rows))
