"""Validation (25 instances, look-ahead dispatch) and own-noise (20 test instances, greedy trajectory) for listed checkpoints,
with the same functions as the training-time checkpoint evaluation. usage: python val_eval.py SPECS.csv OUT.csv PART NPARTS [noise|val|both]"""
import sys, os, time; sys.path.insert(0, "scripts"); exec(open("scripts/_uc_core.py").read())
import torch; torch.set_num_threads(1)
from stageA_common import load_policy, unit_masks, patch_fast_bernoulli; patch_fast_bernoulli()
from sb3_contrib import MaskablePPO
specs, out, part, nparts = pd.read_csv(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); what = sys.argv[5] if len(sys.argv) > 5 else "both"
out = out.with_name(out.stem + f"_p{part}.csv"); DONE = set(pd.read_csv(out).policy) if out.exists() else set(); T0 = time.time(); BUD = float(os.environ.get("BUDGET", "1e9"))
mk = lambda eps: UCOnlyEnvV3(eps, spill_penalty=3000, random_reset=False, obs_window=72)
ve, te = mk(valid_episodes), mk(test_episodes)
def bench(ep, ref):
    g2i = {g: i for i, g in enumerate(ref.generator_names)}; oj = ep["output_json"]; b = 0.0
    bt = pd.DataFrame(oj["Thermal production (MW)"]); bo = pd.DataFrame(oj["Is on"]); gc = [c for c in bt.columns if c.lower() != "hour"]; bd, bn = bt[gc].to_numpy(float), bo[gc].to_numpy(float)
    for t in range(len(bd)):
        for j, col in enumerate(gc):
            if col in g2i:
                i = g2i[col]
                if bd[t, j] > 1e-9: b += float(np.interp(bd[t, j], np.asarray(ref.cost_curve_mw[i], float), np.asarray(ref.cost_curve_usd[i], float)))
                if t > 0 and bn[t, j] > 0.5 and bn[t-1, j] < 0.5: b += ref.startup_cost_arr[i]
    return b
BV = [bench(e, ve) for e in valid_episodes]
for k, sp in specs.iterrows():
    if k % nparts != part or sp.policy in DONE: continue
    if time.time() - T0 > BUD: break
    row = dict(policy=sp.policy, path=sp.path)
    if what in ("val", "both"):
        pol = load_policy(sp.path + ".zip", sp.path + "_obsnorm.pkl", ve); orp, on = [], []
        for i in range(len(valid_episodes)):
            tr = apply_ed_to_uc(ve, pol, dispatch_lookahead, valid_episodes, i); orp.append(tr["cost"].sum() / BV[i]); on.append(np.mean([a.sum() for a in tr["on"]]))
        row.update(val_ORpen_median_la=float(np.median(orp)), val_mean_online_la=float(np.mean(on)))
    if what in ("noise", "both"):
        m_ = MaskablePPO.load(sp.path + ".zip", device="cpu"); E = []
        for i in range(20):
            o = _reset(te, i); done = False
            while not done:
                mk_ = unit_masks(te)
                with torch.no_grad(): pon = m_.policy.get_distribution(torch.as_tensor(np.asarray(o, np.float32))[None], action_masks=mk_[None])._dist.probs[0, :, 1].numpy()
                free = mk_.reshape(-1, 2).all(1); E.append(np.minimum(pon, 1 - pon)[free].mean() if free.any() else 0.0)
                o, r, done, inf = _step(te, (pon > 0.5).astype(int))
        row["own_noise"] = float(np.mean(E))
    pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False); print(row, flush=True)
