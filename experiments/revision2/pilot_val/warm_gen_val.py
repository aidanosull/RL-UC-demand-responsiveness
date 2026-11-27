"""Warm-start pilot, step 1: greedy commitments + commitment probabilities of learned policies on test instances."""
import sys, os, pickle, glob; sys.path.insert(0, "scripts"); exec(open("scripts/_uc_core.py").read())
test_episodes = valid_episodes   # revision: pilot repeated on the 25 validation instances
import torch; torch.set_num_threads(1)
from stageA_common import unit_masks, patch_fast_bernoulli; patch_fast_bernoulli()
from sb3_contrib import MaskablePPO
e = UCOnlyEnvV3(test_episodes, spill_penalty=3000, random_reset=False, obs_window=72)
def vsel(D, c, sd):
    g = pd.read_csv(f"budget_runs/{D}/{c}_v3_sp3000_seed{sd}_curve.csv"); r = g.loc[g.val_ORpen_median.idxmin()]; return f"budget_runs/{D}/ppo_{c}_v3_sp3000_seed{sd}_{int(r.timesteps)}"
POL = {"ppo": "budget_runs/stageD/ppo_M_milp_la_v3_sp3000_seed42_1000000", "bc": "budget_runs/stageD/bc_milp_std",
       "ppo42": vsel("stageD", "M_milp_la", 42), "ppo43": vsel("stageD", "M_milp_la", 43), "ppo44": vsel("stageD", "M_milp_la", 44),
       "bc0": "budget_runs/stageD/bc_milp_std", "bc1": "budget_runs/stageD/bc_milp_std_s1", "bc2": "budget_runs/stageD/bc_milp_std_s2",
       "scratch42": vsel("stageA", "A0_mask", 42), "ppo_scratch": sorted(glob.glob("budget_runs/stageA/ppo_A0_mask_v3_sp3000_seed42_*.zip"))[-1][:-4]}
INST = [int(x) for x in os.environ.get("INST", ",".join(map(str, range(25)))).split(",")]
for name in sys.argv[1].split(","):
    p = POL[name]; model = MaskablePPO.load(p + ".zip", device="cpu"); npk = p + "_obsnorm.pkl"; rms = pickle.load(open(npk, "rb")) if os.path.exists(npk) else None
    out = {}
    for i in INST:
        P = []
        def pol(o):
            x = np.asarray(o, np.float32)
            if rms is not None: x = np.clip((x - rms["mean"]) / np.sqrt(rms["var"] + rms["eps"]), -rms["clip"], rms["clip"]).astype(np.float32)
            mk = unit_masks(e)
            with torch.no_grad(): pon = model.policy.get_distribution(torch.as_tensor(x)[None], action_masks=mk[None])._dist.probs[0, :, 1].numpy()
            P.append(pon.copy()); return (pon > 0.5).astype(int)
        tr = apply_ed_to_uc(e, pol, dispatch_lookahead, test_episodes, i)
        on = np.array(list(tr["on"])).T; out[f"u_{i}"] = on; out[f"p_{i}"] = np.array(P[-72:]).T
        pass
    print(name, os.environ.get("SUFFIX"), "done", flush=True)
    np.savez(f"experiments/revision2/pilot_val/pol_{name}" + os.environ.get("SUFFIX", "") + ".npz", **out)
