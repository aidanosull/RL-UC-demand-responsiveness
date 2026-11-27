"""R5-3: exploration noise measured on the states the behaviour policy visits during training (stochastic actions,
plus injected flips where the run had them), on 20 training instances, with greedy and executed fleets.
q = mean over free units of min(p, 1-p); q_eff = eps + (1 - 2 eps) q (probability the executed decision differs from the greedy one).
usage: FUEL_MODE=... python behav_noise.py SPECS.csv OUT.csv     SPECS columns: name, path, eps"""
import sys, os, time, pickle; sys.path.insert(0, "scripts"); exec(open("scripts/_uc_core.py").read())
import torch; torch.set_num_threads(1)
from stageA_common import unit_masks, patch_fast_bernoulli; patch_fast_bernoulli()
from sb3_contrib import MaskablePPO
specs, out = pd.read_csv(sys.argv[1]), Path(sys.argv[2]); done = set(pd.read_csv(out).name) if out.exists() else set()
e = UCOnlyEnvV3(train_episodes, spill_penalty=3000, random_reset=False, obs_window=72); T0 = time.time(); N = int(os.environ.get("N_INST", "20"))
for _, sp in specs.iterrows():
    if sp["name"] in done: continue
    if time.time() - T0 > float(os.environ.get("BUDGET", "1e9")): break
    m = MaskablePPO.load(sp.path + ".zip", device="cpu"); npk = sp.path + "_obsnorm.pkl"; rms = pickle.load(open(npk, "rb")) if os.path.exists(npk) else None
    rng = np.random.default_rng(123); torch.manual_seed(123); eps = float(sp.eps); Q, QE, GF, EF, SF = [], [], [], [], []
    for i in range(N):
        o = _reset(e, i); done_ = False
        while not done_:
            x = np.asarray(o, np.float32)
            if rms is not None: x = np.clip((x - rms["mean"]) / np.sqrt(rms["var"] + rms["eps"]), -rms["clip"], rms["clip"]).astype(np.float32)
            mk = unit_masks(e)
            with torch.no_grad(): pon = m.policy.get_distribution(torch.as_tensor(x)[None], action_masks=mk[None])._dist.probs[0, :, 1].numpy()
            free = mk.reshape(-1, 2).all(1); q = np.minimum(pon, 1 - pon)
            a = (rng.random(e.n_gen) < pon).astype(int); sampled = a.sum()
            if eps > 0: f = (rng.random(e.n_gen) < eps) & free; a[f] = 1 - a[f]
            Q.append(q[free].mean() if free.any() else 0.0); QE.append((eps + (1 - 2 * eps) * q[free]).mean() if free.any() else 0.0)
            GF.append(int((pon > 0.5).sum())); SF.append(int(sampled))
            o, r, done_, inf = _step(e, a); EF.append(inf["n_online"])
    row = dict(name=sp["name"], eps=eps, q_behaviour=np.mean(Q), q_eff_behaviour=np.mean(QE), greedy_fleet_on_behaviour_states=np.mean(GF), sampled_fleet=np.mean(SF), executed_fleet=np.mean(EF))
    pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False); print(row, flush=True)
