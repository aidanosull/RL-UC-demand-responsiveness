"""Revision 3 (R5.3, distribution of noise across generators): as behav_noise.py, plus the capacity the noise is expected to
switch off (greedy-on free units executed off) and on per hour, in MW and as a share of net demand; and the same for the
noisy merit-order rule at a given per-unit flip rate (RULE rows).
R5-3: exploration noise measured on the states the behaviour policy visits during training (stochastic actions,
plus injected flips where the run had them), on 20 training instances, with greedy and executed fleets.
q = mean over free units of min(p, 1-p); q_eff = eps + (1 - 2 eps) q (probability the executed decision differs from the greedy one).
usage: FUEL_MODE=... python behav_noise.py SPECS.csv OUT.csv     SPECS columns: name, path, eps"""
import sys, os, time, pickle; sys.path.insert(0, "scripts"); exec(open("scripts/_uc_core.py").read())
import torch; torch.set_num_threads(1)
from stageA_common import unit_masks, patch_fast_bernoulli; patch_fast_bernoulli()
from sb3_contrib import MaskablePPO
specs, out = pd.read_csv(sys.argv[1]), Path(sys.argv[2]); done = set(pd.read_csv(out).name) if out.exists() else set()
e = UCOnlyEnvV3(train_episodes, spill_penalty=3000, random_reset=False, obs_window=72); T0 = time.time(); N = int(os.environ.get("N_INST", "20"))
FLc = np.array([c[-1] / max(m_[-1], 1e-9) for m_, c in zip(e.cost_curve_mw, e.cost_curve_usd)]); ORDER = np.argsort(FLc, kind="stable")
def rule_row(eps, m):
    rng = np.random.default_rng(321); EF, RM, RS = [], [], []
    for i in range(N):
        _reset(e, i); done_ = False
        while not done_:
            req_ = max(0.0, float(e.net_demand[e.t])); keep = e._legalise(np.zeros(e.n_gen, int)); bl = e._legalise(np.ones(e.n_gen, int)) == 0; cap = float(e.pmax[keep == 1].sum())
            for k in ORDER:
                if cap >= m * req_: break
                if keep[k] == 0 and not bl[k]: keep[k] = 1; cap += e.pmax[k]
            free = unit_masks(e).reshape(-1, 2).all(1); rm_ = float(eps * e.pmax[free & (keep == 1)].sum()); RM.append(rm_); RS.append(rm_ / max(1.0, req_))
            a = keep.copy(); f = (rng.random(e.n_gen) < eps) & free; a[f] = 1 - a[f]
            o, r, done_, inf = _step(e, a); EF.append(inf["n_online"])
    return dict(name=f"RULE m={m:g} eps={eps:g}", eps=eps, q_behaviour=0.0, q_eff_behaviour=eps, executed_fleet=np.mean(EF), mw_off_per_h=np.mean(RM), off_share_of_net_demand=np.mean(RS))
done |= set(pd.read_csv(out.with_name("capnoise_rule.csv")).name) if out.with_name("capnoise_rule.csv").exists() else set()
for eps, m in [(0.024, 1.2), (0.047, 1.2), (0.079, 1.3), (0.134, 1.5), (0.243, 1.75), (0.29, 1.75)]:
    nm = f"RULE m={m:g} eps={eps:g}"
    if nm in done or time.time() - T0 > float(os.environ.get("BUDGET", "1e9")): continue
    row = rule_row(eps, m); ro = out.with_name("capnoise_rule.csv"); pd.DataFrame([row]).to_csv(ro, mode="a", header=not ro.exists(), index=False); print(row, flush=True); done.add(nm)
for _, sp in specs.iterrows():
    if sp["name"] in done: continue
    if time.time() - T0 > float(os.environ.get("BUDGET", "1e9")): break
    m = MaskablePPO.load(sp.path + ".zip", device="cpu"); npk = sp.path + "_obsnorm.pkl"; rms = pickle.load(open(npk, "rb")) if os.path.exists(npk) else None
    rng = np.random.default_rng(123); torch.manual_seed(123); eps = float(sp.eps); Q, QE, GF, EF, SF, RM, AD, RS = [], [], [], [], [], [], [], []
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
            pe = np.where(free, eps + (1 - 2 * eps) * pon, (pon > 0.5).astype(float)); g = pon > 0.5
            rm_ = float(((1 - pe) * e.pmax)[free & g].sum()); RM.append(rm_); AD.append(float((pe * e.pmax)[free & ~g].sum())); RS.append(rm_ / max(1.0, float(e.net_demand[e.t])))
            o, r, done_, inf = _step(e, a); EF.append(inf["n_online"])
    row = dict(name=sp["name"], eps=eps, q_behaviour=np.mean(Q), q_eff_behaviour=np.mean(QE), greedy_fleet_on_behaviour_states=np.mean(GF), sampled_fleet=np.mean(SF), executed_fleet=np.mean(EF), mw_off_per_h=np.mean(RM), mw_on_per_h=np.mean(AD), off_share_of_net_demand=np.mean(RS))
    pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False); print(row, flush=True)
