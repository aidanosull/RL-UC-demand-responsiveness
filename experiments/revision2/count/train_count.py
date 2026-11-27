"""Revision 3 (R1.1, R2.2): fleet-size action representation. The policy chooses how many units to commit (Discrete(n+1));
units are added in merit order (full-load average cost) after the env's forced-on units, skipping locked-off units.
Everything else (observation, reward, dispatch, PPO settings, checkpoint selection) as train_rev2.py.
Revision copy of scripts/train_stageA.py (unchanged except: NOISE_EPS injected-noise wrapper, CKPT_LIST, TAG_SUFFIX,
per-checkpoint own-noise measurement; noise RNG saved/restored on resume).
Stage A: MaskablePPO (+ optional VecNormalize, bigger net, parallel envs). Chunked save/resume.
usage: python scripts/train_stageA.py CONFIG ENVCFG SEED TOTAL OUTDIR [BUDGET_S]   ENVCFG e.g. v3_sp3000"""
import sys, os, time, pickle, resource, random
import torch; torch.set_num_threads(1)
exec(open("scripts/_uc_core.py").read())
if os.environ.get("OBS_PREV") == "1": exec(open("experiments/revision2/obs_prev/v3p.py").read()); UCOnlyEnvV3 = UCOnlyEnvV3P   # revision 2: previous dispatch in the observation
sys.path.insert(0, "scripts")
from stageA_common import make_wrappers, cfg, unit_masks, load_policy, patch_fast_bernoulli
patch_fast_bernoulli()
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
MaskedUC0 = make_wrappers(UCOnlyEnv, UCOnlyEnvV3)
NOISE = float(os.environ.get("NOISE_EPS", "0"))
class MaskedUC(MaskedUC0):
    """Injected exploration noise, treated as part of the environment: each free unit's (policy-sampled) decision is flipped
    with prob. NOISE before execution; the rollout buffer keeps the sampled action. Separate RNG, so NOISE=0 is bit-identical."""
    def __init__(self, episodes, ver, sp, seed):
        super().__init__(episodes, ver, sp, seed); self.nrng = np.random.default_rng(7_000_003 + seed); self.nflip = 0; self.nfree = 0
    def step(self, a):
        if NOISE > 0:
            a = np.asarray(a).astype(int).copy(); free = unit_masks(self.base).reshape(-1, 2).all(1)
            f = (self.nrng.random(self.base.n_gen) < NOISE) & free; a[f] = 1 - a[f]; self.nflip += int(f.sum()); self.nfree += int(free.sum())
        return self.base.step(a)

import gymnasium as gym

def count_mask(base):
    forced = base._legalise(np.zeros(base.n_gen, int)) == 1; blocked = base._legalise(np.ones(base.n_gen, int)) == 0
    nf = int(forced.sum()); na = int((~forced & ~blocked).sum()); m = np.zeros(base.n_gen + 1, bool); m[nf:nf + na + 1] = True; return m
def count_to_units(base, k):
    forced = base._legalise(np.zeros(base.n_gen, int)) == 1; blocked = base._legalise(np.ones(base.n_gen, int)) == 0
    a = forced.astype(int).copy()
    order = np.argsort([c[-1] / max(m[-1], 1e-9) for m, c in zip(base.cost_curve_mw, base.cost_curve_usd)], kind="stable")
    for u in order:
        if a.sum() >= k: break
        if not blocked[u] and a[u] == 0: a[u] = 1
    return a
class MaskedUC(MaskedUC):
    def __init__(self, episodes, ver, sp, seed):
        super().__init__(episodes, ver, sp, seed); self.action_space = gym.spaces.Discrete(self.base.n_gen + 1)
    def step(self, k): return self.base.step(count_to_units(self.base, int(np.asarray(k).ravel()[0])))
    def action_masks(self): return count_mask(self.base)
def load_policy(model_path, norm_path, env_obj):
    m_ = MaskablePPO.load(model_path, device="cpu")
    def pol(o):
        k = int(np.asarray(m_.predict(np.asarray(o, np.float32), action_masks=count_mask(env_obj), deterministic=True)[0]).ravel()[0])
        return count_to_units(env_obj, k)
    return pol

cname, envcfg, seed, total, outdir = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
budget_s = float(sys.argv[6]) if len(sys.argv) > 6 else 1e9
C = cfg(cname); import json; C.update(json.loads(os.environ.get("CFG_OVERRIDE", "{}")));  ver, sp = envcfg.split("_sp"); sp = int(sp); outdir.mkdir(parents=True, exist_ok=True)
tag = f"{cname}{os.environ.get('TAG_SUFFIX', '')}_{envcfg}_seed{seed}"; nE = C["n_envs"]
BLOCK = nE * int(os.environ.get("BLOCK_PER_ENV", "2304"))   # revision: smaller blocks (multiple of 72 and n_steps) = finer pause points, same training                                    # per-env steps multiple of 256 (rollout) and 72 (episode)
CK = int(os.environ.get("CKPT_EVERY", "50000")); CKPTS = sorted(set([108032] + list(range(CK, total + 1, CK))))
CKPTS = [int(x) for x in os.environ["CKPT_LIST"].split(",")] if os.environ.get("CKPT_LIST") else CKPTS
state_zip, state_pkl, norm_pkl = outdir / f"state_{tag}.zip", outdir / f"state_{tag}.pkl", outdir / f"state_{tag}_vecnorm.pkl"
log_csv = outdir / f"{tag}_curve.csv"

def mk(i): return lambda: Monitor(MaskedUC(train_episodes, ver, sp, seed + 1000 * i))
venv = DummyVecEnv([mk(i) for i in range(nE)])
bases = [e.env.base for e in venv.envs]; wraps = [e.env for e in venv.envs]
if C["norm"]:
    venv = VecNormalize.load(str(norm_pkl), venv) if norm_pkl.exists() else VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=C["gamma"])
lr = (lambda f: C["lr"] * f) if C["lr_decay"] else C["lr"]
kw = dict(n_steps=C["n_steps"], batch_size=C["batch_size"], gamma=C["gamma"], gae_lambda=0.95, learning_rate=lr,
          ent_coef=C["ent_coef"], clip_range=C["clip"], n_epochs=C["n_epochs"], verbose=0, device="cpu",
          policy_kwargs=dict(net_arch=dict(pi=C["net"], vf=C["net"])))
T0 = time.time()
if state_zip.exists():
    model = MaskablePPO.load(str(state_zip), env=venv, device="cpu", custom_objects={"learning_rate": lr, "lr_schedule": (lambda f: lr(f)) if callable(lr) else (lambda f: lr)})
    st = pickle.load(open(state_pkl, "rb"))
    obs = []
    for e, b, ep, rs in zip(venv.envs if not C["norm"] else venv.venv.envs, bases, st["ep_idx"], st["env_rng"]):
        o, _ = e.reset(options={"episode_index": ep}); b.rng.bit_generator.state = rs; obs.append(o)
    obs = np.stack(obs).astype(np.float32)
    if C["norm"]: venv.old_obs = obs; obs = venv.normalize_obs(obs)
    model._last_obs = obs; model._last_episode_starts = np.ones(nE, bool)
    torch.set_rng_state(st["torch_rng"]); np.random.set_state(st["np_global"]); random.setstate(st["py_random"])
    for w_, ns in zip(wraps, st.get("noise_rng", [])): w_.nrng.bit_generator.state = ns[0]; w_.nflip, w_.nfree = ns[1], ns[2]
    print(f"[{tag}] resumed at {model.num_timesteps}", flush=True)
elif os.environ.get("INIT_MODEL"):
    clipv = C["clip"]
    model = MaskablePPO.load(os.environ["INIT_MODEL"], env=venv, device="cpu",
                             custom_objects={"learning_rate": lr, "lr_schedule": (lambda f: lr(f)) if callable(lr) else (lambda f: lr),
                                             "clip_range": (lambda f: clipv), "ent_coef": C["ent_coef"], "n_steps": C["n_steps"], "batch_size": C["batch_size"], **({"gamma": C["gamma"]} if "gamma" in json.loads(os.environ.get("CFG_OVERRIDE", "{}")) else {})})
    model.set_random_seed(seed)
    print(f"[{tag}] init from {os.environ['INIT_MODEL']} | {C}", flush=True)
else:
    model = MaskablePPO("MlpPolicy", venv, seed=seed, **kw)
    print(f"[{tag}] fresh start {C}", flush=True)

def mk_eval(eps):
    return UCOnlyEnvV3(eps, spill_penalty=sp, random_reset=False, obs_window=72) if ver == "v3" else \
           UCOnlyEnv(eps, spill_penalty=sp, random_reset=False, state_version="v2", obs_window=72)
val_env, test_env_ = mk_eval(valid_episodes), mk_eval(test_episodes)
def bench_cost(ep, ref):
    g2i = {g: i for i, g in enumerate(ref.generator_names)}; oj = ep["output_json"]; b = 0.0
    bt = pd.DataFrame(oj["Thermal production (MW)"]); bo = pd.DataFrame(oj["Is on"]); gc = [c for c in bt.columns if c.lower() != "hour"]
    bd, bn = bt[gc].to_numpy(float), bo[gc].to_numpy(float)
    for t in range(len(bd)):
        for j, col in enumerate(gc):
            if col in g2i:
                i = g2i[col]
                if bd[t, j] > 1e-9: b += float(np.interp(bd[t, j], np.asarray(ref.cost_curve_mw[i], float), np.asarray(ref.cost_curve_usd[i], float)))
                if t > 0 and bn[t, j] > 0.5 and bn[t-1, j] < 0.5: b += ref.startup_cost_arr[i]
    return b
BV = [bench_cost(e, val_env) for e in valid_episodes]; BT = [bench_cost(e, test_env_) for e in test_episodes]

def evaluate(pol, env_obj, eps, bench):
    R = {k: [] for k in ["rho", "on", "OR", "ORpen", "ful", "uns", "spl", "ovr"]}
    for i in range(len(eps)):
        tr = apply_ed_to_uc(env_obj, pol, {'econ': dispatch_economic, 'lookahead': dispatch_lookahead}.get(os.environ.get('EVAL_ED'), dispatch_proportional), eps, i)
        n_on = np.array([o.sum() for o in tr["on"]], float); nd = tr["net_demand"].to_numpy(float)
        if n_on.std() > 1e-9 and nd.std() > 1e-9: R["rho"].append(np.corrcoef(n_on, nd)[0, 1])
        R["on"].append(n_on.mean()); R["OR"].append((tr["fuel_cost"].sum() + tr["startup_cost"].sum()) / bench[i])
        R["ORpen"].append(tr["cost"].sum() / bench[i]); dem = np.maximum(0, nd).sum(); u = tr["unserved"].sum()
        R["ful"].append(max(0, 1 - u / max(dem, 1e-6)) * 100); R["uns"].append(u); R["spl"].append(tr["spill"].sum())
    return {"rho": np.nanmean(R["rho"]) if R["rho"] else np.nan, "mean_online": np.mean(R["on"]), "OR_median": np.median(R["OR"]),
            "ORpen_median": np.median(R["ORpen"]), "fulfilment_pct": np.mean(R["ful"]), "unserved_MWh": np.mean(R["uns"]), "spill_MWh": np.mean(R["spl"])}

def own_noise(path, env_obj, n_inst=20):
    m_ = MaskablePPO.load(path, device="cpu"); E = []; TOT = []
    for i in range(n_inst):
        o = _reset(env_obj, i); done = False
        while not done:
            mk = unit_masks(env_obj)
            with torch.no_grad(): pon = m_.policy.get_distribution(torch.as_tensor(np.asarray(o, np.float32))[None], action_masks=mk[None])._dist.probs[0, :, 1].numpy()
            free = mk.reshape(-1, 2).all(1); own = np.minimum(pon, 1 - pon)[free]
            E.append(own.mean() if free.any() else 0.0); TOT.append((own * (1 - NOISE) + (1 - own) * NOISE).mean() if free.any() else 0.0)
            o, r, done, inf = _step(env_obj, (pon > 0.5).astype(int))
    return float(np.mean(E)), float(np.mean(TOT))
noise_env = None
def save_norm(path):
    if C["norm"]: pickle.dump({"mean": venv.obs_rms.mean, "var": venv.obs_rms.var, "eps": venv.epsilon, "clip": venv.clip_obs}, open(path, "wb"))

class CB(BaseCallback):
    def _on_step(self):
        for c in CKPTS:
            if self.num_timesteps - nE < c <= self.num_timesteps:
                p = outdir / f"ppo_{tag}_{c}"; self.model.save(p); np_ = str(p) + "_obsnorm.pkl"; save_norm(np_)
                te = time.time()
                rv = evaluate(load_policy(str(p) + ".zip", np_, val_env), val_env, valid_episodes, BV)
                rt = evaluate(load_policy(str(p) + ".zip", np_, test_env_), test_env_, test_episodes, BT)
                row = {"config": cname, "env": envcfg, "seed": seed, "timesteps": c}
                row.update({f"val_{k}": v for k, v in rv.items()}); row.update({f"test_{k}": v for k, v in rt.items()})
                if noise_env is not None: row["own_noise"], row["total_noise"] = own_noise(str(p) + ".zip", noise_env)
                row["noise_eps"] = NOISE; row["flip_rate_free"] = sum(w_.nflip for w_ in wraps) / max(1, sum(w_.nfree for w_ in wraps))
                row["eval_s"] = round(time.time() - te)
                pd.DataFrame([row]).to_csv(log_csv, mode="a", header=not log_csv.exists(), index=False)
                print(f"[{tag}] {c} | val ORpen {rv['ORpen_median']:.3f} | test OR {rt['OR_median']:.3f} ful {rt['fulfilment_pct']:.2f} on {rt['mean_online']:.1f} rho {rt['rho']:.2f}", flush=True)
        return True

cb = CB(); first = model.num_timesteps == 0; ran = False
while model.num_timesteps < total and (not ran or time.time() - T0 < budget_s):
    model.learn(total_timesteps=min(BLOCK, total - model.num_timesteps), reset_num_timesteps=first, callback=cb); first = False; ran = True
model.save(str(state_zip))
if C["norm"]: venv.save(str(norm_pkl))
pickle.dump({"env_rng": [b.rng.bit_generator.state for b in bases], "ep_idx": [b.ep_idx for b in bases], "torch_rng": torch.get_rng_state(),
             "np_global": np.random.get_state(), "py_random": random.getstate(),
             "noise_rng": [(w_.nrng.bit_generator.state, w_.nflip, w_.nfree) for w_ in wraps]}, open(state_pkl, "wb"))
print(f"[{tag}] {'DONE' if model.num_timesteps >= total else 'PAUSED'} at {model.num_timesteps} after {time.time()-T0:.0f}s", flush=True)
