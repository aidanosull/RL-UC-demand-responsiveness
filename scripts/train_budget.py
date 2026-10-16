"""Longer-budget PPO retraining (mirrors notebook 03 settings exactly; only total_timesteps changes).
Usage: python scripts/train_budget.py CONFIG SEED TOTAL_TS CKPT_EVERY OUTDIR"""
import sys, time, os, resource
import torch
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))
exec(open(os.path.join(os.path.dirname(__file__), "_uc_core.py")).read())
from stable_baselines3 import PPO as SB3_PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

class UCGymWrapper(gym.Env):
    metadata = {"render_modes": []}
    def __init__(self, episodes, seed=42, state_version="v2", obs_window=72, spill_penalty=1000):
        super().__init__()
        self.base = UCOnlyEnv(episodes, spill_penalty=spill_penalty, reward_scale=1e5, random_reset=True,
                              seed=seed, lookahead=8, state_version=state_version, obs_window=obs_window)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(self.base.obs_dim,), dtype=np.float32)
        self.action_space = spaces.MultiBinary(self.base.n_gen)
    def reset(self, *, seed=None, options=None):
        if seed: super().reset(seed=seed)
        return self.base.reset(options=options)
    def step(self, action): return self.base.step(action)

class UCGymWrapperV3(gym.Env):
    metadata = {"render_modes": []}
    def __init__(self, episodes, seed=42, obs_window=72, spill_penalty=1000):
        super().__init__()
        self.base = UCOnlyEnvV3(episodes, spill_penalty=spill_penalty, reward_scale=1e5, random_reset=True,
                                seed=seed, lookahead=8, obs_window=obs_window)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(self.base.obs_dim,), dtype=np.float32)
        self.action_space = spaces.MultiBinary(self.base.n_gen)
    def reset(self, *, seed=None, options=None):
        if seed: super().reset(seed=seed)
        return self.base.reset(options=options)
    def step(self, action): return self.base.step(action)

import pickle
cfg_name, seed, total_ts, outdir = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
budget_s = float(sys.argv[5]) if len(sys.argv) > 5 else 1e9
CKPTS = sorted(set([108032] + [int(x) for x in os.environ.get("CKPTS", "").split(",") if x] +
                   list(range(int(os.environ.get("CKPT_EVERY", "50000")), total_ts + 1, int(os.environ.get("CKPT_EVERY", "50000"))))))  # 108,032 = paper budget
CKPTS = [c for c in CKPTS if c <= total_ts]
BLOCK = 9216  # = 36 rollouts of 256 = 128 episodes of 72 h, so chunk boundaries fall on episode ends
outdir.mkdir(parents=True, exist_ok=True)
ver, sp = cfg_name.split("_sp"); sp = int(sp)
PPO_KW = dict(n_steps=256, batch_size=64, gamma=0.99, gae_lambda=0.95, learning_rate=3e-4,
              ent_coef=0.01, clip_range=0.2, n_epochs=10, verbose=0, device="cpu")

def make_train():
    if ver == "v3": return UCGymWrapperV3(train_episodes, seed=seed, obs_window=72, spill_penalty=sp)
    return UCGymWrapper(train_episodes, seed=seed, state_version="v2", obs_window=72, spill_penalty=sp)
def make_eval():
    if ver == "v3": return UCOnlyEnvV3(test_episodes, spill_penalty=sp, random_reset=False, obs_window=72)
    return UCOnlyEnv(test_episodes, spill_penalty=sp, random_reset=False, state_version="v2", obs_window=72)

def benchmark_cost_for_episode(ep, ref):
    # identical to notebooks 02/03: benchmark thermal fuel (cost-curve interpolation) + start-ups for t > 0
    gen_to_idx = {g: i for i, g in enumerate(ref.generator_names)}
    oj = ep.get("output_json"); bench = 0.0
    if oj:
        bt = pd.DataFrame(oj.get("Thermal production (MW)", {})); bo = pd.DataFrame(oj.get("Is on", {}))
        gc = [c for c in bt.columns if c.lower() != "hour"]
        if gc:
            bdisp = bt[gc].to_numpy(float); bon = bo[gc].to_numpy(float)
            for t in range(len(bdisp)):
                for j, col in enumerate(gc):
                    if col in gen_to_idx:
                        idx = gen_to_idx[col]; mw = bdisp[t, j]
                        if mw > 1e-9:
                            bench += float(np.interp(mw, np.asarray(ref.cost_curve_mw[idx], float),
                                                     np.asarray(ref.cost_curve_usd[idx], float)))
                        if t > 0 and bon[t, j] > 0.5 and bon[t-1, j] < 0.5:
                            bench += ref.startup_cost_arr[idx]
    return bench

def evaluate(model, env_obj, episodes, bench):
    """Proportional-ED evaluation as in notebook 03 (Table 3/4 basis), plus a penalised O.R. =
    (fuel + start-up + VoLL*unserved + 500*spill) / benchmark, used only for checkpoint selection on validation."""
    pol = lambda o: np.asarray(model.predict(o, deterministic=True)[0]).ravel()
    R = {k: [] for k in ["rho", "amp", "online", "OR", "ORpen", "fulfil", "uns", "spl"]}
    for i in range(len(episodes)):
        tr = apply_ed_to_uc(env_obj, pol, dispatch_proportional, episodes, i)
        n_on = np.array([o.sum() for o in tr["on"]], float); nd = tr["net_demand"].to_numpy(float)
        if n_on.std() > 1e-9 and nd.std() > 1e-9: R["rho"].append(np.corrcoef(n_on, nd)[0, 1])
        R["amp"].append(n_on.std()); R["online"].append(n_on.mean())
        R["OR"].append((tr["fuel_cost"].sum() + tr["startup_cost"].sum()) / bench[i])
        R["ORpen"].append(tr["cost"].sum() / bench[i])
        dem = np.maximum(0, nd).sum(); u = tr["unserved"].sum()
        R["fulfil"].append(max(0, 1 - u / max(dem, 1e-6)) * 100); R["uns"].append(u); R["spl"].append(tr["spill"].sum())
    return {"rho": np.mean(R["rho"]) if R["rho"] else np.nan, "n_flat": len(episodes) - len(R["rho"]),
            "amplitude": np.mean(R["amp"]), "mean_online": np.mean(R["online"]),
            "OR_median": np.median(R["OR"]), "ORpen_median": np.median(R["ORpen"]),
            "fulfilment_pct": np.mean(R["fulfil"]), "unserved_MWh": np.mean(R["uns"]), "spill_MWh": np.mean(R["spl"])}

tag = f"{cfg_name}_seed{seed}"
log_csv = outdir / f"{tag}_curve.csv"
state_zip, state_pkl = outdir / f"state_{tag}.zip", outdir / f"state_{tag}.pkl"
eval_env = make_eval()
if ver == "v3": val_env = UCOnlyEnvV3(valid_episodes, spill_penalty=sp, random_reset=False, obs_window=72)
else: val_env = UCOnlyEnv(valid_episodes, spill_penalty=sp, random_reset=False, state_version="v2", obs_window=72)
bench_test = [benchmark_cost_for_episode(e, eval_env) for e in test_episodes]
bench_val = [benchmark_cost_for_episode(e, eval_env) for e in valid_episodes]
T0 = time.time()
venv = DummyVecEnv([lambda: Monitor(make_train())])
base = venv.envs[0].env.base
if state_zip.exists():
    model = SB3_PPO.load(str(state_zip), env=venv, device="cpu")
    st = pickle.load(open(state_pkl, "rb"))
    obs, _ = venv.envs[0].reset(options={"episode_index": st["ep_idx"]})
    base.rng.bit_generator.state = st["env_rng"]  # after reset: reset() draws from rng even when episode_index is given
    model._last_obs = obs[None].astype(np.float32); model._last_episode_starts = np.ones(1, bool)
    torch.set_rng_state(st["torch_rng"]); np.random.set_state(st["np_global"]); random.setstate(st["py_random"])
    print(f"[{tag}] resumed at {model.num_timesteps}", flush=True)
else:
    model = SB3_PPO("MlpPolicy", venv, seed=seed, **PPO_KW)
    print(f"[{tag}] fresh start, target {total_ts}", flush=True)

class CkptCB(BaseCallback):
    def _on_step(self):
        for c in CKPTS:
            if self.num_timesteps == c:
                self.model.save(outdir / f"ppo_{tag}_{c}")
                te = time.time()
                rv = evaluate(self.model, val_env, valid_episodes, bench_val)
                rt = evaluate(self.model, eval_env, test_episodes, bench_test)
                row = {"config": cfg_name, "seed": seed, "timesteps": c}
                row.update({f"val_{k}": v for k, v in rv.items()}); row.update({f"test_{k}": v for k, v in rt.items()})
                row["eval_s"] = round(time.time() - te)
                pd.DataFrame([row]).to_csv(log_csv, mode="a", header=not log_csv.exists(), index=False)
                print(f"[{tag}] {c} | val ORpen {rv['ORpen_median']:.3f} | test rho {rt['rho']:.3f} "
                      f"OR {rt['OR_median']:.3f} fulfil {rt['fulfilment_pct']:.1f}% | eval {row['eval_s']}s", flush=True)
        return True

cb = CkptCB(); first = model.num_timesteps == 0; ran = False
while model.num_timesteps < total_ts and (not ran or time.time() - T0 < budget_s):
    n = min(BLOCK, total_ts - model.num_timesteps)
    model.learn(total_timesteps=n, reset_num_timesteps=first, callback=cb); first = False; ran = True
# persist state (chunk ends on an episode boundary; DummyVecEnv already auto-reset to base.ep_idx)
model.save(str(state_zip))
pickle.dump({"env_rng": base.rng.bit_generator.state, "ep_idx": base.ep_idx,
             "torch_rng": torch.get_rng_state(),
             "np_global": np.random.get_state(), "py_random": random.getstate()}, open(state_pkl, "wb"))
status = "DONE" if model.num_timesteps >= total_ts else "PAUSED"
print(f"[{tag}] {status} at {model.num_timesteps} after {time.time()-T0:.0f}s in this chunk", flush=True)
