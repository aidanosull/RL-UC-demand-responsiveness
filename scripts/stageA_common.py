"""Shared Stage A pieces: masked env wrappers, configs, policy loader for evaluation."""
import os, pickle
import numpy as np
from gymnasium import spaces
import gymnasium as gym

def unit_masks(base):
    """[allow_off, allow_on] per unit, from the env's own legalisation rules (min up/down, ramp-down)."""
    forced_on = base._legalise(np.zeros(base.n_gen, int)) == 1
    blocked = base._legalise(np.ones(base.n_gen, int)) == 0
    m = np.ones((base.n_gen, 2), bool)
    m[forced_on, 0] = False; m[blocked, 1] = False
    return m.ravel()

def make_wrappers(UCOnlyEnv, UCOnlyEnvV3):
    class MaskedUC(gym.Env):
        metadata = {"render_modes": []}
        def __init__(self, episodes, ver, sp, seed):
            super().__init__()
            if ver == "v3": self.base = UCOnlyEnvV3(episodes, spill_penalty=sp, reward_scale=1e5, random_reset=True, seed=seed, lookahead=8, obs_window=72)
            else: self.base = UCOnlyEnv(episodes, spill_penalty=sp, reward_scale=1e5, random_reset=True, seed=seed, lookahead=8, state_version="v2", obs_window=72)
            self.observation_space = spaces.Box(-np.inf, np.inf, shape=(self.base.obs_dim,), dtype=np.float32)
            self.action_space = spaces.MultiBinary(self.base.n_gen)
        def reset(self, *, seed=None, options=None):
            if seed: super().reset(seed=seed)
            return self.base.reset(options=options)
        def step(self, a): return self.base.step(a)
        def action_masks(self): return unit_masks(self.base)
    return MaskedUC

BASE = dict(mask=True, norm=False, n_envs=1, net=[64, 64], n_steps=256, batch_size=64, lr=3e-4, lr_decay=False,
            ent_coef=0.01, clip=0.2, n_epochs=10, gamma=0.99)
CONFIGS = {
    "A0_mask":        dict(n_envs=8, n_steps=32),               # 8 x 32 = 256 samples per update, as original
    "A1_mask_norm":   dict(norm=True, n_envs=8, n_steps=32),
    "B1_bc_ft":       dict(n_envs=8, n_steps=32),                                  # init from BC policy (INIT_MODEL)
    "B2_bc_ft_cons":  dict(n_envs=8, n_steps=32, lr=1e-4, clip=0.1, ent_coef=0.0),
    "B3_bc_ft_ent0":  dict(n_envs=8, n_steps=32, ent_coef=0.0),                  # B1 lr/clip, no entropy bonus
    "R_rule_econ":    dict(n_envs=8, n_steps=32, lr=1e-4, clip=0.1, ent_coef=0.0),   # init BC(rule m=1.0), econ reward
    "M_milp_econ":    dict(n_envs=8, n_steps=32, lr=1e-4, clip=0.1, ent_coef=0.0),   # init BC(MILP), econ reward
    "M_milp_lownoise":dict(n_envs=16, n_steps=72, batch_size=288, lr=1e-4, clip=0.1, ent_coef=0.0, gamma=1.0),  # init BC(MILP), MILP-relative reward
    "M_milp_clean":   dict(n_envs=16, n_steps=72, batch_size=288, lr=1e-4, clip=0.1, ent_coef=0.0, gamma=1.0),  # as lownoise, clean reward
    "M_milp_la":      dict(n_envs=16, n_steps=72, batch_size=288, lr=1e-4, clip=0.1, ent_coef=0.0, gamma=1.0),  # clean reward + look-ahead dispatcher
    "A2_big":         dict(norm=True, n_envs=8, net=[256, 256], batch_size=256),
    "A3_big_lr1e4":   dict(norm=True, n_envs=8, net=[256, 256], batch_size=256, lr=1e-4),
    "A4_big_ent0":    dict(norm=True, n_envs=8, net=[256, 256], batch_size=256, ent_coef=0.0),
    "A5_big_ent003":  dict(norm=True, n_envs=8, net=[256, 256], batch_size=256, ent_coef=0.03),
    "A6_big_clip01":  dict(norm=True, n_envs=8, net=[256, 256], batch_size=256, clip=0.1),
    "A7_big_lrdecay": dict(norm=True, n_envs=8, net=[256, 256], batch_size=256, lr_decay=True),
}
def cfg(name): c = dict(BASE); c.update(CONFIGS[name]); return c

def load_policy(model_path, norm_path, env_obj):
    """Deterministic masked policy for evaluation on a raw UCOnlyEnv(V3); applies saved obs normalisation."""
    from sb3_contrib import MaskablePPO
    patch_fast_bernoulli()
    model = MaskablePPO.load(model_path, device="cpu")
    rms = pickle.load(open(norm_path, "rb")) if norm_path and os.path.exists(norm_path) else None
    def pol(o):
        x = np.asarray(o, np.float32)
        if rms is not None: x = np.clip((x - rms["mean"]) / np.sqrt(rms["var"] + rms["eps"]), -rms["clip"], rms["clip"]).astype(np.float32)
        return np.asarray(model.predict(x, action_masks=unit_masks(env_obj), deterministic=True)[0]).ravel().astype(int)
    return pol

def patch_fast_bernoulli():
    """Vectorised replacement for sb3-contrib's MaskableBernoulliDistribution (which builds one Categorical per unit).
    Mathematically identical: logits (B, n, 2), masked entries set to -1e8, one batched Categorical."""
    import torch as th
    from torch.distributions import Categorical
    from sb3_contrib.common.maskable.distributions import MaskableBernoulliDistribution as M
    NEG = -1e8
    def proba_distribution(self, action_logits):
        self._n = len(self.action_dims); self._logits = action_logits.view(-1, self._n, 2)
        self._dist = Categorical(logits=self._logits); self.distributions = [None]; return self
    def apply_masking(self, masks):
        if masks is None: lg = self._logits
        else:
            m = th.as_tensor(masks, device=self._logits.device).view(-1, self._n, 2).bool()
            lg = th.where(m, self._logits, th.tensor(NEG, dtype=self._logits.dtype, device=self._logits.device))
        self._dist = Categorical(logits=lg)
    def log_prob(self, actions): return self._dist.log_prob(actions.view(-1, self._n).long()).sum(dim=1)
    def entropy(self):
        p = self._dist.probs; lp = th.log(p.clamp_min(1e-30)); return -(th.where(p > 0, p * lp, th.zeros_like(p))).sum(dim=(1, 2))
    def sample(self): return self._dist.sample()
    def mode(self): return th.argmax(self._dist.logits, dim=-1)
    for k, v in dict(proba_distribution=proba_distribution, apply_masking=apply_masking, log_prob=log_prob,
                     entropy=entropy, sample=sample, mode=mode).items(): setattr(M, k, v)
