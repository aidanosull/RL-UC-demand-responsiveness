# Revision (Reviewer 5, comment 1): balance-aware observation plus each unit's previous-hour dispatch.
# The dispatch behind the reward is ramp-limited relative to the previous hour's actual outputs (self.ed_dispatch),
# which the v3 observation does not contain. V3P appends ed_dispatch / Pmax (51 features), making that state observable.
# exec() this after scripts/_uc_core.py; needs FUEL_MODE in (dispatch, econ, lookahead) so that ed_dispatch is maintained.
class UCOnlyEnvV3P(UCOnlyEnvV3):
    def __init__(self, *args, **kwargs):
        self._v3p = False
        super().__init__(*args, **kwargs)
        self._v3p = True
        self.obs_dim = self.obs_dim + self.n_gen
        self.reset(options={"episode_index": 0})
    def _obs(self):
        base = super()._obs()
        if not getattr(self, "_v3p", False) or self.state_version != "v3":
            return base
        return np.concatenate([base, np.clip(self.ed_dispatch / np.maximum(self.pmax, 1e-6), 0.0, 1.5)]).astype(np.float32)
assert FUEL_MODE in ("dispatch", "econ", "lookahead"), "V3P observation needs a dispatch-based FUEL_MODE"
