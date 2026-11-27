def count_mask(base):
    forced = base._legalise(np.zeros(base.n_gen, int)) == 1; blocked = base._legalise(np.ones(base.n_gen, int)) == 0
    nf = int(forced.sum()); na = int((~forced & ~blocked).sum()); m = np.zeros(base.n_gen + 1, bool); m[nf:nf + na + 1] = True; return m
def count_to_units(base, k):
    forced = base._legalise(np.zeros(base.n_gen, int)) == 1; blocked = base._legalise(np.ones(base.n_gen, int)) == 0
    a = forced.astype(int).copy(); order = np.argsort([c[-1] / max(m[-1], 1e-9) for m, c in zip(base.cost_curve_mw, base.cost_curve_usd)], kind="stable")
    for u in order:
        if a.sum() >= k: break
        if not blocked[u] and a[u] == 0: a[u] = 1
    return a
def count_policy(path, env_obj):
    m_ = MaskablePPO.load(path, device="cpu")
    def pol(o):
        k = int(np.asarray(m_.predict(np.asarray(o, np.float32), action_masks=count_mask(env_obj), deterministic=True)[0]).ravel()[0]); return count_to_units(env_obj, k)
    return pol
