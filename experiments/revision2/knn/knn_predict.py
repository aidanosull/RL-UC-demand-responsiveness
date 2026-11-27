"""Revision 3 (R1.2): a nearest-neighbour commitment predictor in the spirit of the competition winner (Fritz et al.).
Features: 72-h net-demand profile (/ fleet capacity) and each unit's initial status and output (/ Pmax). The commitment
probability of unit i in hour t is the share of the k nearest training instances whose MILP solution commits it.
k is chosen on the 25 validation instances (log-loss); per-generator thresholds tau_i are the largest values on a grid
for which, on validation, no unit-hour with p < tau_i is committed by the MILP (fixing them would have made no error).
Outputs knn_pred.npz with p_<test index> and tau_i, and knn_tuning.csv."""
import sys, os; sys.path.insert(0, "scripts"); exec(open("scripts/_uc_core.py").read())
cap = None
def feat(ep):
    th = ep["thermal_df"]; pmax = th["max_power"].to_numpy(float) if "max_power" in th else None
    nd = np.asarray(ep["net_demand"], float)[:72] / 8515.0
    p0 = th["init_power"].to_numpy(float); s0 = th["init_status"].to_numpy(float)
    return np.concatenate([nd, (s0 > 0).astype(float), np.clip(s0, -24, 24) / 24.0, p0 / np.maximum(1.0, p0.max())])
def U(d, k): return np.load(f"budget_runs/{d}/u_{k}.npy")
Xtr = np.array([feat(e) for e in train_episodes]); Ytr = np.array([U("milp_train", k) for k in range(len(train_episodes))]).astype(float)
Xva = np.array([feat(e) for e in valid_episodes]); Yva = np.array([U("milp_valid", k) for k in range(len(valid_episodes))]).astype(float)
Xte = np.array([feat(e) for e in test_episodes])
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; Z = lambda X: (X - mu) / sd
def pred(X, k):
    D = ((Z(X)[:, None, :] - Z(Xtr)[None]) ** 2).sum(-1); nn = np.argsort(D, 1)[:, :k]; return Ytr[nn].mean(1)
rows = []
for k in [1, 3, 5, 10, 20, 40]:
    P = np.clip(pred(Xva, k), 1e-3, 1 - 1e-3); ll = -(Yva * np.log(P) + (1 - Yva) * np.log(1 - P)).mean(); acc = ((P > 0.5) == (Yva > 0.5)).mean()
    rows.append(dict(k=k, val_logloss=ll, val_accuracy=acc)); print(rows[-1], flush=True)
T = pd.DataFrame(rows); kb = int(T.loc[T.val_logloss.idxmin(), "k"])
Pva = pred(Xva, kb); grid = np.array([0.0, 1e-9] + list(np.linspace(0.05, 0.5, 10)))
tau = np.zeros(Ytr.shape[1])
for i in range(Ytr.shape[1]):
    ok = [g for g in grid if not ((Pva[:, i, :] < g) & (Yva[:, i, :] > 0.5)).any()]; tau[i] = max(ok)
Pte = pred(Xte, kb)
np.savez("experiments/revision2/knn/knn_pred.npz", tau=tau, k=kb, **{f"p_{j}": Pte[j] for j in range(len(test_episodes))})
T.assign(k_best=kb).to_csv("experiments/revision2/knn/knn_tuning.csv", index=False)
print("k", kb, "tau share >0:", (tau > 0).mean(), "fixed share on test (p<tau):", np.mean([(Pte[j] < tau[:, None]).mean() for j in range(len(test_episodes))]))
