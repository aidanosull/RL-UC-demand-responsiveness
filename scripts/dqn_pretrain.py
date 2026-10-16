"""DQN from demonstrations: collect rule (m=1.0) transitions under the active reward/dispatcher, then pre-train the action-branching
Q-network with TD + large-margin loss (DQfD-style). usage: python scripts/dqn_pretrain.py collect | pretrain | check"""
import sys, os, time
import torch, torch.nn as nn; torch.set_num_threads(1)
exec(open("scripts/_uc_core.py").read()); sys.path.insert(0, "scripts"); from stageA_common import unit_masks
OUT = Path("budget_runs/dqn_bc"); OUT.mkdir(parents=True, exist_ok=True); SP = 3000; GAMMA = 0.99
e = UCOnlyEnvV3(train_episodes, spill_penalty=SP, random_reset=False, obs_window=72); n, d = e.n_gen, e.obs_dim
FL = np.array([c[-1] / max(m[-1], 1e-9) for m, c in zip(e.cost_curve_mw, e.cost_curve_usd)]); ORDER = np.argsort(FL, kind="stable")
def rule(m=1.0):
    req = max(0.0, float(e.net_demand[e.t])); k = e._legalise(np.zeros(n, int)); bl = e._legalise(np.ones(n, int)) == 0; cap = float(e.pmax[k == 1].sum())
    for i in ORDER:
        if cap >= m * req: break
        if k[i] == 0 and not bl[i]: k[i] = 1; cap += e.pmax[i]
    return k
class BDQ(nn.Module):
    def __init__(s, d, n, h=256):
        super().__init__(); s.n = n
        s.shared = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU()); s.head = nn.Linear(h, n * 2)
    def forward(s, x): return s.head(s.shared(x)).view(-1, s.n, 2)
mode = sys.argv[1]
if mode == "collect":
    rng = np.random.default_rng(0); D = {k: [] for k in ["obs", "nobs", "act", "label", "mask", "nmask", "rew", "done"]}; t0 = time.time()
    part = int(sys.argv[2]); noisy = part == 1
    for i in range(len(train_episodes)):
        o = _reset(e, i); done = False
        while not done:
            mk = unit_masks(e); lab = rule(); a = lab.copy()
            if noisy:
                fl = (rng.random(n) < 0.10) & mk.reshape(n, 2).all(1); a[fl] = 1 - a[fl]
            o2, r, done, inf = _step(e, a); mk2 = unit_masks(e) if not done else np.ones(2 * n, bool)
            for k_, v in zip(D, [o, o2, a, lab, mk, mk2, r, float(done)]): D[k_].append(v)
            o = o2
    np.savez(OUT / f"demo_part{part}.npz", **{k: np.asarray(v) for k, v in D.items()}); print(f"collected part {part}: {len(D['obs'])} transitions, {time.time()-t0:.0f}s")
elif mode == "pretrain":
    Z = [np.load(OUT / f"demo_part{p}.npz") for p in (0, 1)]; Dm = {k: np.concatenate([z[k] for z in Z]) for k in Z[0].files}; N = len(Dm["obs"])
    T = {k: torch.as_tensor(v.astype(np.float32) if v.dtype != bool else v) for k, v in Dm.items()}
    torch.manual_seed(0); q, qt = BDQ(d, n), BDQ(d, n); qt.load_state_dict(q.state_dict()); opt = torch.optim.Adam(q.parameters(), lr=1e-4)
    STEPS = int(os.environ.get("PRE_STEPS", "30000")); t0 = time.time(); MARGIN, LAMBDA = float(os.environ.get("MARGIN", "0.8")), float(os.environ.get("LAMBDA", "2.0")); t0 = time.time()
    PHASE1 = int(os.environ.get("CE_STEPS", "0")); init = os.environ.get("INIT_FROM")
    if init: q.load_state_dict(torch.load(init)); qt.load_state_dict(q.state_dict())
    for it in range(PHASE1):   # phase 1: pure imitation (Q-values as per-unit logits), masked cross-entropy
        idx = torch.randint(0, N, (256,)); mk = T["mask"][idx].view(-1, n, 2); lab = T["label"][idx].long()
        lg = q(T["obs"][idx]).masked_fill(~mk, -1e9); ce = nn.functional.cross_entropy(lg.reshape(-1, 2), lab.reshape(-1))
        opt.zero_grad(); ce.backward(); opt.step()
        if it % 5000 == 4999:
            with torch.no_grad(): g = q(T["obs"][:20000]).masked_fill(~T["mask"][:20000].view(-1, n, 2), -1e9).argmax(2)
            print(f"CE iter {it+1}: ce {ce.item():.4f} | unit acc {(g == T['label'][:20000].long()).float().mean():.4f} exact-hour {(g == T['label'][:20000].long()).all(1).float().mean():.3f} | {time.time()-t0:.0f}s", flush=True)
    if PHASE1: torch.save(q.state_dict(), OUT / "q_ce.pt"); qt.load_state_dict(q.state_dict())
    for it in range(STEPS):
        idx = torch.randint(0, N, (256,)); ob, nb = T["obs"][idx], T["nobs"][idx]; a = T["act"][idx].long(); lab = T["label"][idx].long()
        mk = T["mask"][idx].view(-1, n, 2); nm = T["nmask"][idx].view(-1, n, 2); r, dn = T["rew"][idx], T["done"][idx]
        with torch.no_grad():
            an = q(nb).masked_fill(~nm, -1e9).argmax(2, keepdim=True); y = r + GAMMA * (1 - dn) * qt(nb).gather(2, an).squeeze(2).mean(1)
        Q = q(ob); td = nn.functional.smooth_l1_loss(Q.gather(2, a.unsqueeze(2)).squeeze(2), y.unsqueeze(1).expand(-1, n))
        marg = MARGIN * (1 - nn.functional.one_hot(lab, 2).float()); Qm = (Q + marg).masked_fill(~mk, -1e9)
        free = mk.all(2)                                                              # margin loss only where both actions are allowed
        lm = ((Qm.max(2).values - Q.gather(2, lab.unsqueeze(2)).squeeze(2)) * free).sum() / free.sum().clamp_min(1)
        loss = td + LAMBDA * lm; opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(q.parameters(), 10.0); opt.step()
        with torch.no_grad():
            for p_, pt_ in zip(q.parameters(), qt.parameters()): pt_.mul_(0.995).add_(0.005 * p_)
        if it % 5000 == 4999:
            with torch.no_grad():
                g = q(T["obs"][:20000]).masked_fill(~T["mask"][:20000].view(-1, n, 2), -1e9).argmax(2)
            print(f"iter {it+1}: td {td.item():.3f} margin {lm.item():.3f} | unit acc {(g == T['label'][:20000].long()).float().mean():.4f} exact-hour {(g == T['label'][:20000].long()).all(1).float().mean():.3f} | {time.time()-t0:.0f}s", flush=True)
    torch.save(q.state_dict(), OUT / "q_pretrained.pt")
    # replay seed in train_dqn buffer format (clean demos first, then noisy)
    np.savez(OUT / "demo_buffer.npz", obs=Dm["obs"].astype(np.float16), nobs=Dm["nobs"].astype(np.float16), act=Dm["act"].astype(np.int8), mask=Dm["mask"], nmask=Dm["nmask"],
             rew=Dm["rew"].astype(np.float32), done=Dm["done"].astype(np.float32))
