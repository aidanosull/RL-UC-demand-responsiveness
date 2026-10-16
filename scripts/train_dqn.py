"""Action-branching DQN (shared 3x256 MLP, per-unit 2-way Q heads; BDQ mean-of-branches target) with masking and
per-unit epsilon-flip exploration (each free unit flipped w.p. eps). Clean reward + dispatcher from env vars. Chunked save/resume.
usage: python scripts/train_dqn.py EPS_FINAL SEED TOTAL OUTDIR [BUDGET_S]"""
import sys, os, time, pickle, random
import torch, torch.nn as nn; torch.set_num_threads(1)
exec(open(os.path.join(os.path.dirname(__file__), "_uc_core.py")).read())
sys.path.insert(0, os.path.dirname(__file__)); from stageA_common import unit_masks
epsF, seed, total, outdir = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]); budget = float(sys.argv[5]) if len(sys.argv) > 5 else 1e9
outdir.mkdir(parents=True, exist_ok=True); tag = os.environ.get("TAG_PREFIX", "dqn") + f"_eps{epsF:g}_seed{seed}"; SP = 3000
EPS0, EPS_FRAC, GAMMA, LR, BATCH, BUF, TRAIN_EVERY, TAU, WARM = 0.5, 0.3, 0.99, 1e-4, 256, 100_000, 8, 0.005, 5000
CK = int(os.environ.get("CKPT_EVERY", "100000")); CKPTS = sorted(set(([108000] if total > 108000 and not os.environ.get("INIT_Q") else []) + list(range(CK, total + 1, CK))))
class BDQ(nn.Module):
    def __init__(s, d, n, h=256):
        super().__init__(); s.n = n
        s.shared = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU()); s.head = nn.Linear(h, n * 2)
    def forward(s, x): return s.head(s.shared(x)).view(-1, s.n, 2)
env = UCOnlyEnvV3(train_episodes, spill_penalty=SP, random_reset=True, seed=seed, obs_window=72); n, d = env.n_gen, env.obs_dim
q, qt = BDQ(d, n), BDQ(d, n); opt = torch.optim.Adam(q.parameters(), lr=LR)
S = dict(obs=np.zeros((BUF, d), np.float16), nobs=np.zeros((BUF, d), np.float16), act=np.zeros((BUF, n), np.int8), mask=np.zeros((BUF, 2 * n), bool),
         nmask=np.zeros((BUF, 2 * n), bool), rew=np.zeros(BUF, np.float32), done=np.zeros(BUF, np.float32))
st_pt, st_pk, st_buf = outdir / f"state_{tag}.pt", outdir / f"state_{tag}.pkl", outdir / f"state_{tag}_buf.npz"
if st_pt.exists():
    ck = torch.load(st_pt); q.load_state_dict(ck["q"]); qt.load_state_dict(ck["qt"]); opt.load_state_dict(ck["opt"])
    meta = pickle.load(open(st_pk, "rb")); Z = np.load(st_buf); S = {k: Z[k].copy() for k in S}
    step, ptr, size, ep_idx = meta["step"], meta["ptr"], meta["size"], meta["ep_idx"]
    o, _ = env.reset(options={"episode_index": ep_idx}); env.rng.bit_generator.state = meta["env_rng"]
    torch.set_rng_state(meta["torch_rng"]); np.random.set_state(meta["np_rng"]); random.setstate(meta["py_rng"]); rng = np.random.default_rng(); rng.bit_generator.state = meta["rng"]
    print(f"[{tag}] resumed at {step}", flush=True)
else:
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed); rng = np.random.default_rng(seed)
    if os.environ.get("INIT_Q"): q.load_state_dict(torch.load(os.environ["INIT_Q"]))
    qt.load_state_dict(q.state_dict()); step, ptr, size = 0, 0, 0
    if os.environ.get("DEMO_BUF"):
        Zd = np.load(os.environ["DEMO_BUF"]); nd_ = min(len(Zd["obs"]), BUF)
        for k in S: S[k][:nd_] = Zd[k][:nd_]
        ptr, size = nd_ % BUF, nd_
    o, _ = env.reset(); print(f"[{tag}] fresh start, eps_final {epsF}, init {os.environ.get('INIT_Q')}, demos {size}", flush=True)
def greedy(x, mk):
    with torch.no_grad(): Q = q(torch.as_tensor(np.asarray(x, np.float32))[None])[0].numpy()
    Q = np.where(mk.reshape(n, 2), Q, -1e9); return Q.argmax(1)
# --- evaluation (look-ahead / econ ED per EVAL_ED), as in train_stageA ---
ED = {"econ": dispatch_economic, "lookahead": dispatch_lookahead}.get(os.environ.get("EVAL_ED"), dispatch_proportional)
def bench_cost(ep, r):
    g2i = {g: i for i, g in enumerate(r.generator_names)}; oj = ep["output_json"]; b = 0.0
    bt = pd.DataFrame(oj["Thermal production (MW)"]); bo = pd.DataFrame(oj["Is on"]); gc = [c for c in bt.columns if c.lower() != "hour"]; bd, bn = bt[gc].to_numpy(float), bo[gc].to_numpy(float)
    for t in range(len(bd)):
        for j, col in enumerate(gc):
            if col in g2i:
                i = g2i[col]
                if bd[t, j] > 1e-9: b += float(np.interp(bd[t, j], np.asarray(r.cost_curve_mw[i], float), np.asarray(r.cost_curve_usd[i], float)))
                if t > 0 and bn[t, j] > 0.5 and bn[t-1, j] < 0.5: b += r.startup_cost_arr[i]
    return b
ve, te = UCOnlyEnvV3(valid_episodes, spill_penalty=SP, random_reset=False, obs_window=72), UCOnlyEnvV3(test_episodes, spill_penalty=SP, random_reset=False, obs_window=72)
BV = [bench_cost(x, ve) for x in valid_episodes]; BTt = [bench_cost(x, te) for x in test_episodes]
def evaluate(E, eps_list, B):
    R = {k: [] for k in ["rho", "on", "OR", "ORpen", "ful"]}
    for i in range(len(eps_list)):
        tr = apply_ed_to_uc(E, lambda x: greedy(x, unit_masks(E)), ED, eps_list, i)
        n_on = np.array([a.sum() for a in tr["on"]], float); nd = tr["net_demand"].to_numpy(float)
        if n_on.std() > 1e-9 and nd.std() > 1e-9: R["rho"].append(np.corrcoef(n_on, nd)[0, 1])
        R["on"].append(n_on.mean()); R["OR"].append((tr["fuel_cost"].sum() + tr["startup_cost"].sum()) / B[i]); R["ORpen"].append(tr["cost"].sum() / B[i])
        R["ful"].append(100 * max(0, 1 - tr["unserved"].sum() / max(np.maximum(0, nd).sum(), 1e-6)))
    return {"rho": np.nanmean(R["rho"]) if R["rho"] else np.nan, "mean_online": np.mean(R["on"]), "OR_median": np.median(R["OR"]), "ORpen_median": np.median(R["ORpen"]), "fulfilment_pct": np.mean(R["ful"])}
log_csv = outdir / f"{tag}_curve.csv"; T0 = time.time(); exec_units = []
while step < total and time.time() - T0 < budget:
    eps = epsF if os.environ.get('EPS_CONST') else max(epsF, EPS0 + (epsF - EPS0) * min(1.0, step / (EPS_FRAC * total)))
    mk = unit_masks(env); a = greedy(o, mk); free = mk.reshape(n, 2).all(1)
    fl = (rng.random(n) < eps) & free; a = a.copy(); a[fl] = 1 - a[fl]
    o2, r, term, trunc, info = env.step(a); done = term or trunc; mk2 = unit_masks(env) if not done else np.ones(2 * n, bool)
    S["obs"][ptr] = o; S["nobs"][ptr] = o2; S["act"][ptr] = a; S["mask"][ptr] = mk; S["nmask"][ptr] = mk2; S["rew"][ptr] = r; S["done"][ptr] = float(done)
    ptr = (ptr + 1) % BUF; size = min(size + 1, BUF); step += 1; exec_units.append(info["n_online"])
    o = o2
    if done: o, _ = env.reset()
    if (step > WARM or os.environ.get('INIT_Q')) and step % TRAIN_EVERY == 0:
        idx = np.random.randint(0, size, BATCH)
        ob = torch.as_tensor(S["obs"][idx].astype(np.float32)); nb = torch.as_tensor(S["nobs"][idx].astype(np.float32)); ab = torch.as_tensor(S["act"][idx].astype(np.int64))
        rb = torch.as_tensor(S["rew"][idx]); db = torch.as_tensor(S["done"][idx]); nm = torch.as_tensor(S["nmask"][idx]).view(BATCH, n, 2)
        with torch.no_grad():
            qn = q(nb).masked_fill(~nm, -1e9); an = qn.argmax(2, keepdim=True)                       # double-DQN: online argmax
            tq = qt(nb).gather(2, an).squeeze(2).mean(1)                                                # BDQ: mean over branches
            y = rb + GAMMA * (1 - db) * tq
        qa = q(ob).gather(2, ab.unsqueeze(2)).squeeze(2)                                                # (B, n)
        loss = nn.functional.smooth_l1_loss(qa, y.unsqueeze(1).expand_as(qa))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(q.parameters(), 10.0); opt.step()
        with torch.no_grad():
            for p_, pt_ in zip(q.parameters(), qt.parameters()): pt_.mul_(1 - TAU).add_(TAU * p_)
    if step in CKPTS:
        torch.save(q.state_dict(), outdir / f"q_{tag}_{step}.pt"); t1 = time.time()
        rv = evaluate(ve, valid_episodes, BV); rt = evaluate(te, test_episodes, BTt)
        row = {"config": "dqn", "eps_final": epsF, "seed": seed, "timesteps": step, "eps_now": eps, "exec_units_recent": float(np.mean(exec_units[-20000:]))}
        row.update({f"val_{k}": v for k, v in rv.items()}); row.update({f"test_{k}": v for k, v in rt.items()}); row["eval_s"] = round(time.time() - t1)
        pd.DataFrame([row]).to_csv(log_csv, mode="a", header=not log_csv.exists(), index=False)
        print(f"[{tag}] {step} | eps {eps:.3f} | greedy test OR {rt['OR_median']:.3f} pen {rt['ORpen_median']:.3f} ful {rt['fulfilment_pct']:.2f} on {rt['mean_online']:.1f} | executed units {row['exec_units_recent']:.1f}", flush=True)
torch.save({"q": q.state_dict(), "qt": qt.state_dict(), "opt": opt.state_dict()}, st_pt); np.savez(st_buf, **S)
pickle.dump({"step": step, "ptr": ptr, "size": size, "ep_idx": env.ep_idx, "env_rng": env.rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
             "np_rng": np.random.get_state(), "py_rng": random.getstate(), "rng": rng.bit_generator.state}, open(st_pk, "wb"))
print(f"[{tag}] {'DONE' if step >= total else 'PAUSED'} at {step} after {time.time()-T0:.0f}s ({step/(time.time()-T0+1e-9):.0f} steps/s this chunk incl. evals)" if False else f"[{tag}] {'DONE' if step >= total else 'PAUSED'} at {step} after {time.time()-T0:.0f}s", flush=True)
