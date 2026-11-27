"""R5-3: compare like with like. Rule curve: reward-optimal margin at each injected eps, with its executed fleet (after flips)
and intended fleet (before flips). Agents: total disagreement q_eff on behaviour states, executed and greedy fleets."""
import pandas as pd, numpy as np
R = pd.read_csv("rule_noise_sim.csv"); opt = R.loc[R.groupby("noise").cost.idxmin()].sort_values("noise").reset_index(drop=True)
print("Rule, reward-optimal margin per eps (clean reward, look-ahead dispatch, 50 training instances):"); print(opt.round(3).to_string(index=False))
def interp(col, q): return np.interp(q, opt.noise, opt[col], right=np.nan)
A = pd.concat([pd.read_csv(f) for f in ["behav_la.csv", "behav_econ.csv", "behav_disp.csv"]])
A["pred_exec_fleet_at_qeff"] = interp("on_exec", A.q_eff_behaviour); A["pred_intended_fleet_at_qeff"] = interp("on_intended", A.q_eff_behaviour)
A.to_csv("behaviour_noise_all.csv", index=False)
E = A[A.name.str.startswith("exp1")].copy(); E["eps_inj"] = E.eps
G = E.groupby("eps_inj")[["q_behaviour", "q_eff_behaviour", "greedy_fleet_on_behaviour_states", "executed_fleet", "pred_exec_fleet_at_qeff", "pred_intended_fleet_at_qeff"]].agg(["mean", "std"]).round(3)
print("\nExp. 1 (final checkpoints, 3 seeds each):"); print(G.to_string()); G.to_csv("exp1_noise_like_for_like.csv")
O = A[~A.name.str.startswith("exp1")][["name", "q_eff_behaviour", "greedy_fleet_on_behaviour_states", "executed_fleet", "pred_exec_fleet_at_qeff"]].round(3)
print("\nOther agents (from scratch, imitation-initialised B1-B3; rule curve only reaches eps = 0.2):"); print(O.to_string(index=False))
