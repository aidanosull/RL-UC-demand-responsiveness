# Runner scripts

Shell wrappers that launched each experiment in time-limited chunks (each call trains or solves for a fixed budget, saves state and exits; rerunning resumes). They record the exact environment variables and settings used. Run from the home directory; they `cd` into the repository.

stageA.sh (agents from scratch) · stageB.sh (imitation of the rule + fine-tuning) · stageD.sh (MILP teacher, final configuration M_milp_la) · dqn.sh, dqnbc.sh (DQN) · stage0.sh, stage0b.sh (reference MILP) · teacher.sh (MILP demonstrations) · ue100.sh, ueval.sh (unified evaluation) · m2.sh (noise-matched comparison) · warm.sh, wfull.sh (warm-start study).
