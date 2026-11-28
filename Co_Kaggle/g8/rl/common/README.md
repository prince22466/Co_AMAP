# Shared RL infrastructure

P1–P4 use this package without importing one another's implementation.
Profile-based learners can supply their own model factory and training algorithm;
P4 uses only the simulator and evaluation helpers.

- profiles.py: V23 operating profile definitions, controller adapter, features.
- rollout.py: fresh simulator environment, ordered process-based dispatch,
  independent baseline actions, raw reward/component accounting, optional
  stochastic macro-step trajectory collection, model snapshots.
- evaluation.py: building-disjoint split, paired raw loss, initial baseline
  parity checks, atomic JSON reporting.
- simulator.py: load the original V23 notebook, validate actions, find scenarios,
  and decompose the official reward.
- requirements-simulator.txt: pinned local simulator environment.
- requirements.txt: additional PyTorch dependencies for profile-based learners.

The rollout task tuple is (data_root, scenario, steps, interval, weights, mode,
seed). Supply a top-level, picklable model factory to rollout; its model returns
(profile logits, scalar value). Deterministic eval and independent baseline
modes return raw loss, components and profile histogram. Train mode additionally
returns raw macro-step trajectory and bootstrap, with explicit gamma and
reward_scale; P1 computes GAE outside this package. Dispatch requires a
picklable worker; it preserves input order and per-scenario seeds.

The shared helpers do not import versioned RL code. P0’s benchmark and
existing RL entry points remain unchanged.
