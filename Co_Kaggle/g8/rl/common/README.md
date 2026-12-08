# Shared RL infrastructure

Profile-based learners can supply their own model factory and training algorithm.
Residual policies use a shared runner that applies their adjustments to V23 commands.

- profiles.py: V23 operating profile definitions, controller adapter, features.
- rollout.py: fresh simulator environment, ordered process-based dispatch,
  independent baseline actions, raw reward/component accounting, optional
  stochastic macro-step trajectory collection, model snapshots.
- `residual_rollout.py` scores residual policies on shipped or custom scenarios
  and can check whether two policies issue the same commands on a seeded run.
- evaluation.py: building-disjoint split, paired raw loss, initial baseline
  parity checks, atomic JSON reporting.
- simulator.py: load the original V23 notebook, validate actions, find scenarios,
  and decompose the official reward.
- requirements.txt: additional PyTorch dependencies for profile-based learners.

The rollout task tuple is (data_root, scenario, steps, interval, weights, mode,
seed). Supply a top-level, picklable model factory to rollout; its model returns
(profile logits, scalar value). Deterministic eval and independent baseline
modes return raw loss, components and profile histogram. Train mode additionally
returns raw macro-step trajectory and bootstrap, with explicit gamma and
reward_scale; P1 computes GAE outside this package. Dispatch requires a
picklable worker; it preserves input order and per-scenario seeds.

The `evaluate_all.py` benchmark loads versioned policies for cross-version comparisons.
