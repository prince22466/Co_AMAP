"""Run seeded simulator episodes with policies that modify V23 actions."""

from functools import lru_cache
import math
import os
from pathlib import Path
import random
import sys
import tempfile

import numpy as np

from .simulator import load_controller, simulator_working_directory, validate_action, weighted_losses


@lru_cache(maxsize=1)
def _controller_type():
    return load_controller(23)


def rollout_residual(task, *, config_path=None, compare_policy=None, observe_reward=None):
    """Score one policy on a shipped scenario or an explicit Gin config.

    The task contains (data_root, scenario, steps, seed, policy). The optional
    comparison policy receives the same observations through its own V23
    controller. Stop comparing after its first different command.
    """
    root, scenario, steps, seed, policy = task
    cache = Path(tempfile.gettempdir()) / "g8_rl_p4_cache" / str(os.getpid())
    for name in ("NUMBA_CACHE_DIR", "MPLCONFIGDIR", "XDG_CACHE_HOME"):
        directory = cache / name
        directory.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(name, str(directory))
    random.seed(seed)
    np.random.seed(seed)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    config = config_path or root / "smart_buildings" / "training_scenarios" / scenario / "config.gin"
    with simulator_working_directory(root):
        from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment

        env = load_hybrid_environment(config)
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0  # Match gateway scoring.
        try:
            spec = env.action_spec()
            metadata = create_building_meta_data(env, config.parent)
            baseline = _controller_type()(metadata, spec)
            agrees = compare_policy is not None
            shadow = _controller_type()(metadata, spec) if agrees else None
            obs, _ = env.reset()
            configured = int(env._num_timesteps_in_episode)
            if configured != 8640:
                raise ValueError("Unexpected simulator horizon")
            limit = steps if steps is not None else configured + 2
            parts = dict.fromkeys(("comfort", "energy", "carbon"), 0.0)
            loss = 0.0
            changed = 0
            for step in range(1, limit + 1):
                nominal = baseline.get_action(obs)
                action = policy.apply(baseline, obs, nominal)
                changed += int(not np.array_equal(nominal["continuous_action"],
                                                  action["continuous_action"]))
                action = validate_action(action, spec)
                if agrees:
                    shadow_nominal = shadow.get_action(obs)
                    alternative = validate_action(compare_policy.apply(shadow, obs, shadow_nominal), spec)
                    agrees = all(np.array_equal(action[key], alternative[key]) for key in action)
                obs, reward, terminated, truncated, _ = env.step(action)
                info, response = env.get_reward_info_and_response()
                if observe_reward is not None:
                    observe_reward(info, response)
                weighted = weighted_losses(response.normalized_productivity_regret,
                                           response.normalized_energy_cost,
                                           response.normalized_carbon_emission,
                                           env.reward_function.weights)
                if not math.isclose(-float(reward), sum(weighted.values()),
                                    abs_tol=1e-8, rel_tol=1e-7):
                    raise ValueError(f"Reward mismatch: {scenario}/{step}")
                loss -= float(reward)
                for key in parts:
                    parts[key] += weighted[key]
                if terminated or truncated:
                    break
            if ((steps is None and (not terminated or step < configured))
                    or (steps is not None and step != steps)
                    or (terminated and step < configured)):
                raise ValueError(f"Incomplete evaluation: {scenario}/{step}")
            result = {"scenario": scenario, "steps": step, "mean_loss": loss / step,
                      "full_episode": bool(terminated and step >= configured),
                      "terminated": bool(terminated), "truncated": bool(truncated),
                      "modified_steps": changed, "profile_steps": [step - changed, changed],
                      "loss_components": {k: v / step for k, v in parts.items()}}
            if compare_policy is not None:
                result["comparison_actions_match"] = agrees
            return result
        finally:
            env.close()
