"""Cross two frozen buildings with identical weather windows and submission policies."""

import argparse
import math
import random
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

from ..evaluation import save_json
from ..simulator import (
    default_data_root,
    simulator_working_directory,
    validate_action,
    weighted_losses,
)
from .benchmark import HERE, notebook_policy
from .noaa_weather import WINDOWS, simulator_weather

BUILDINGS = ("building_0500", "building_train_8")
STRIPS = ("fairbanks_3", "fairbanks_8", "denver_3")
VERSIONS = (35, 36, 37)


def prepare_cases(work, root, panel="shipped"):
    from smart_buildings.smart_control.utils.scenario_generator import (
        generate_scenario_from_config,
        load_scenario_from_parts,
    )

    presets = {strip: strip for strip in STRIPS} if panel == "shipped" else {}
    for city, (_, day, group) in WINDOWS.items():
        if group != panel:
            continue
        name = f"noaa_{city}"
        preset = work / "presets" / f"{name}.yaml"
        preset.parent.mkdir(parents=True, exist_ok=True)
        csv_path = preset.with_suffix(".csv")
        start = simulator_weather(city, day, csv_path)
        preset.write_text(
            yaml.safe_dump(
                {
                    "name": name,
                    "weather_csv": str(csv_path),
                    "start_timestamp": start,
                    "convection_coefficient": 19.1,
                }
            )
        )
        presets[name] = str(preset)

    for building in BUILDINGS:
        source = (
            HERE if building == "building_0500" else root / "smart_buildings/buildings"
        )
        for preset_path in presets.values():
            config = load_scenario_from_parts(
                str(source / f"{building}.yaml"), preset_path, str(work)
            )
            generate_scenario_from_config(config)
    return list(presets)


def measure(job):
    work, building, strip, version = job
    directory = work / building / strip
    root = default_data_root()
    with simulator_working_directory(root):
        from smart_buildings.evaluate import (
            create_building_meta_data,
            load_hybrid_environment,
        )

        random.seed(42)
        np.random.seed(42)
        env = load_hybrid_environment(directory / "config.gin")
        try:
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.0
            spec = env.action_spec()
            policy = notebook_policy(version)(
                create_building_meta_data(env, directory), spec
            )
            obs, _ = env.reset()
            # Capture the reward computed for this transition without querying occupancy twice.
            compute_reward = env.reward_function.compute_reward
            response = None

            def record(info):
                nonlocal response
                response = compute_reward(info)
                return response

            env.reward_function.compute_reward = record
            total = 0.0
            parts = dict.fromkeys(("comfort", "energy", "carbon"), 0.0)
            cold_steps = occupied_steps = occupied_cold = streak = longest = 0
            for steps in range(1, 8642):
                temperature = (
                    env.building.simulator.weather_controller.get_current_temp(
                        env.building.current_timestamp
                    )
                )
                response = None
                action = validate_action(policy.get_action(obs), spec)
                obs, reward, terminated, truncated, _ = env.step(action)
                if response is None:
                    raise RuntimeError("Missing simulator reward")
                components = weighted_losses(
                    response.normalized_productivity_regret,
                    response.normalized_energy_cost,
                    response.normalized_carbon_emission,
                    env.reward_function.weights,
                )
                # Protobuf serializes the aggregate and its components as separate float32s.
                if (
                    not math.isfinite(reward)
                    or reward != response.agent_reward_value
                    or not math.isclose(
                        sum(components.values()),
                        -float(reward),
                        abs_tol=1e-8,
                        rel_tol=2 * np.finfo(np.float32).eps,
                    )
                ):
                    raise ValueError(
                        f"{building}/{strip}/V{version} step {steps}: "
                        f"reward={reward}, recorded={response.agent_reward_value}, "
                        f"components={components}"
                    )
                for key, value in components.items():
                    parts[key] += value
                total -= float(reward)
                cold = temperature < 275.0
                occupied = response.total_occupancy > 0
                cold_steps += int(cold)
                occupied_steps += int(occupied)
                occupied_cold += int(cold and occupied)
                streak = streak + 1 if cold else 0
                longest = max(longest, streak)
                if terminated or truncated:
                    break
            if truncated or not terminated or steps < 8640:
                raise RuntimeError("Incomplete episode")
            return {
                "building": building,
                "weather": strip,
                "version": version,
                "seed": 42,
                "steps": steps,
                "loss": total / steps,
                "components": {k: x / steps for k, x in parts.items()},
                "cold_steps": cold_steps,
                "occupied_steps": occupied_steps,
                "occupied_cold_steps": occupied_cold,
                "longest_cold_steps": longest,
            }
        finally:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--panel", choices=("shipped", "noaa", "noaa-stress"), default="shipped"
    )
    parser.add_argument("--versions", type=int, nargs="+")
    args = parser.parse_args()
    versions = args.versions or (VERSIONS if args.panel == "shipped" else (36, 37))
    if len(set(versions)) != len(versions):
        parser.error("Choose unique notebook versions")
    work = args.work.resolve()
    root = default_data_root()
    if work.is_relative_to(root):
        parser.error("Choose an external work directory")
    sys.path.insert(0, str(root))
    with simulator_working_directory(root):
        strips = prepare_cases(work, root, args.panel)
    jobs = [(work, b, s, v) for s in strips for v in versions for b in BUILDINGS]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = []
        for future in as_completed([pool.submit(measure, job) for job in jobs]):
            row = future.result()
            rows.append(row)
            save_json(
                work / f"{row['building']}-{row['weather']}-v{row['version']}.json", row
            )
            print(
                row["building"], row["weather"], row["version"], row["loss"], flush=True
            )
    rows.sort(key=lambda row: (row["building"], row["weather"], row["version"]))
    filename = (
        "weather_swap_results.json"
        if args.panel == "shipped"
        else f"{args.panel}_results.json"
    )
    save_json(work / filename, rows)


if __name__ == "__main__":
    main()
