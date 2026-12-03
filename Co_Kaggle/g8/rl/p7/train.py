"""Train a bounded zone policy from paired, fresh simulator returns."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from ..common.evaluation import mean_loss, save_json, split_scenarios
from ..common.simulator import (
    default_data_root,
    discover_scenarios,
    verify_training_manifest,
)
from ..p5.train import evaluate, output_writer
from ..p6.checkpoint import load_checkpoint
from ..p6.train import TRAIN
from .checkpoint import P6
from .dispatch import WeatherActor
from .model import ZoneActor

# Explore fixed fractional changes in each physical coefficient in log space.
SIGMA = 0.32
START = np.array([ZoneActor.cooling_gain, ZoneActor.heating_gain, ZoneActor.margin])
MINIMUM = np.array([0.04, 0.025, 0.15])
MAXIMUM = np.array([0.8, 1.2, 1.45])

SELECTION = [
    "building_train_1/denver_7",
    "building_train_2/fairbanks_2",
    "building_train_4/atlanta_5",
    "building_train_7/singapore_6",
    "building_train_4/phoenix_8",
]
HEATING_CASES = [
    "building_train_2/fairbanks_2",
    "building_train_2/denver_8",
    "building_train_4/fairbanks_4",
]
HEATING_SETTINGS = ((0.22, 5.0), (0.55, 5.0), (0.95, 5.0), (0.55, None), (0.22, None))
WEATHER_SETTINGS = (
    (275.0, 290.0, 0.22),
    (283.0, 294.0, 0.22),
    (279.0, 290.0, 0.16),
    (279.0, 290.0, 0.30),
)


def base_parameters(actor):
    return {key: getattr(actor, key) for key in ("cooling_gain", "heating_gain", "margin")}


def policy(log_weights):
    return ZoneActor(*map(float, np.clip(np.exp(log_weights), MINIMUM, MAXIMUM)))


def screen(pool, root, actors, cases, steps):
    rows = evaluate(pool, root, actors, cases, steps, range(42, 42 + len(cases)))
    winner = min(range(len(rows)), key=lambda index: mean_loss(rows[index]))
    return rows, winner


def select_finalist(pool, root, out, updates, steps, selection_steps):
    # Compare the initial policy and each completed update on longer, separate
    # training traces before any validation or test replay.
    actors = [ZoneActor()] + [ZoneActor(**u["proposal"]) for u in updates]
    rows, winner = screen(pool, root, actors, SELECTION, selection_steps)
    history = {
        "seed": 42,
        "steps": steps,
        "updates": updates,
        "selection_steps": selection_steps,
        "finalists": [base_parameters(a) for a in actors],
        "rows": rows,
    }
    save_json(out / "training.json", history)
    return actors[winner]


def train(pool, root, out, updates, steps, selection_steps):
    scenarios = discover_scenarios(root)
    verify_training_manifest(root, scenarios)
    training_cases = set(split_scenarios(scenarios)["train"])
    if set(TRAIN) & set(SELECTION) or not set(TRAIN + SELECTION + HEATING_CASES) <= training_cases:
        raise ValueError("Invalid training split")
    center = np.log(START)
    history = []
    for update in range(updates):
        # Paired coordinate perturbations share the same episode and RNG seed.
        directions = np.eye(len(center))
        actors = [policy(center + sign * SIGMA * d) for d in directions for sign in (1, -1)]
        rows = evaluate(pool, root, actors, TRAIN, steps, range(42, 42 + len(TRAIN)))
        losses = np.array([[r["mean_loss"] for r in group] for group in rows])
        plus, minus = losses[::2], losses[1::2]
        width = np.minimum(SIGMA, np.log(MAXIMUM) - center) + np.minimum(
            SIGMA, center - np.log(MINIMUM)
        )
        paired_delta = (plus - minus) / np.maximum(0.01, (plus + minus) / 2)
        slopes = paired_delta.mean(axis=1) / width
        center -= 0.40 * slopes / max(0.5, np.linalg.norm(slopes))
        center = np.clip(center, np.log(MINIMUM), np.log(MAXIMUM))
        history.append(
            {
                "actors": [base_parameters(a) for a in actors],
                "rows": rows,
                "slopes": slopes.tolist(),
                "proposal": base_parameters(policy(center)),
            }
        )
        save_json(out / "training.json", {"seed": 42, "steps": steps, "updates": history})
        print("update", update + 1, "proposal", policy(center), flush=True)
    finalist = select_finalist(pool, root, out, history, steps, selection_steps)
    heating = [
        replace(finalist, heat_flow_cap=cap, night_setback=setback)
        for cap, setback in HEATING_SETTINGS
    ]
    rows, winner = screen(pool, root, heating, HEATING_CASES, selection_steps)
    cold = heating[winner]
    save_json(
        out / "heating.json", {"seed": 42, "candidates": [asdict(a) for a in heating], "rows": rows}
    )
    _, parent, p6_parameters = load_checkpoint(P6)
    settings = [
        {"cold_below": cold_k, "warm_above": warm_k, "warm_gain": gain}
        for cold_k, warm_k, gain in WEATHER_SETTINGS
    ]
    actors = [WeatherActor(parent, cold, **params) for params in settings]
    rows, winner = screen(pool, root, actors, SELECTION, selection_steps)
    save_json(out / "weather.json", {"seed": 42, "candidates": settings, "rows": rows})
    save_json(
        out / "best.json", {"p6": p6_parameters, "zone": asdict(cold), "weather": settings[winner]}
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--steps", type=int, default=432)
    parser.add_argument("--selection-steps", type=int, default=864)
    args = parser.parse_args()
    if args.updates < 1 or args.workers < 1:
        parser.error("--updates and --workers must be positive")
    if not all(1 <= n <= 8640 for n in (args.steps, args.selection_steps)):
        parser.error("Training and selection horizons must be between 1 and 8640 steps")
    args.out.mkdir(parents=True, exist_ok=True)
    with output_writer(args.out / "best.json"), ProcessPoolExecutor(args.workers) as pool:
        if (args.out / "best.json").exists():
            parser.error("Choose a new training directory")
        train(pool, default_data_root(), args.out, args.updates, args.steps, args.selection_steps)
