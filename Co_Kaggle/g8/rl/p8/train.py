"""Fit P8 by paired fresh rollouts; keep P7 as a no-regression candidate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
from multiprocessing import get_context
from pathlib import Path

from ..common.evaluation import mean_loss, save_json, split_scenarios
from ..common.simulator import default_data_root, discover_scenarios, verify_training_manifest
from ..p4.train import rollout
from ..p5.train import output_writer
from .checkpoint import BEST, load_candidate
from .model import Settings


def variants(actor):
    s = Settings(warm_escalation_only=False, cooling_sat_reset=0.)
    # Ablations isolate cold and hot control; coordinated variants bracket
    # airflow-limited heating versus water-limited heating.
    edits = [
        ("p7", {}, False, False),
        ("default", {}, True, True),
        ("cold_only", {}, True, False),
        ("warm_only", {}, False, True),
        ("cold_max_water", {"water_min_k": 350., "water_min_bar": 20.}, True, True),
        ("cold_conservative", {"heating_cap": .85, "heating_gain": .25,
                               "water_min_k": 340., "water_min_bar": 12.,
                               "night_setback": 5.}, True, True),
        ("cold_high_flow", {"heating_cap": 2.5, "heating_gain": .45,
                           "water_min_k": 345., "water_min_bar": 15.}, True, True),
        ("cold_energy", {"heating_cap": 1.1, "water_min_k": 320.,
                        "water_min_bar": 3., "night_setback": 6.}, True, True),
        ("hot_strong", {"warm_gain": .5, "cooling_cap": 3.,
                        "cooling_sat_reset": 0.}, True, True),
        ("hot_efficient", {"warm_gain": .22, "cooling_cap": 1.5,
                           "cooling_sat_reset": 5.}, True, True),
        ("cold_low_margin", {"cold_below": 275., "margin": .35,
                              "night_setback": 7., "heating_gain": .2,
                              "cold_feedforward": 0., "heating_cap": 1.3,
                              "water_min_k": 340., "water_min_bar": 12.}, True, True),
        ("cold_deep_setback", {"cold_below": 275., "margin": .3,
                               "night_setback": 8., "heating_gain": .25,
                               "cold_feedforward": 0., "heating_cap": 1.6,
                               "water_min_k": 350., "water_min_bar": 20.}, True, True),
        ("cold_low_water", {"cold_below": 275., "margin": .15,
                            "night_setback": 8., "heating_gain": .2,
                            "cold_feedforward": 0., "heating_cap": 1.65,
                            "water_min_k": 325., "water_min_bar": 5.}, True, True),
        ("cold_capacity08", {"margin": .9, "night_setback": 5.,
                              "heating_gain": .25, "cold_feedforward": 0.,
                              "heating_cap": .8, "water_min_k": 350.,
                              "water_min_bar": 20., "cold_below": 275.,
                              "cooling_gain": .285, "cooling_sat_reset": 0.}, True, True),
        ("cold_capacity11", {"margin": .9, "night_setback": 5.,
                              "heating_gain": .25, "cold_feedforward": 0.,
                              "heating_cap": 1.1, "water_min_k": 350.,
                              "water_min_bar": 20., "cold_below": 275.,
                              "cooling_gain": .285, "cooling_sat_reset": 0.}, True, True),
        ("cold_preheat", {"margin": .9, "night_setback": 3.,
                          "heating_gain": .25, "cold_feedforward": 0.,
                          "heating_cap": .55, "water_min_k": 350.,
                          "water_min_bar": 20., "cold_below": 275.,
                          "cooling_gain": .285, "cooling_sat_reset": 0.}, True, True),
        ("cold_rapid_water_reset", {"margin": .9, "night_setback": 5.,
                                   "heating_gain": .25, "cold_feedforward": 0.,
                                   "heating_cap": .55, "water_min_k": 330.,
                                   "water_min_bar": 7., "water_error_gain": 10.,
                                   "water_pressure_gain": 10., "cold_below": 275.,
                                   "cooling_gain": .285, "cooling_sat_reset": 0.}, True, True),
        ("warm_guarded", {"warm_gain": .22, "cooling_sat_reset": 0.,
                          "warm_escalation_only": True}, False, True),
        ("warm_guarded_strong", {"warm_gain": .3, "cooling_sat_reset": 0.,
                                 "warm_escalation_only": True}, False, True),
        ("warm_full_override", {"warm_gain": .3, "cooling_sat_reset": 0.,
                                "warm_escalation_only": False}, False, True),
        ("narrow_gate", {"cold_below": 275., "warm_above": 295.}, True, True),
    ]
    return [(name, replace(actor, settings=replace(actor.settings if name in {"default", "cold_only", "warm_only"} else s, **kw),
                           cold_enabled=cold, warm_enabled=warm))
            for name, kw, cold, warm in edits]


def distinct_candidates(candidates):
    """Keep first name for identical actions; don't spend finalist slots twice."""
    seen = set()
    result = []
    for name, actor in candidates:
        key = (actor.settings, actor.cold_enabled, actor.warm_enabled)
        if key not in seen:
            seen.add(key)
            result.append((name, actor))
    return result


def payload(template, actor, status):
    return {**template, "status": status, "settings": asdict(actor.settings),
            "cold_enabled": actor.cold_enabled, "warm_enabled": actor.warm_enabled}


def run_screen(pool, root, candidates, cases, seeds, steps, out, template):
    history = []
    for name, actor in candidates:
        tasks = [(root, case, steps, seeds[case], actor) for case in cases]
        rows = list(pool.map(rollout, tasks))
        if [r["scenario"] for r in rows] != list(cases) or any(
            r["steps"] != steps or r["terminated"] or r["truncated"] or r["full_episode"]
            for r in rows
        ):
            raise ValueError(f"Incomplete or unpaired training screen: {name}")
        history.append({"name": name, "mean_loss": mean_loss(rows),
                        "checkpoint": payload(template, actor, "screened_candidate"),
                        "rows": rows})
        save_json(out, {"steps": steps, "seeds": {c: seeds[c] for c in cases},
                        "candidates": history})
        print(f"{name}: {history[-1]['mean_loss']:.8f}", flush=True)
    return sorted(history, key=lambda row: row["mean_loss"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--screen-steps", type=int, default=1728)
    parser.add_argument("--selection-steps", type=int, default=4320)
    parser.add_argument("--finalists", type=int, default=3)
    parser.add_argument("--candidates", nargs="+", help="Optional named subset; P7 is always included")
    args = parser.parse_args()
    if not (1 <= args.screen_steps <= args.selection_steps <= 8640 and
            args.workers >= 1 and args.finalists >= 1):
        parser.error("Invalid horizons, workers or finalists")
    root = default_data_root()
    scenarios = discover_scenarios(root)
    verify_training_manifest(root, scenarios)
    train = split_scenarios(scenarios)["train"]
    seeds = {case: 42 + i for i, case in enumerate(scenarios)}
    # One Fairbanks and Phoenix case from each training building. No fitting
    # on building 5, building 8 or transfer buildings; full panel remains a
    # development benchmark, not independent evidence of hidden-data transfer.
    screen = [c for c in train if c.split("/")[1].startswith(("fairbanks_", "phoenix_"))]
    args.out.mkdir(parents=True, exist_ok=True)
    template = json.loads(BEST.read_text(encoding="utf-8"))
    candidates = variants(load_candidate())
    if args.candidates:
        requested = set(args.candidates) | {"p7"}
        if not requested <= {name for name, _ in candidates}:
            parser.error("Unknown candidate name")
        candidates = [(name, actor) for name, actor in candidates if name in requested]
    candidates = distinct_candidates(candidates)
    with output_writer(args.out / "best.json"):
        if (args.out / "best.json").exists():
            parser.error("Choose a new training directory")
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            ranking = run_screen(pool, root, candidates, screen, seeds, args.screen_steps,
                                 args.out / "screen.json", template)
            winners = {"p7"} | {row["name"] for row in ranking[:args.finalists]}
            selected = [(n, a) for n, a in candidates if n in winners]
            ranking = run_screen(pool, root, selected, train, seeds, args.selection_steps,
                                 args.out / "selection.json", template)
        winner = ranking[0]
        checkpoint = dict(winner["checkpoint"], status="selected_on_training_only",
                          selection_loss=winner["mean_loss"], selection_steps=args.selection_steps,
                          selection_name=winner["name"])
        save_json(args.out / "best.json", checkpoint)
        print("Selected", winner["name"], "on training only; full target not yet verified.")

if __name__ == "__main__":
    main()
