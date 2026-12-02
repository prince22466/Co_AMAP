"""Finite episodic policy search on train buildings and frozen paired replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ..common.evaluation import comparison, mean_loss, save_json, split_scenarios
from ..common.simulator import default_data_root, discover_scenarios, verify_training_manifest
from ..p5.train import evaluate, load_actor, output_writer, read_json
from ..p5.model import ResidualActor
from .learning import fit_actor
from .model import ResponseActor

PILOT = Path(__file__).resolve().parents[1] / "p5/results/pilot/best.json"
# One trace per climate, spanning all four training buildings.
TRAIN = ["building_train_1/atlanta_2", "building_train_2/denver_8",
         "building_train_4/fairbanks_4", "building_train_7/phoenix_3",
         "building_train_2/singapore_1"]
RESPONSES = (0.12, 0.25, 0.38, 0.52)


def score(pilot_rows, candidate_rows, checkpoint):
    report = comparison(pilot_rows, candidate_rows)
    target = .85 * report["baseline_loss"]
    return dict(report, seed=42, checkpoint=checkpoint, target_loss=target,
                reduction_vs_p5=1 - report["rl_loss"] / report["baseline_loss"]
                if report["baseline_loss"] else None,
                meets_15_percent=report["baseline_loss"] > 0 and report["rl_loss"] <= target,
                wins=sum(b["mean_loss"] < a["mean_loss"]
                         for a, b in zip(pilot_rows, candidate_rows, strict=True)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "validation", "test"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    horizon = parser.add_mutually_exclusive_group()
    horizon.add_argument("--steps", type=int)
    horizon.add_argument("--full", action="store_true", help="Replay until simulator termination")
    args = parser.parse_args()
    steps = args.steps if args.steps is not None else (432 if args.mode == "train" else 864)
    if not 1 <= steps <= 8640:
        parser.error("--steps must be between 1 and 8640")
    if args.full:
        if args.mode == "train":
            parser.error("--full is for frozen evaluation")
        steps = None
    args.out.mkdir(parents=True, exist_ok=True)
    root = default_data_root()
    scenarios = discover_scenarios(root)
    verify_training_manifest(root, scenarios)
    splits = split_scenarios(scenarios)
    pilot, _, digest = load_actor(PILOT)
    filename = "best.json" if args.mode == "train" else f"{args.mode}_{steps or 'full'}.json"
    with output_writer(args.out / filename), ProcessPoolExecutor(args.workers) as pool:
        if args.mode == "train":
            if not set(TRAIN) <= set(splits["train"]):
                raise ValueError("Invalid training split")
            history = read_json(PILOT.parents[1] / "run1/history.json")
            actor = fit_actor(pilot, history, set(splits["train"]))
            actors = [ResponseActor(actor, r) for r in RESPONSES]
            rows = evaluate(pool, root, actors, TRAIN, steps, range(42, 42 + len(TRAIN)))
            best = min(range(len(rows)), key=lambda i: mean_loss(rows[i]))
            save_json(args.out / "training.json", dict(responses=RESPONSES, rows=rows, seed=42))
            save_json(args.out / "best.json", dict(response=RESPONSES[best], weights=actor.weights,
                                                  pilot_sha256=digest))
        else:
            saved = read_json(args.out / "best.json")
            if saved["pilot_sha256"] != digest:
                raise ValueError("P5 checkpoint changed")
            cases = splits[args.mode]
            actor = ResponseActor(ResidualActor(tuple(saved["weights"])), saved["response"])
            rows = evaluate(pool, root, [pilot, actor],
                            cases, steps, range(42, 42 + len(cases)))
            report = score(*rows, saved)
            save_json(args.out / filename, report)
            print(report["baseline_loss"], report["rl_loss"])


if __name__ == "__main__":
    main()
