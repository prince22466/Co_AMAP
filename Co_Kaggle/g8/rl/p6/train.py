"""Finite episodic policy search on train buildings and frozen paired replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ..common.evaluation import comparison, mean_loss, save_json, split_scenarios
from ..common.simulator import default_data_root, discover_scenarios, verify_training_manifest
from ..p5.train import evaluate, output_writer, read_json
from .checkpoint import P5_RUNS, load_checkpoint, load_pilot
from .learning import fit_actor
from .model import ResponseActor

SEED = 42
# One trace per climate, spanning all four training buildings.
TRAIN = ["building_train_1/atlanta_2", "building_train_2/denver_8",
         "building_train_4/fairbanks_4", "building_train_7/phoenix_3",
         "building_train_2/singapore_1"]
RESPONSES = (0.12, 0.25, 0.38, 0.52)


def score(pilot_rows, candidate_rows, checkpoint):
    report = comparison(pilot_rows, candidate_rows)
    baseline = report["baseline_loss"]
    loss = report["rl_loss"]
    target = 0.85 * baseline
    wins = sum(candidate["mean_loss"] < pilot["mean_loss"]
               for pilot, candidate in zip(pilot_rows, candidate_rows, strict=True))
    return dict(report, seed=SEED, checkpoint=checkpoint, target_loss=target,
                reduction_vs_p5=1 - loss / baseline if baseline else None,
                meets_15_percent=baseline > 0 and loss <= target, wins=wins)


def train(pool, root, train_cases, steps, out):
    if (out / "best.json").exists():
        raise FileExistsError(f"Run already has a checkpoint. Choose a new --out directory: {out}")
    if not set(TRAIN) <= set(train_cases):
        raise ValueError("Invalid training split")
    pilot, digest, _ = load_pilot()
    history = read_json(P5_RUNS / "run1/history.json")
    residual = fit_actor(pilot, history, set(train_cases))
    actors = [ResponseActor(residual, gain) for gain in RESPONSES]
    rows = evaluate(pool, root, actors, TRAIN, steps, range(SEED, SEED + len(TRAIN)))
    winner = min(range(len(actors)), key=lambda index: mean_loss(rows[index]))
    save_json(out / "training.json", dict(responses=RESPONSES, rows=rows, seed=SEED))
    save_json(out / "best.json", dict(response=RESPONSES[winner], weights=residual.weights,
                                      pilot_sha256=digest))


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
    filename = "best.json" if args.mode == "train" else f"{args.mode}_{steps or 'full'}.json"
    with output_writer(args.out / filename), ProcessPoolExecutor(args.workers) as pool:
        if args.mode == "train":
            train(pool, root, splits["train"], steps, args.out)
            return
        pilot, actor, saved = load_checkpoint(args.out / "best.json")
        cases = splits[args.mode]
        rows = evaluate(pool, root, [pilot, actor], cases, steps, range(SEED, SEED + len(cases)))
        report = score(*rows, saved)
        save_json(args.out / filename, report)
        print(f"P5 loss {report['baseline_loss']:.8f}, P6 loss {report['rl_loss']:.8f}")


if __name__ == "__main__":
    main()
