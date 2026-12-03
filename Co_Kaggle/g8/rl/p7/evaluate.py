"""Replay the released P6 and a frozen P7 on identical simulator episodes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ..common.evaluation import comparison, save_json, split_scenarios
from ..common.simulator import (
    default_data_root,
    discover_scenarios,
    verify_training_manifest,
)
from ..p5.train import evaluate, output_writer, read_json
from ..p6.checkpoint import load_checkpoint
from .checkpoint import P6, load_p7
from .train import HEATING_CASES, SELECTION, TRAIN


def paired_report(p6, p7, checkpoint):
    report = comparison(p6, p7)
    baseline = report["baseline_loss"]
    loss = report["rl_loss"]
    wins = sum(b["mean_loss"] < a["mean_loss"] for a, b in zip(p6, p7, strict=True))
    return dict(
        report,
        seed=42,
        checkpoint=checkpoint,
        wins=wins,
        reduction_vs_p6=1 - loss / baseline if baseline else None,
        exceeds_15_percent=baseline > 0 and loss < 0.85 * baseline,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["validation", "test", "unused_train"])
    parser.add_argument("--out", type=Path, required=True, help="P7 run directory with best.json")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--full", action="store_true", help="Run through simulator termination")
    args = parser.parse_args()
    root = default_data_root()
    scenarios = discover_scenarios(root)
    verify_training_manifest(root, scenarios)
    splits = split_scenarios(scenarios)
    if args.split == "unused_train":
        fit_cases = set(TRAIN + SELECTION + HEATING_CASES)
        cases = [case for case in splits["train"] if case not in fit_cases]
    else:
        cases = splits[args.split]
    _, p6, _ = load_checkpoint(P6)
    checkpoint = read_json(args.out / "best.json")
    p7 = load_p7(checkpoint)
    steps = None if args.full else 864
    path = args.out / f"{args.split}_{steps or 'full'}.json"
    with output_writer(path), ProcessPoolExecutor(args.workers) as pool:
        rows = evaluate(pool, root, [p6, p7], cases, steps, range(42, 42 + len(cases)))
        report = paired_report(*rows, checkpoint)
        save_json(path, report)
        print(
            f"P6 {report['baseline_loss']:.8f}, P7 {report['rl_loss']:.8f}, wins {report['wins']}/{len(cases)}"
        )


if __name__ == "__main__":
    main()
