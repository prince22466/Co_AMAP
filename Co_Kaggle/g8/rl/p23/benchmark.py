"""Fresh, paired P20/P23 stock simulator runs with separate transfer metrics."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from statistics import fmean

from ..common.evaluation import comparison, save_json
from ..common.simulator import default_data_root, simulator_working_directory

# The four published P20 cases. Each run also recomputes P20 from scratch.
PANEL = {
    "building_train_1/phoenix_5",
    "building_train_1/fairbanks_1",
    "building_train_7/fairbanks_7",
    "building_train_8/fairbanks_8",
}


def run_pair(job, factories=None):
    from ..common.residual_rollout import rollout_residual
    from ..p10.evaluate import FULL_STEPS, check
    from ..p12.evaluate import simulator_seeds
    from ..p20.checkpoint import load_policy as p20
    from .checkpoint import load_policy as p23

    root, case, config, steps, seed = job
    pair = {}
    if factories is None:
        factories = (("p20", p20), ("p23", p23))
    for model, factory in factories:
        limit = None if steps == FULL_STEPS else steps
        task = root, case["scenario"], limit, case["seed"], factory()
        with simulator_seeds(root, seed) as seeds:
            row = rollout_residual(task, config_path=config)
        row.update(model=model, seed=case["seed"], source=case["source"], simulator_seeds=seeds)
        check(row, model, case, steps)
        pair[model] = row
    return pair


def summarize(pairs, models=("p20", "p23")):
    baseline, candidate = ([p[model] for p in pairs] for model in models)
    result = comparison(baseline, candidate)
    for a, b in zip(baseline, candidate):
        if any(a[k] != b[k] for k in ("seed", "simulator_seeds", "source")):
            raise ValueError("Mismatched scenario seeds or source")
    return {
        "cases": len(pairs),
        "wins": sum(b["mean_loss"] < a["mean_loss"] for a, b in zip(baseline, candidate)),
        f"{models[0]}_loss": result["baseline_loss"],
        f"{models[1]}_loss": result["rl_loss"],
        "delta": result["delta"],  # negative favors the candidate
        "component_delta": {
            k: fmean(b["loss_components"][k] - a["loss_components"][k]
                     for a, b in zip(baseline, candidate))
            for k in ("comfort", "energy", "carbon")
        },
    }


def scenario_configs(root, out, cases):
    transfer = out / "transfer"
    if any(c["source"] == "transfer" for c in cases):
        from ..common.transfer.benchmark import prepare
        sys.path.insert(0, str(root))
        try:
            with simulator_working_directory(root):
                prepare(transfer)
        finally:
            sys.path.pop(0)
    shipped = root / "smart_buildings/training_scenarios"
    return {c["scenario"]: (transfer if c["source"] == "transfer" else shipped)
            / c["scenario"] / "config.gin" for c in cases}


def evaluate(args):
    from ..p10.evaluate import FULL_STEPS, manifest

    root, out = default_data_root(), args.out.resolve()
    if out.is_relative_to(root) or not 1 <= args.steps <= FULL_STEPS:
        raise ValueError("Choose an output outside Data and a valid horizon")
    cases = manifest()
    if args.transfer:
        cases = [c for c in cases if c["source"] == "transfer"]
    elif not args.all_cases:
        selected = set(args.case or PANEL)
        cases = [c for c in cases if c["scenario"] in selected]
        if {c["scenario"] for c in cases} != selected:
            raise ValueError("Unknown scenario")
    out.mkdir(parents=True, exist_ok=True)
    configs = scenario_configs(root, out, cases)
    jobs = [(root, c, configs[c["scenario"]], args.steps, args.simulator_seed) for c in cases]
    pairs = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        for pair in pool.map(run_pair, jobs):
            pairs.append(pair)
            print(pair["p20"]["scenario"], summarize([pair]), flush=True)
            save_json(out / "progress.json", {"pairs": pairs})
    summary = {"overall": summarize(pairs)}
    for source in sorted({c["source"] for c in cases}):
        summary[source] = summarize([p for p in pairs if p["p20"]["source"] == source])
    save_json(out / "report.json", {"summary": summary, "pairs": pairs})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--case", action="append")
    group.add_argument("--all-cases", action="store_true")
    group.add_argument("--transfer", action="store_true")
    parser.add_argument("--steps", type=int, default=864)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--simulator-seed", type=int, default=184271)
    parser.add_argument("--require-win", action="store_true",
                        help="Fail unless P23 improves each evaluated source mean")
    args = parser.parse_args()
    scores = evaluate(args)
    print(scores)
    if args.require_win and any(s["delta"] >= 0 for s in scores.values()):
        raise SystemExit("P23 did not beat P20 on every evaluated source")
