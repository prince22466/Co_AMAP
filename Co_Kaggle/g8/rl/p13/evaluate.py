"""Fresh P10/P11/P13 comparisons, same cases and plant settings per policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import hashlib
import math
from multiprocessing import get_context
from pathlib import Path

from ..common.evaluation import save_json
from ..common.residual_rollout import rollout_residual
from ..common.simulator import default_data_root
from ..p10.checkpoint import load_policy as p10
from ..p10.evaluate import check, fingerprint, manifest, FULL_STEPS
from ..p11.checkpoint import load_policy as p11
from ..p12.evaluate import plant_mode, simulator_seeds, PLANTS
from .checkpoint import load_policy as p13

MODELS = {
    "p10": p10, "p11": p11, "p13": p13,
    "duty-only": partial(p13, heat_feedback=False),
    "feedback-only": partial(p13, coast=False),
}
VERSIONS = {"p10": 40, "p11": 41, "p13": 43}
HERE = Path(__file__).resolve().parent


class Gateway:
    def __init__(self, model):
        from ..common.transfer.benchmark import notebook_policy
        self.factory = notebook_policy(VERSIONS[model])
        self.baseline = None

    def apply(self, baseline, obs, nominal):
        if baseline is not self.baseline:
            self.baseline = baseline
            self.policy = self.factory(baseline.building_meta_data, baseline.action_spec)
        return self.policy.get_action(obs)


def episode(root, case, config, model, plant, steps, seed, gateway):
    actor = MODELS[model]()
    with plant_mode(root, plant) as patched, simulator_seeds(root, seed) as seeds:
        task = root, case["scenario"], None if steps == FULL_STEPS else steps, case["seed"], actor
        row = rollout_residual(task, config_path=config,
                               compare_policy=Gateway(model) if gateway and model in VERSIONS else None)
    if plant != "stock" and not patched:
        raise ValueError(f"{case['scenario']} did not exercise the requested boiler mode")
    if gateway and model in VERSIONS and not row["comparison_actions_match"]:
        raise ValueError(f"{model} notebook differs from local actor on {case['scenario']}")
    out = dict(row, model=model, plant=plant, source=case["source"], seed=case["seed"],
               simulator_seeds=seeds, boiler_patch_hits=len(patched))
    check(out, model, case, steps)
    return out


def evaluate(args):
    root, out = default_data_root(), args.out.resolve()
    if out.is_relative_to(root):
        raise ValueError("Output directory must not be a simulator input")
    cases = manifest()
    if args.case:
        selected = set(args.case)
        cases = [case for case in cases if case["scenario"] in selected]
        if {c["scenario"] for c in cases} != selected:
            raise ValueError("Unknown scenario")
    out.mkdir(parents=True, exist_ok=False)
    if any(c["source"] != "shipped" for c in cases):
        from ..p9.experiment import scenarios
        by_name = {s[0]: s[-1] for s in scenarios(root, "full", out / "transfer")}
    else:
        by_name = {c["scenario"]: root / "smart_buildings/training_scenarios" / c["scenario"] / "config.gin"
                   for c in cases}
    entries = [(c["scenario"], c["source"], c["seed"], by_name[c["scenario"]]) for c in cases]
    dependencies = [HERE / name for name in ("model.py", "checkpoint.py", "evaluate.py")]
    dependencies += [HERE.parent / name for name in ("p11/model.py", "p11/checkpoint.py", "p12/evaluate.py")]
    if args.gateway:
        dependencies += [HERE.parents[1] / "submissions" / f"submission-nb - Version {i}.ipynb"
                         for i in VERSIONS.values()]

    def stamp():
        return dict(fingerprint(root, entries), extra={
            path.relative_to(HERE.parents[1]).as_posix():
            hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for path in dependencies
        })

    inputs = stamp()
    models = list(VERSIONS) + (["duty-only", "feedback-only"] if args.ablate else [])
    jobs = [(plant, case, model) for plant in args.plant for case in cases for model in models]
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(episode, root, case, by_name[case["scenario"]], model, plant,
                               args.steps, args.simulator_seed, args.gateway)
                   for plant, case, model in jobs]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            save_json(out / "progress.json", dict(inputs=inputs, rows=rows))
            print(row["plant"], row["model"], row["scenario"], f"{row['mean_loss']:.8f}", flush=True)
    expected = {(plant, case["scenario"], model, case["seed"]) for plant, case, model in jobs}
    got = {(r["plant"], r["scenario"], r["model"], r["seed"]) for r in rows}
    if expected != got or len(rows) != len(jobs) or stamp() != inputs:
        raise ValueError("Mismatched paired rows or changed inputs")
    summary = {}
    for plant in args.plant:
        summary[plant] = {}
        for model in models:
            matched = [r for r in rows if r["plant"] == plant and r["model"] == model]
            summary[plant][model] = dict(
                loss=math.fsum(r["mean_loss"] for r in matched) / len(matched),
                **{k: math.fsum(r["loss_components"][k] for r in matched) / len(matched)
                   for k in ("comfort", "energy", "carbon")}
            )
    rows.sort(key=lambda r: (r["plant"], r["scenario"], r["model"]))
    save_json(out / "report.json", dict(inputs=inputs, summary=summary, rows=rows,
                                        steps=args.steps, simulator_seed=args.simulator_seed,
                                        gateway=args.gateway))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", action="append")
    parser.add_argument("--plant", action="append", choices=PLANTS)
    parser.add_argument("--steps", type=int, default=FULL_STEPS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--simulator-seed", type=int)
    parser.add_argument("--gateway", action="store_true")
    parser.add_argument("--ablate", action="store_true")
    args = parser.parse_args()
    args.plant = args.plant or ["stock"]
    if (args.workers < 1 or not 1 <= args.steps <= FULL_STEPS or len(set(args.plant)) != len(args.plant)
            or (args.simulator_seed is not None and not 0 <= args.simulator_seed < 2**32)):
        parser.error("Use positive workers, valid steps/seeds, and distinct plant modes")
    print(evaluate(args))
