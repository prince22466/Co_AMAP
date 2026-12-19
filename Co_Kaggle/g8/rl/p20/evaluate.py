"""Paired P13/P19/P20 evaluation (plus optional P19/P20 ablations) across climates and boiler modes."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import gc
import hashlib
import math
from multiprocessing import get_context
from pathlib import Path

from ..common.evaluation import save_json
from ..common.residual_rollout import rollout_residual
from ..common.simulator import default_data_root, load_controller
from ..p10.checkpoint import load_policy as p10
from ..p10.evaluate import check, fingerprint, manifest, FULL_STEPS
from ..p12.evaluate import plant_mode, simulator_seeds, PLANTS
from ..p13.checkpoint import load_policy as p13
from ..p19.checkpoint import load_policy as p19
from .checkpoint import load_policy as p20

MODELS = {
    "p10": p10,
    "p13": p13,
    "p19": p19,
    "p20": p20,
    "p20-no-tail-safe": partial(p20, tail_safe=False),
    "p20-no-memory": partial(p20, adapt_memory=False),
    "p20-no-recovery": partial(p20, adaptive_recovery=False),
    "p20-no-flush": partial(p20, econ_flush=False),
    "p20-no-pulse": partial(p20, pulse_enabled=False),
}
DEFAULT_PANEL = (
    "building_train_1/fairbanks_1",
    "building_train_7/fairbanks_7",
    "building_train_8/denver_6",
    "building_train_5/atlanta_6",
    "building_train_4/phoenix_8",
    "building_train_8/singapore_7",
)
HERE = Path(__file__).resolve().parent


class NotebookGateway:
    def __init__(self, path):
        self.factory = load_controller(23, path=Path(path))
        self.baseline = None
        self.policy = None

    def apply(self, baseline, obs, nominal):
        if baseline is not self.baseline:
            self.baseline = baseline
            self.policy = self.factory(baseline.building_meta_data, baseline.action_spec)
        return self.policy.get_action(obs)


def episode(root, case, config, model, plant, steps, seed, notebook_path=None):
    actor = MODELS[model]()
    compare = NotebookGateway(notebook_path) if (notebook_path is not None and model == "p20") else None
    with plant_mode(root, plant) as patched, simulator_seeds(root, seed) as seeds:
        task = root, case["scenario"], None if steps == FULL_STEPS else steps, case["seed"], actor
        row = rollout_residual(task, config_path=config, compare_policy=compare)
    if plant != "stock" and not patched:
        raise ValueError(f"{case['scenario']} did not exercise the requested boiler mode")
    if compare is not None and not row["comparison_actions_match"]:
        raise ValueError(f"p20 notebook differs from local actor on {case['scenario']}")
    out = dict(
        row,
        model=model,
        plant=plant,
        source=case["source"],
        seed=case["seed"],
        simulator_seeds=seeds,
        boiler_patch_hits=len(patched),
    )
    check(out, model, case, steps)
    return out


def evaluate(args):
    root, out = default_data_root(), args.out.resolve()
    if out.is_relative_to(root):
        raise ValueError("Output directory must not be a simulator input")
    all_cases = manifest()
    if args.all_cases:
        cases = all_cases
    else:
        selected = set(args.case or DEFAULT_PANEL)
        cases = [case for case in all_cases if case["scenario"] in selected]
        if {c["scenario"] for c in cases} != selected:
            raise ValueError("Unknown scenario")
    out.mkdir(parents=True, exist_ok=True)
    if any(c["source"] != "shipped" for c in cases):
        from ..p9.experiment import scenarios
        by_name = {s[0]: s[-1] for s in scenarios(root, "full", out / "transfer")}
    else:
        by_name = {
            c["scenario"]: root / "smart_buildings/training_scenarios" / c["scenario"] / "config.gin"
            for c in cases
        }
    entries = [(c["scenario"], c["source"], c["seed"], by_name[c["scenario"]]) for c in cases]
    models = args.model or (
        ["p13", "p19", "p20", "p20-no-memory", "p20-no-recovery", "p20-no-flush", "p20-no-pulse"]
        if args.ablate
        else ["p13", "p19", "p20"]
    )
    dependencies = [HERE / name for name in ("model.py", "checkpoint.py", "evaluate.py")]
    for pkg_name in ("p13", "p19"):
        pkg = HERE.parent / pkg_name
        for name in ("model.py", "checkpoint.py"):
            p = pkg / name
            if p.is_file():
                dependencies.append(p)
    if args.notebook is not None:
        dependencies.append(Path(args.notebook).resolve())

    def stamp():
        return dict(
            fingerprint(root, entries),
            extra={
                (
                    path.relative_to(HERE.parents[1]).as_posix()
                    if path.is_relative_to(HERE.parents[1])
                    else path.as_posix()
                ): hashlib.sha256(
                    path.read_bytes().replace(b"\r\n", b"\n")
                ).hexdigest()
                for path in sorted(set(dependencies))
            },
        )

    inputs = stamp()
    jobs = [(plant, case, model) for plant in args.plant for case in cases for model in models]
    rows = []
    if args.workers == 1:
        for plant, case, model in jobs:
            row = episode(
                root, case, by_name[case["scenario"]], model, plant,
                args.steps, args.simulator_seed, args.notebook,
            )
            rows.append(row)
            save_json(out / "progress.json", dict(inputs=inputs, rows=rows))
            print(row["plant"], row["model"], row["scenario"], f"{row['mean_loss']:.8f}", flush=True)
            gc.collect()
    else:
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            futures = [
                pool.submit(
                    episode, root, case, by_name[case["scenario"]], model, plant,
                    args.steps, args.simulator_seed, args.notebook,
                )
                for plant, case, model in jobs
            ]
            for future in as_completed(futures):
                row = future.result()
                rows.append(row)
                save_json(out / "progress.json", dict(inputs=inputs, rows=rows))
                print(row["plant"], row["model"], row["scenario"], f"{row['mean_loss']:.8f}", flush=True)

    summary = {}
    for plant in args.plant:
        summary[plant] = {}
        ref_loss = None
        if "p13" in models:
            ref_rows = [r for r in rows if r["plant"] == plant and r["model"] == "p13"]
            ref_loss = math.fsum(r["mean_loss"] for r in ref_rows) / len(ref_rows)
        for model in models:
            matched = [r for r in rows if r["plant"] == plant and r["model"] == model]
            loss = math.fsum(r["mean_loss"] for r in matched) / len(matched)
            entry = dict(
                loss=loss,
                **{
                    k: math.fsum(r["loss_components"][k] for r in matched) / len(matched)
                    for k in ("comfort", "energy", "carbon")
                },
            )
            if ref_loss and ref_loss > 0.0:
                entry["reduction_vs_p13"] = 1.0 - loss / ref_loss
            summary[plant][model] = entry
    rows.sort(key=lambda r: (r["plant"], r["scenario"], r["model"]))
    save_json(
        out / "report.json",
        dict(
            inputs=inputs,
            summary=summary,
            rows=rows,
            steps=args.steps,
            simulator_seed=args.simulator_seed,
            notebook=str(args.notebook) if args.notebook else None,
        ),
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", action="append")
    parser.add_argument("--all-cases", action="store_true")
    parser.add_argument("--ablate", action="store_true")
    parser.add_argument("--model", action="append", choices=tuple(MODELS))
    parser.add_argument("--plant", action="append", choices=PLANTS)
    parser.add_argument("--steps", type=int, default=864)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--simulator-seed", type=int, default=184271)
    parser.add_argument("--notebook", type=Path)
    args = parser.parse_args()
    args.plant = args.plant or ["stock", "measured-meter", "instantaneous"]
    print(evaluate(args))
