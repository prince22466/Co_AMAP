"""Fresh, paired P10/P11/P12 trajectories under three plant/meter assumptions."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager, ExitStack
from copy import copy
from functools import wraps
import hashlib
import math
from multiprocessing import get_context
from pathlib import Path
import sys
from unittest.mock import patch

from ..common.evaluation import save_json
from ..common.residual_rollout import rollout_residual
from ..common.simulator import default_data_root
from ..p10.checkpoint import load_policy as load_p10
from ..p10.evaluate import check, fingerprint, manifest, FULL_STEPS
from ..p11.checkpoint import load_policy as load_p11
from .checkpoint import load_policy as load_p12

PLANTS = ("stock", "measured-meter", "instantaneous")
MODELS = {"p10": load_p10, "p11": load_p11, "p12": load_p12}
HERE = Path(__file__).resolve().parent


def measured_bill(original):
    @wraps(original)
    def score(boiler, *args, **kwargs):
        # The public sensor property advances the tank. Read cached state
        # and override the accounting input on a copy, not the live plant.
        meter = copy(boiler)
        meter._supply_water_temperature_setpoint = boiler._current_temperature
        return original(meter, *args, **kwargs)
    return score


@contextmanager
def plant_mode(root, name):
    if name not in PLANTS:
        raise ValueError(f"Unknown plant mode {name}")
    if name == "stock":
        yield []
        return
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from smart_buildings.smart_control.simulator.boiler import Boiler
    seen = []
    with ExitStack() as stack:
        if name == "measured-meter":
            bill = measured_bill(Boiler.compute_thermal_energy_rate)

            def measured(boiler, *args, **kwargs):
                seen.append(True)
                return bill(boiler, *args, **kwargs)

            stack.enter_context(patch.object(Boiler, "compute_thermal_energy_rate", measured))
        else:
            construct = Boiler.__init__

            @wraps(construct)
            def instant(boiler, *args, **kwargs):
                construct(boiler, *args, **kwargs)
                boiler._cooling_rate = 0.0
                seen.append(True)

            stack.enter_context(patch.object(Boiler, "__init__", instant))
        yield seen


def episode(root, case, config, model, plant, steps):
    policy = MODELS[model]()
    with plant_mode(root, plant) as seen:
        task = root, case["scenario"], None if steps == FULL_STEPS else steps, case["seed"], policy
        row = rollout_residual(task, config_path=config)
    row = {**row, "model": model, "source": case["source"], "seed": case["seed"],
           "plant": plant, "boiler_patch_hits": len(seen)}
    if model == "p12":
        row["last_segment_ahu_resets"] = policy.accepted
    if plant != "stock" and not seen:
        raise ValueError(f"{case['scenario']} did not exercise the requested boiler mode")
    check(row, model, case, steps)
    return row


def summarize(rows, plants):
    result = {}
    for plant in plants:
        groups = {model: sorted((r for r in rows if r["plant"] == plant and r["model"] == model),
                                 key=lambda r: (r["scenario"], r["seed"])) for model in MODELS}
        identity = lambda rs: [(r["scenario"], r["source"], r["seed"], r["steps"]) for r in rs]
        if (not groups["p10"] or len(set(identity(groups["p10"]))) != len(groups["p10"])
                or any(identity(rs) != identity(groups["p10"]) for rs in groups.values())):
            raise ValueError("Incomplete, duplicate, or unpaired trajectories")
        result[plant] = {
            model: {
                "loss": math.fsum(r["mean_loss"] for r in batch) / len(batch),
                **{component: math.fsum(r["loss_components"][component] for r in batch) / len(batch)
                   for component in ("comfort", "energy", "carbon")},
            } for model, batch in groups.items()
        }
    return result


def evaluate(args):
    root = default_data_root()
    if args.out.resolve().is_relative_to(root):
        raise ValueError("Results must not go into the simulator inputs")
    args.out.mkdir(parents=True, exist_ok=False)
    all_cases = manifest()
    if args.case:
        selected = set(args.case)
        cases = [c for c in all_cases if c["scenario"] in selected]
        if {c["scenario"] for c in cases} != selected:
            raise ValueError("Unknown scenario")
    else:
        cases = all_cases
    if any(c["source"] != "shipped" for c in cases):
        from ..p9.experiment import scenarios
        by_name = {s[0]: s[-1] for s in scenarios(root, "full", args.out / "transfer")}
    else:
        by_name = {c["scenario"]: root / "smart_buildings/training_scenarios" / c["scenario"] / "config.gin"
                   for c in cases}
    cases = [{**c, "seed": c["seed"] + offset} for c in cases for offset in args.seed_offset]
    entries = [(c["scenario"], c["source"], c["seed"], by_name[c["scenario"]]) for c in cases]
    inputs = fingerprint(root, entries)
    dependencies = (HERE / "evaluate.py", HERE / "model.py", HERE / "checkpoint.py",
                    HERE.parent / "p11/model.py", HERE.parent / "p11/checkpoint.py")
    inputs["p11_p12_sha256"] = {p.relative_to(HERE.parent).as_posix():
        hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in dependencies}
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(episode, root, case, by_name[case["scenario"]], model, plant, args.steps)
                   for plant in args.plant for case in cases for model in MODELS]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            save_json(args.out / "progress.json", {"inputs": inputs, "rows": rows})
            print(row["plant"], row["model"], row["scenario"], row["seed"],
                  f"{row['mean_loss']:.8f}", flush=True)
    summary = summarize(rows, args.plant)
    rows.sort(key=lambda r: (r["plant"], r["scenario"], r["seed"], r["model"]))
    save_json(args.out / "report.json", dict(steps=args.steps, cases=len(cases), inputs=inputs,
                                            summary=summary, rows=rows))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", action="append", help="Repeat to limit the pinned scenario panel")
    parser.add_argument("--plant", action="append", choices=PLANTS)
    parser.add_argument("--seed-offset", action="append", type=int, help="Repeat for distinct seeds")
    parser.add_argument("--steps", type=int, default=FULL_STEPS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.plant = args.plant or ["stock"]
    args.seed_offset = args.seed_offset or [0]
    if (args.workers < 1 or not 1 <= args.steps <= FULL_STEPS
            or len(set(args.plant)) != len(args.plant)
            or len(set(args.seed_offset)) != len(args.seed_offset)
            or any(not 0 <= c["seed"] + offset < 2**32 for c in manifest() for offset in args.seed_offset)):
        parser.error("Use positive workers, valid steps/seeds, and distinct plants/offsets")
    print(evaluate(args))
