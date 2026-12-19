"""Paired, building-disjoint P24 benchmark with a held-out promotion gate.

Per-episode simulator_energy_kwh is a diagnostic device breakdown in kWh.
Promotion uses weighted normalized energy cost, not these modeled quantities.
"""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from statistics import fmean

from ..common.evaluation import save_json
from ..common.residual_rollout import rollout_residual
from ..common.simulator import default_data_root
from ..p5.train import output_writer
from ..p8.evaluate import REFERENCE, fingerprint_files, runtime_fingerprint, validate_rows
from ..p9.checkpoint import BEST as P9_BEST
from ..p10.evaluate import manifest
from ..p12.evaluate import simulator_seeds
from ..p20.checkpoint import load_policy as load_p20
from ..p23.benchmark import scenario_configs
from ..p23.checkpoint import load_policy as load_p23
from .energy_meter import SimulatorEnergy

# Fixed before P24 tuning. None of these buildings may be donor sources.
HOLDOUT = ("building_train_5", "building_train_8", "building_0500", "building_0501")
SEEDS = (184271, 684271)
SCORE_STEPS = 8640  # Official evaluator cap, not the legacy 8641-step rollout.
COMPONENTS = ("comfort", "energy", "carbon")
COLD_STEPS = 36  # Three hours of five-minute measurements.
TARGET_RATIO = 0.85


def building(case):
    return case.split("/", 1)[0]


def check_row(row, model, case, steps):
    # The gateway can end at its cap or the simulator can terminate on that
    # last step. Only the capped full horizon permits natural termination.
    terminated = row.get("terminated")
    full = row.get("full_episode")
    valid_status = ((terminated is False and full is False)
                    or (steps == SCORE_STEPS and terminated is True and full is True))
    signature = dict(case, model=model, steps=steps)
    if (not 1 <= steps <= SCORE_STEPS or not valid_status or row.get("truncated") is not False
            or any(row.get(k) != v for k, v in signature.items())):
        raise ValueError(f"Wrong policy, case, seed, horizon or episode status for {model} {case}")
    validate_rows([row], [row])


def run(job, *, bank=None, excluded=(), check_no_prior=False):
    root, case, config, steps, seed, model = job
    if model == "p20":
        policy = load_p20()
    elif model == "p23":
        policy = load_p23()
    else:
        from .checkpoint import load_policy

        policy = load_policy(prior_bank=bank, exclude_buildings=excluded,
                             transfer_prior=model == "p24")
    meter = SimulatorEnergy()
    tick, first_occupied = 0, None
    samples = {"first_3h": [], "first_occupied_3h": []}

    def observe(info, response):
        nonlocal tick, first_occupied
        tick += 1
        meter.update(info)
        # Evaluation-only diagnostics. True occupancy is never passed to the actor.
        if first_occupied is None and any(z.average_occupancy > 0
                                         for z in info.zone_reward_infos.values()):
            first_occupied = tick
        metrics = (-float(response.normalized_productivity_regret),
                   float(response.normalized_energy_cost),
                   float(response.normalized_carbon_emission))
        if tick <= COLD_STEPS:
            samples["first_3h"].append(metrics)
        if first_occupied is not None and tick < first_occupied + COLD_STEPS:
            samples["first_occupied_3h"].append(metrics)

    shadow = None
    if model == "p23" and check_no_prior:
        from .checkpoint import load_policy

        shadow = load_policy(transfer_prior=False)
    with simulator_seeds(root, seed) as seeds:
        row = rollout_residual((root, case["scenario"], steps, case["seed"], policy),
                               config_path=config, observe_reward=observe, compare_policy=shadow)
    row.update(model=model, source=case["source"], seed=case["seed"], simulator_seeds=seeds)
    check_row(row, model, case, steps)
    row["simulator_energy_kwh"] = meter.report()
    row["cold_start"] = {
        key: {"steps": len(values), **{component: fmean(v) for component, v in
                                      zip(COMPONENTS, zip(*values), strict=True)}}
        if values else {"steps": 0}
        for key, values in samples.items()
    }
    row["first_occupied_step"] = first_occupied
    if shadow is not None and not row["comparison_actions_match"]:
        raise ValueError(f"P24 no-prior behavior differs from P23 on {case['scenario']}")
    if model.startswith("p24"):
        receipt = policy.prior_diagnostics()
        row["prior"] = {"activated": bool(receipt["neighbors"]), **receipt}
    return row


def paired_key(row):
    return (row["scenario"], row["source"], row["steps"], row["seed"],
            row["simulator_seeds"]["occupancy"], row["simulator_seeds"]["convection"],
            row["terminated"], row["truncated"], (row.get("first_occupied_step") or 0))


def scores(rows):
    # Equal weight to buildings, even if they have differing numbers of weather cases.
    batches = defaultdict(list)
    for row in rows:
        batches[building(row["scenario"])].append(row)
    result = {
        "loss": fmean(fmean(row["mean_loss"] for row in group) for group in batches.values()),
        **{k: fmean(fmean(row["loss_components"][k] for row in group)
                    for group in batches.values()) for k in COMPONENTS},
    }
    for window in ("first_3h", "first_occupied_3h"):
        # Incomplete occupancy windows are reported as missing, not as zero.
        windows = [[r["cold_start"][window] for r in group
                    if r["cold_start"][window]["steps"] == COLD_STEPS]
                   for group in batches.values()]
        available = [group for group in windows if group]
        result[window + "_normalized"] = {
            "complete_episodes": sum(map(len, available)),
        }
        if available:
            result[window + "_normalized"].update({
                k: fmean(fmean(r[k] for r in group) for group in available)
                for k in COMPONENTS
            })
    return result


def summarize(rows, models):
    by_model = {name: sorted((r for r in rows if r["model"] == name), key=paired_key)
                for name in models}
    base = by_model["p20"]
    expected = [paired_key(r) for r in base]
    if (not expected or len(set(expected)) != len(expected)
            or any([paired_key(r) for r in rr] != expected for rr in by_model.values())):
        raise ValueError("Missing or duplicated paired scenario/seed trajectories")
    results = {name: scores(rr) for name, rr in by_model.items()}
    for name in models:
        b, c = results["p20"], results[name]
        bvalue = b["loss"]
        c["reduction_vs_p20"] = 1.0 - c["loss"] / bvalue if bvalue > 0 else None
        c["wins_vs_p20"] = sum(x["mean_loss"] < y["mean_loss"]
                                for x, y in zip(by_model[name], base, strict=True))
        checks = {
            "loss_at_least_15_percent_lower": bvalue > 0 and c["loss"] <= TARGET_RATIO * bvalue,
            "energy_lower": c["energy"] < b["energy"],
            "carbon_lower": c["carbon"] < b["carbon"],
            "discomfort_no_higher": c["comfort"] <= b["comfort"],
        }
        c["target_checks_vs_p20"] = checks
        c["target_pass"] = all(checks.values())
        if name.startswith("p24"):
            c["prior_activated_episodes"] = sum(r["prior"]["activated"] for r in by_model[name])
        if "p23" in results and name != "p23":
            old = results["p23"]
            c["loss_delta_vs_p23"] = c["loss"] - old["loss"]
            c["component_delta_vs_p23"] = {k: c[k] - old[k] for k in COMPONENTS}
    return results


def fingerprint(root, cases, configs):
    rl = Path(__file__).resolve().parent.parent
    files = [REFERENCE, P9_BEST]
    for version in range(9, 25):
        files.extend((rl / f"p{version}").glob("*.py"))
    entries = [{"source": c["source"], "config_path": configs[c["scenario"]]} for c in cases]
    # Normalize tuples to their JSON form so an on-disk manifest compares exactly.
    return json.loads(json.dumps({
        "runtime": runtime_fingerprint(root, entries),
        "controller_sha256": fingerprint_files(files),
    }))


def job_key(model, scenario, seed):
    return model, scenario, seed


def load_progress(progress, header, jobs):
    saved = json.loads(progress.read_text(encoding="utf-8"))
    if saved["protocol"] != header:
        raise ValueError("Cannot resume: benchmark inputs or protocol changed")
    result = {}
    for row in saved["rows"]:
        rng = row["simulator_seeds"]
        key = job_key(row["model"], row["scenario"], rng["occupancy"])
        if key in result or key not in jobs:
            raise ValueError("Cannot resume: duplicate or unexpected progress row")
        _, case, _, steps, seed, model = jobs[key]
        if rng != {"occupancy": seed, "convection": (seed + 1) % (2**32)}:
            raise ValueError("Cannot resume: mismatched simulator seeds")
        check_row(row, model, case, steps)
        if header["check_no_prior"] and model == "p23" and row.get("comparison_actions_match") is not True:
            raise ValueError("Cannot resume: missing action parity")
        result[key] = row
    return result


def evaluate(args):
    root, out = default_data_root(), args.out.resolve()
    if out.is_relative_to(root):
        raise ValueError("Use an output directory outside simulator inputs")
    out.mkdir(parents=True, exist_ok=args.resume)
    with output_writer(out / "report.json"):
        return evaluate_locked(args, root, out)


def evaluate_locked(args, root, out):
    cases = manifest()
    holdouts = [c for c in cases if building(c["scenario"]) in HOLDOUT]
    if args.case:
        cases = [c for c in cases if c["scenario"] in args.case]
        if {c["scenario"] for c in cases} != set(args.case):
            raise ValueError("Unknown scenario")
    else:
        cases = holdouts
    progress = out / "progress.json"
    if args.resume and not progress.is_file():
        raise ValueError("Cannot resume without progress.json")
    if args.resume:
        # Keep the exact generated scenario inputs instead of regenerating them.
        shipped = root / "smart_buildings/training_scenarios"
        configs = {c["scenario"]: (out / "transfer" if c["source"] == "transfer" else shipped)
                   / c["scenario"] / "config.gin" for c in cases}
        if not all(path.is_file() for path in configs.values()):
            raise ValueError("Cannot resume: scenario configs are missing")
    else:
        configs = scenario_configs(root, out, cases)
    exclude = tuple(sorted(set(HOLDOUT) | {building(c["scenario"]) for c in cases}))
    bank = args.prior_bank.resolve() if args.prior_bank else None
    bank_bytes = bank.read_bytes() if bank else None
    digest = sha256(bank_bytes).hexdigest() if bank_bytes is not None else None
    if bank_bytes is not None:
        from .prior import DonorBank

        bank = DonorBank(json.loads(bank_bytes))
        donors = [d.building for d in bank.donors]
    else:
        donors = []
    if set(donors).intersection(exclude):
        raise ValueError("The donor bank includes a scored or reserved holdout building")
    stamps = fingerprint(root, cases, configs)
    header = {
        "steps": args.steps, "seeds": list(args.seed), "models": list(args.model),
        "excluded_donors": list(exclude), "prior_bank_sha256": digest,
        "donor_buildings": sorted(donors), "check_no_prior": args.check_no_prior,
        "scenarios": [c["scenario"] for c in cases], "inputs": stamps,
        "promotion_target": {
            "baseline": "p20", "candidate": "p24", "max_loss_ratio": TARGET_RATIO,
            "weighted_energy": "strictly_lower", "weighted_carbon": "strictly_lower",
            "weighted_discomfort": "no_higher",
        },
    }
    jobs = {job_key(model, c["scenario"], seed):
            (root, c, configs[c["scenario"]], args.steps, seed, model)
            for c in cases for seed in args.seed for model in args.model}
    saved = load_progress(progress, header, jobs) if args.resume else {}
    save_json(progress, {"protocol": header, "rows": list(saved.values())})
    worker = partial(run, bank=bank, excluded=exclude, check_no_prior=args.check_no_prior)
    pending = {key: job for key, job in jobs.items() if key not in saved}
    if pending:
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            futures = {pool.submit(worker, job): key for key, job in pending.items()}
            for future in as_completed(futures):
                row = future.result()
                saved[futures[future]] = row
                save_json(progress, {"protocol": header, "rows": list(saved.values())})
                print(row["model"], row["scenario"], row["simulator_seeds"]["occupancy"],
                      f'{row["mean_loss"]:.8f}', flush=True)
    if stamps != fingerprint(root, cases, configs):
        raise ValueError("Benchmark inputs changed during evaluation")
    rows = list(saved.values())
    rows.sort(key=lambda r: (r["model"], paired_key(r)))
    result = summarize(rows, args.model)
    eligible = (not args.case and args.steps == SCORE_STEPS and set(args.seed) == set(SEEDS)
                and all(m in args.model for m in ("p20", "p24"))
                and bool(donors) and result["p24"]["prior_activated_episodes"] > 0)
    report = {
        "protocol": header,
        "rows": rows,
        "summary": result,
        "by_seed": {str(seed): summarize([r for r in rows
                                           if r["simulator_seeds"]["occupancy"] == seed],
                                          args.model) for seed in args.seed},
        "by_building": {bid: summarize([r for r in rows if building(r["scenario"]) == bid],
                                       args.model) for bid in sorted({building(r["scenario"]) for r in rows})},
        "promotion_panel_complete": eligible,
        "meets_target": eligible and result["p24"]["target_pass"],
    }
    save_json(out / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prior-bank", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="Resume identical inputs from progress.json")
    parser.add_argument("--steps", type=int, default=SCORE_STEPS)
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--case", action="append",
                        help="Override the preregistered panel for diagnostic runs only")
    parser.add_argument("--model", action="append", choices=("p20", "p23", "p24", "p24_no_prior"))
    parser.add_argument("--require-target", action="store_true",
                        help="Require the full paired P20/P24 promotion gate")
    parser.add_argument("--check-no-prior", action="store_true",
                        help="Check exact P23 and P24-no-prior action parity on the P23 trajectory")
    args = parser.parse_args()
    args.seed = args.seed or SEEDS
    args.model = args.model or ("p20", "p23", "p24")
    if (not 1 <= args.steps <= SCORE_STEPS or args.workers < 1 or "p20" not in args.model
            or len(set(args.model)) != len(args.model) or len(set(args.seed)) != len(args.seed)
            or any(not 0 <= s < 2**32 for s in args.seed)
            or ("p24" in args.model and args.prior_bank is None)):
        parser.error("Use positive workers, valid steps/seeds, unique models including p20, "
                     "and a prior bank for p24")
    report = evaluate(args)
    for name, row in report["summary"].items():
        print(f'{name}: {row["loss"]:.8f}; reduction vs P20 {row["reduction_vs_p20"]}')
    if args.require_target and not report["meets_target"]:
        if not report["promotion_panel_complete"]:
            raise SystemExit("The full paired P20/P24 holdout panel is incomplete or ineligible")
        checks = report["summary"]["p24"]["target_checks_vs_p20"]
        failed = ", ".join(name for name, passed in checks.items() if not passed)
        raise SystemExit(f"P24 did not meet the paired P20 gate: {failed}")


if __name__ == "__main__":
    main()

