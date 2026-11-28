"""Train/evaluate P4's per-AHU policies against paired P3/Run 1 records."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path

from ..common.evaluation import comparison, save_json, split_scenarios
from ..common.simulator import default_data_root, discover_scenarios, verify_training_manifest
from .ahu import AdaptiveSAT, FLOW_POLICIES, FlowReset, SAT_POLICIES
from .train import evaluate

SIGNATURE = "g8.p4.per_ahu.v1"


def pack(policy):
    return {"type": "flow" if isinstance(policy, FlowReset) else "sat", "settings": asdict(policy)}


def unpack(record):
    settings = dict(record["settings"])
    if record["type"] == "flow":
        settings["temperature"] = AdaptiveSAT(**settings["temperature"])
        return FlowReset(**settings)
    if record["type"] == "sat":
        return AdaptiveSAT(**settings)
    raise ValueError("Invalid policy type")


def shortlist(history, training):
    if history.get("signature") != SIGNATURE or (history.get("steps"), history.get("seed")) != (864, 42):
        raise ValueError("Unexpected training history")
    scenarios = history["training_scenarios"]
    if len(scenarios) != 5 or len(set(scenarios)) != 5 or not set(scenarios) <= set(training):
        raise ValueError("The shortlist needs five training-only scenarios")
    entries = history["training"]
    if not entries or any(unpack(r["policy"]) not in SAT_POLICIES + FLOW_POLICIES for r in entries):
        raise ValueError("Unknown candidate in training history")
    for entry in entries:
        rows = entry["vs_v23"]
        if [r["scenario"] for r in rows["baseline"]] != scenarios:
            raise ValueError("Unpaired training scenarios")
        if comparison(rows["baseline"], rows["rl"]) != rows:
            raise ValueError("Training summary does not match scenario rows")

    def balanced(entry):
        report = entry["vs_v23"]
        return sum(b["mean_loss"] / max(.005, a["mean_loss"])
                   for a, b in zip(report["baseline"], report["rl"])) / len(scenarios)

    ordered = sorted(entries, key=lambda r: r["vs_v23"]["rl_loss"])
    names = set()
    result = []
    for entry in ordered[:2] + [min(entries, key=balanced)]:
        policy = unpack(entry["policy"])
        if policy not in names:
            names.add(policy)
            result.append(entry)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run1", type=Path, default=Path(__file__).with_name("results") / "run1")
    ap.add_argument("--data-root", type=Path, default=default_data_root())
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--family", choices=("sat", "flow", "all"), default="all")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--select-from", type=Path, help="Select from train history using Building 5 only")
    ap.add_argument("--split", choices=("validation", "test"), default="validation")
    args = ap.parse_args()
    if args.workers < 1 or (args.split == "test" and not args.checkpoint):
        ap.error("Use positive workers and a frozen checkpoint for test")
    root = args.data_root.resolve()
    names = discover_scenarios(root)
    verify_training_manifest(root, names)
    groups = split_scenarios(names)
    steps, seed = 864, 42
    args.out.mkdir(parents=True, exist_ok=True)
    destination = (args.out / f"evaluation_{args.split}_864steps.json"
                   if args.checkpoint else args.out / "best.json")
    if destination.exists():
        ap.error("Output exists; use a new --out")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        if not (args.checkpoint or args.select_from):
            prior = json.loads((args.run1 / "history.json").read_bytes())
            scenarios = prior["training_scenarios"]
            if (prior["split"] != groups or (prior["steps"], prior["seed"]) != (steps, seed)
                    or len(set(scenarios)) != 5 or len(scenarios) != 5
                    or not set(scenarios) <= set(groups["train"])):
                raise ValueError("Unexpected Run 1 training provenance")
            choices = {"sat": SAT_POLICIES, "flow": FLOW_POLICIES,
                       "all": SAT_POLICIES + FLOW_POLICIES}[args.family]
            rows = evaluate(pool, root, scenarios, steps, seed, choices)
            baseline = prior["training"][0]["scenarios"]
            results = [{"policy": pack(p), "vs_v23": comparison(baseline, r)} for p, r in rows.items()]
            selected = min(results, key=lambda r: r["vs_v23"]["rl_loss"])
            save_json(args.out / "history.json", {"signature": SIGNATURE, "steps": steps, "seed": seed,
                      "training_scenarios": scenarios, "training": results})
            save_json(destination, {"signature": SIGNATURE, "policy": selected["policy"],
                                    "train_loss": selected["vs_v23"]["rl_loss"]})
            return

        scenarios = groups[args.split]
        reference_file = args.run1 / f"evaluation_{args.split}_864steps.json"
        ref_bytes = reference_file.read_bytes()
        reference = json.loads(ref_bytes)
        if (reference.get("split"), reference.get("seed"), reference.get("full")) != (args.split, seed, False):
            raise ValueError("Incompatible Run 1 evaluation references")
        if args.select_from:
            history = json.loads(args.select_from.read_bytes())
            entries = shortlist(history, groups["train"])
            choices = [unpack(r["policy"]) for r in entries]
            results = evaluate(pool, root, scenarios, steps, seed, choices)
            scores = [{"policy": r["policy"], "train_loss": r["vs_v23"]["rl_loss"],
                       "validation": comparison(reference["paired_p3"]["baseline"], results[p])}
                      for p, r in zip(choices, entries)]
            best = min(scores, key=lambda r: r["validation"]["rl_loss"])
            save_json(args.out / "validation_selection.json", {"scores": scores, "selected": best["policy"]})
            save_json(destination, {"signature": SIGNATURE, "policy": best["policy"],
                                    "train_loss": best["train_loss"]})
            return

        encoded = args.checkpoint.read_bytes()
        saved = json.loads(encoded)
        if saved["signature"] != SIGNATURE:
            raise ValueError("Unexpected checkpoint signature")
        selected = unpack(saved["policy"])
        if selected not in SAT_POLICIES + FLOW_POLICIES:
            raise ValueError("Policy not in the evaluated family")
        rows = evaluate(pool, root, scenarios, steps, seed, (selected,))[selected]
        report = comparison(reference["baseline"], rows)
        report.update(split=args.split, full=False, seed=seed, policy=saved["policy"],
                      checkpoint_sha256=hashlib.sha256(encoded).hexdigest(),
                      reference_sha256=hashlib.sha256(ref_bytes).hexdigest(),
                      paired_p3=comparison(reference["paired_p3"]["baseline"], rows),
                      paired_p4_run1=comparison(reference["rl"], rows))
        save_json(destination, report)


if __name__ == "__main__":
    main()
