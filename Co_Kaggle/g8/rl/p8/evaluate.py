"""Evaluate P8 on the exact 42-case enhanced panel; enforce the 30% gate."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
import math
from multiprocessing import get_context
from pathlib import Path
import time

from ..common.evaluation import comparison, mean_loss, save_json
from ..common.simulator import default_data_root
from .checkpoint import BEST, load_candidate

REFERENCE = Path(__file__).resolve().parent.parent / "common/evaluation_records.json"


def verify_reference(reference):
    if (reference["split"], reference["steps"], reference["seed"],
            reference["num_scenarios"]) != ("all", "full", 42, 42):
        raise ValueError("Not the 42-case enhanced full-episode protocol")
    rows = reference["models"]["p7"]["scenarios"]
    if len(rows) != 42 or [(r["scenario"], r["source"]) for r in rows] != [
        (r["scenario"], r["source"]) for r in reference["scenarios"]
    ]:
        raise ValueError("Reference manifest differs from its P7 rows")
    for r in rows:
        if (r["steps"], r["full_episode"], r["terminated"], r["truncated"]) != (8641, True, True, False):
            raise ValueError("Incomplete reference scenario")
    if not math.isclose(mean_loss(rows), reference["models"]["p7"]["summary"]["mean_loss"],
                        rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError("P7 summary differs from raw rows")
    return rows


def report(reference, rows, checkpoint_sha256, *, wall_seconds=None):
    baseline = verify_reference(reference)
    if [(r["scenario"], r["source"]) for r in rows] != [(r["scenario"], r["source"]) for r in baseline]:
        raise ValueError("Scenario/source order differs from the reference")
    for row in rows:
        parts = row["loss_components"]
        if set(parts) != {"comfort", "energy", "carbon"} or not math.isclose(
            sum(parts.values()), row["mean_loss"], abs_tol=1e-8, rel_tol=1e-6
        ):
            raise ValueError("Loss components do not reconcile")
    paired = comparison(baseline, rows)
    p7, p8 = paired["baseline_loss"], paired["rl_loss"]
    climate = {}
    for a, b in zip(baseline, rows, strict=True):
        key = a["scenario"].split("/")[1].rsplit("_", 1)[0]
        climate.setdefault(key, [[], []])
        climate[key][0].append(a)
        climate[key][1].append(b)
    breakdown = {k: {"p7": mean_loss(a), "p8": mean_loss(b),
                     "reduction": 1 - mean_loss(b) / mean_loss(a)}
                 for k, (a, b) in climate.items()}
    return {**paired, "seed": 42, "steps": "full", "num_scenarios": 42,
            "checkpoint_sha256": checkpoint_sha256, "target_loss": .7 * p7,
            "reduction_vs_p7": 1 - p8 / p7, "meets_30_percent": p8 <= .7 * p7,
            "wins": sum(b["mean_loss"] < a["mean_loss"] for a, b in zip(baseline, rows)),
            "climate": breakdown, "wall_seconds": wall_seconds}


def main():
    from ..common.evaluate_all import (
        DEFAULT_TRANSFER_WORK, _run_episode, discover_all_scenarios, resolve_model_spec,
    )
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=BEST)
    p.add_argument("--reference", type=Path, default=REFERENCE)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--transfer-work", type=Path, default=DEFAULT_TRANSFER_WORK)
    p.add_argument("--resume", action="store_true", help="Resume completed scenario rows")
    p.add_argument("--replay-p7", action="store_true", help="Also require fresh P7 parity")
    args = p.parse_args()
    if args.workers < 1:
        p.error("workers must be positive")
    reference_raw = args.reference.read_bytes()
    reference_digest = hashlib.sha256(reference_raw).hexdigest()
    ref = json.loads(reference_raw)
    old_rows = verify_reference(ref)
    checkpoint = args.checkpoint.resolve()
    raw = checkpoint.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    load_candidate(checkpoint)
    root = default_data_root()
    entries = discover_all_scenarios(root, [], "all", transfer_work=args.transfer_work)
    if [(e["scenario"], e["source"]) for e in entries] != [
        (r["scenario"], r["source"]) for r in old_rows
    ]:
        raise ValueError("Current simulator manifest does not match enhanced panel")
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "report.json").exists():
        p.error("Choose a new output directory")
    # Freeze the exact selected checkpoint independently of subsequent edits.
    frozen = args.out.resolve() / "evaluated_checkpoint.json"
    if frozen.exists():
        if not args.resume or frozen.read_bytes() != raw:
            raise ValueError("Existing evaluated checkpoint differs or --resume missing")
    else:
        frozen.write_bytes(raw)
    spec = replace(resolve_model_spec("p8"), checkpoint=str(frozen))
    started = time.monotonic()
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        def replay(model):
            tasks = [(str(root), entry, model, None, 42 + i) for i, entry in enumerate(entries)]
            progress = args.out / f"{model.name}_partial.json"
            identity = {"checkpoint_sha256": digest if model.name == "p8" else
                        hashlib.sha256(Path(model.checkpoint).read_bytes()).hexdigest(),
                        "reference_sha256": reference_digest, "seed": 42, "steps": "full"}
            rows = []
            if progress.exists():
                if not args.resume:
                    raise ValueError("Existing partial run; use --resume")
                prior = json.loads(progress.read_text(encoding="utf-8"))
                if any(prior.get(k) != v for k, v in identity.items()):
                    raise ValueError("Partial run protocol differs")
                rows = prior["rows"]
                if len(rows) > len(old_rows):
                    raise ValueError("Too many partial rows")
                comparison(old_rows[:len(rows)], rows) if rows else None
                if any(r["source"] != b["source"] for r, b in zip(rows, old_rows)):
                    raise ValueError("Partial rows have wrong sources")
            for r in pool.map(_run_episode, tasks[len(rows):]):
                rows.append(r)
                print(model.name, r["scenario"], r["mean_loss"], flush=True)
                save_json(progress, {**identity, "rows": rows})
            return rows
        if args.replay_p7:
            fresh = replay(resolve_model_spec("p7"))
            comparison(old_rows, fresh)
            for old, new in zip(old_rows, fresh, strict=True):
                if not math.isclose(old["mean_loss"], new["mean_loss"], rel_tol=1e-6, abs_tol=1e-8):
                    raise ValueError(f"P7 reference loss parity failed: {old['scenario']}")
                for key, value in old["loss_components"].items():
                    if not math.isclose(value, new["loss_components"][key], rel_tol=1e-6, abs_tol=1e-8):
                        raise ValueError(f"P7 reference parity failed: {old['scenario']}/{key}")
        rows = replay(spec)
    if hashlib.sha256(frozen.read_bytes()).hexdigest() != digest:
        raise ValueError("Evaluated checkpoint changed during run")
    result = report(ref, rows, digest, wall_seconds=round(time.monotonic() - started, 2))
    result["reference_sha256"] = reference_digest
    result["fresh_p7_parity"] = args.replay_p7
    save_json(args.out / "report.json", result)
    print(f"P8 loss={result['rl_loss']:.8f}; reduction={result['reduction_vs_p7']:.2%}; "
          f"target met={result['meets_30_percent']}")
    if not result["meets_30_percent"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
