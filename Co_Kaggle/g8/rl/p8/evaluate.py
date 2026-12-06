"""Evaluate P8 on the exact 42-case enhanced panel; enforce the 30% gate."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import importlib.metadata
import json
import math
import platform
from multiprocessing import get_context
from pathlib import Path
import time
import sys

from ..common.evaluation import comparison, mean_loss, save_json
from ..common.simulator import default_data_root
from ..p5.train import output_writer
from .checkpoint import BEST, P7, load_candidate

REFERENCE = Path(__file__).resolve().parent / "results/p7_reference.json"
# Canonically pin the protocol and raw P7 rows taken from the enhanced record
# at main commit 9a583d257f4782cdb9350e2b3b0d76a99182e184.
REFERENCE_SHA256 = "7c7c2a2598adb5d7387eeac4183bb4b87a01ef467d712e631b71bb66956c72cf"
P7_MEAN_LOSS = 0.01433757384747706
COMPONENTS = {"comfort", "energy", "carbon"}


def canonical_reference_digest(reference):
    payload = {k: reference[k] for k in
               ("split", "steps", "seed", "num_scenarios", "scenarios")}
    payload["p7_rows"] = reference["models"]["p7"]["scenarios"]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def validate_rows(rows, baseline, *, complete=True):
    if (complete and len(rows) != len(baseline)) or len(rows) > len(baseline):
        raise ValueError("Wrong number of evaluation rows")
    if [(r["scenario"], r["source"]) for r in rows] != [
        (r["scenario"], r["source"]) for r in baseline[:len(rows)]
    ]:
        raise ValueError("Scenario/source order differs from the reference")
    if rows:
        comparison(baseline[:len(rows)], rows)
    for row in rows:
        parts = row["loss_components"]
        if (set(parts) != COMPONENTS
                or not all(math.isfinite(v) and v >= 0 for v in parts.values())
                or not math.isfinite(row["mean_loss"]) or row["mean_loss"] < 0
                or not math.isclose(sum(parts.values()), row["mean_loss"],
                                    abs_tol=1e-8, rel_tol=1e-6)):
            raise ValueError("Invalid or unreconciled loss components")


def fingerprint_files(paths):
    """Hash named inputs; file paths are included to detect relocation/replacement."""
    digest = hashlib.sha256()
    for path in sorted({Path(p).resolve() for p in paths}):
        data = path.read_bytes()
        digest.update(json.dumps([str(path), hashlib.sha256(data).hexdigest()],
                                 separators=(",", ":")).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def runtime_fingerprint(root, entries):
    """Prevent resuming a score across different simulation/policy inputs."""
    rl = Path(__file__).resolve().parent.parent
    files = []
    for folder in ("common", "p4", "p5", "p6", "p7", "p8"):
        files.extend((rl / folder).rglob("*.py"))
    files.extend((rl / "common/transfer").glob("*.yaml"))
    files.extend((rl / "common/transfer").glob("*.json"))
    files += [rl / "p5/results/pilot/best.json", rl / "p6/run1/best.json", P7,
              rl.parent / "submissions/submission-nb - Version 23.ipynb"]
    # Data tree includes simulator sources, weather, configs and binary floors.
    # Exclude generated interpreter/Numba caches, not simulation assets.
    def inputs(path):
        return [p for p in path.rglob("*") if p.is_file()
                and "__pycache__" not in p.parts
                and p.suffix not in {".pyc", ".pyo", ".nbc", ".nbi"}]
    files.extend(inputs(root))
    for e in entries:
        if e["source"] == "transfer":
            files.extend(inputs(Path(e["config_path"]).parent))
    packages = sorted((d.metadata["Name"], d.version)
                      for d in importlib.metadata.distributions()
                      if d.metadata.get("Name"))
    return {"inputs_sha256": fingerprint_files(files), "python": sys.version,
            "platform": platform.platform(), "packages": packages}



def verify_reference(reference):
    if (reference["split"], reference["steps"], reference["seed"],
            reference["num_scenarios"]) != ("all", "full", 42, 42):
        raise ValueError("Not the 42-case enhanced full-episode protocol")
    if canonical_reference_digest(reference) != REFERENCE_SHA256:
        raise ValueError("Reference does not match the pinned enhanced P7 record")
    rows = reference["models"]["p7"]["scenarios"]
    if len(rows) != 42 or [(r["scenario"], r["source"]) for r in rows] != [
        (r["scenario"], r["source"]) for r in reference["scenarios"]
    ]:
        raise ValueError("Reference manifest differs from its P7 rows")
    for r in rows:
        if (r["steps"], r["full_episode"], r["terminated"], r["truncated"]) != (8641, True, True, False):
            raise ValueError("Incomplete reference scenario")
    validate_rows(rows, rows)
    if not math.isclose(mean_loss(rows), P7_MEAN_LOSS, rel_tol=1e-12) or not math.isclose(mean_loss(rows), reference["models"]["p7"]["summary"]["mean_loss"],
                        rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError("P7 summary differs from raw rows")
    return rows


def report(reference, rows, checkpoint_sha256, *, wall_seconds=None):
    baseline = verify_reference(reference)
    validate_rows(rows, baseline)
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
    args.out = args.out.resolve()
    args.transfer_work = args.transfer_work.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    # Use the existing process-safe lock to prevent concurrent partial writes.
    with output_writer(args.out / "report.json"):
        run(args, _run_episode, discover_all_scenarios, resolve_model_spec)


def run(args, _run_episode, discover_all_scenarios, resolve_model_spec):
    reference_raw = args.reference.read_bytes()
    reference_digest = hashlib.sha256(reference_raw).hexdigest()
    ref = json.loads(reference_raw)
    old_rows = verify_reference(ref)
    checkpoint = args.checkpoint.resolve()
    raw = checkpoint.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    root = default_data_root()
    if args.out.is_relative_to(root.resolve()) or args.out.is_relative_to(args.transfer_work.resolve()):
        raise ValueError("Output directory must be outside simulator and transfer inputs")
    entries = discover_all_scenarios(root, [], "all", transfer_work=args.transfer_work)
    if [(e["scenario"], e["source"]) for e in entries] != [
        (r["scenario"], r["source"]) for r in old_rows
    ]:
        raise ValueError("Current simulator manifest does not match enhanced panel")
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "report.json").exists():
        raise ValueError("Choose a new output directory")
    # Freeze the exact selected checkpoint independently of subsequent edits.
    frozen = args.out.resolve() / "evaluated_checkpoint.json"
    if frozen.exists():
        if not args.resume or frozen.read_bytes() != raw:
            raise ValueError("Existing evaluated checkpoint differs or --resume missing")
    else:
        frozen.write_bytes(raw)
    load_candidate(frozen)
    provenance = runtime_fingerprint(root, entries)
    # JSON-stable types (tuples would compare unequal after decoding).
    provenance = json.loads(json.dumps(provenance))
    spec = replace(resolve_model_spec("p8"), checkpoint=str(frozen))
    started = time.monotonic()
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        def replay(model):
            tasks = [(str(root), entry, model, None, 42 + i) for i, entry in enumerate(entries)]
            progress = args.out / f"{model.name}_partial.json"
            identity = {"checkpoint_sha256": digest if model.name == "p8" else
                        hashlib.sha256(Path(model.checkpoint).read_bytes()).hexdigest(),
                        "reference_sha256": reference_digest, "seed": 42, "steps": "full",
                        "runtime": provenance}
            rows = []
            if progress.exists():
                if not args.resume:
                    raise ValueError("Existing partial run; use --resume")
                prior = json.loads(progress.read_text(encoding="utf-8"))
                if any(prior.get(k) != v for k, v in identity.items()):
                    raise ValueError("Partial run protocol differs")
                rows = prior["rows"]
                validate_rows(rows, old_rows, complete=False)
            for r in pool.map(_run_episode, tasks[len(rows):]):
                rows.append(r)
                validate_rows(rows, old_rows, complete=False)
                print(model.name, r["scenario"], r["mean_loss"], flush=True)
                save_json(progress, {**identity, "rows": rows})
            return rows
        if args.replay_p7:
            p7_spec = resolve_model_spec("p7")
            frozen_p7 = args.out / "evaluated_p7_checkpoint.json"
            p7_raw = Path(p7_spec.checkpoint).read_bytes()
            if frozen_p7.exists():
                if frozen_p7.read_bytes() != p7_raw:
                    raise ValueError("P7 checkpoint changed since previous run")
            else:
                frozen_p7.write_bytes(p7_raw)
            fresh = replay(replace(p7_spec, checkpoint=str(frozen_p7)))
            if frozen_p7.read_bytes() != p7_raw:
                raise ValueError("Evaluated P7 checkpoint changed during run")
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
    if json.loads(json.dumps(runtime_fingerprint(root, entries))) != provenance:
        raise ValueError("Simulation or policy inputs changed during evaluation")
    result = report(ref, rows, digest, wall_seconds=round(time.monotonic() - started, 2))
    result["reference_sha256"] = reference_digest
    result["fresh_p7_parity"] = args.replay_p7
    result["runtime"] = provenance
    save_json(args.out / "report.json", result)
    print(f"P8 loss={result['rl_loss']:.8f}; reduction={result['reduction_vs_p7']:.2%}; "
          f"target met={result['meets_30_percent']}")
    if not result["meets_30_percent"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
