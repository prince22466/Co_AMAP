"""Fresh, paired P8/P9 full-panel evaluation with a strict 30% gate."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import time

from ..common.evaluation import comparison, mean_loss, save_json
from ..common.simulator import default_data_root, verify_training_manifest, discover_scenarios
from ..p5.train import output_writer
from ..p8.evaluate import REFERENCE, verify_reference, validate_rows, runtime_fingerprint, fingerprint_files
from .checkpoint import BEST, P8, frozen_parent, load_saved_p9


def report(reference, p8_rows, p9_rows):
    protocol = verify_reference(reference)
    validate_rows(p8_rows, protocol)
    validate_rows(p9_rows, protocol)
    result = comparison(p8_rows, p9_rows)
    baseline = result["baseline_loss"]
    if baseline <= 0:
        raise ValueError("30% relative reduction requires positive P8 loss")
    climate = {}
    for a, b in zip(p8_rows, p9_rows, strict=True):
        key = a["scenario"].split("/")[1].rsplit("_", 1)[0]
        climate.setdefault(key, ([], []))
        climate[key][0].append(a)
        climate[key][1].append(b)
    return {**result, "baseline_model": "p8", "candidate_model": "p9",
            "target_loss": .7 * baseline,
            "reduction_vs_p8": 1 - result["rl_loss"] / baseline,
            "meets_30_percent": result["rl_loss"] <= .7 * baseline,
            "seed": 42, "steps": "full", "num_scenarios": 42,
            "climate": {k: {"p8": mean_loss(a), "p9": mean_loss(b)}
                        for k, (a, b) in climate.items()}}


def provenance(root, entries):
    return json.loads(json.dumps({
        **runtime_fingerprint(root, entries),
        "p9_sources_sha256": fingerprint_files(Path(__file__).parent.glob("*.py")),
        "p8_checkpoint_sha256": hashlib.sha256(P8.read_bytes()).hexdigest(),
    }))


def validate_replay_rows(rows, protocol, model, *, complete=True):
    """Reject mislabeled/swapped rows before a resumed score can be used."""
    validate_rows(rows, protocol, complete=complete)
    for i, row in enumerate(rows):
        if row.get("model") != model or row.get("seed") != 42 + i:
            raise ValueError("Replay row model/seed differs from protocol")


def run(args, *, runner=None, discover=None, resolve=None, pool_type=ProcessPoolExecutor):
    # Injectable seams allow testing the complete resume/gate orchestration
    # without simulating 84 episodes or importing torch.
    if runner is None or discover is None or resolve is None:
        from ..common.evaluate_all import _run_episode, discover_all_scenarios, resolve_model_spec
        runner, discover, resolve = _run_episode, discover_all_scenarios, resolve_model_spec
    reference_raw = REFERENCE.read_bytes()
    reference = json.loads(reference_raw)
    protocol = verify_reference(reference)
    root = default_data_root()
    verify_training_manifest(root, discover_scenarios(root))
    if args.out.is_relative_to(root.resolve()) or args.out.is_relative_to(args.transfer_work):
        raise ValueError("Output must be outside simulator inputs")
    entries = discover(root, [], "all", transfer_work=args.transfer_work)
    if [(e["scenario"], e["source"]) for e in entries] != [
        (r["scenario"], r["source"]) for r in protocol
    ]:
        raise ValueError("Enhanced panel differs from reference")
    raw = {"p8": P8.read_bytes(), "p9": args.checkpoint.read_bytes()}
    frozen_parent(raw["p8"])
    load_saved_p9(raw["p9"])
    frozen = {n: args.out / f"evaluated_{n}.json" for n in raw}
    hashes = {n: hashlib.sha256(v).hexdigest() for n,v in raw.items()}
    for name, path in frozen.items():
        if path.exists():
            if not args.resume or path.read_bytes() != raw[name]:
                raise ValueError("Frozen checkpoint differs or --resume missing")
        else:
            path.write_bytes(raw[name])
    identity = {"checkpoint_sha256": hashes, "runtime": provenance(root, entries),
                "reference_sha256": hashlib.sha256(reference_raw).hexdigest(),
                "seed": 42, "steps": "full"}
    started = time.monotonic()
    all_rows = {}
    with pool_type(args.workers, mp_context=get_context("spawn")) as pool:
        for name, path in frozen.items():
            model = replace(resolve(name), checkpoint=str(path))
            partial = args.out / f"{name}_partial.json"
            rows = []
            if partial.exists():
                if not args.resume:
                    raise ValueError("Use --resume")
                previous = json.loads(partial.read_bytes())
                if previous["identity"] != identity:
                    raise ValueError("Cannot resume with changed inputs")
                rows = previous["rows"]
                validate_replay_rows(rows, protocol, name, complete=False)
            tasks = [(str(root), entry, model, None, 42+i)
                     for i,entry in enumerate(entries) if i >= len(rows)]
            for task, row in zip(tasks, pool.map(runner, tasks), strict=True):
                rows.append({**row, "model": name, "seed": task[-1]})
                validate_replay_rows(rows, protocol, name, complete=False)
                save_json(partial, {"identity": identity, "rows": rows})
                print(name, row["scenario"], row["mean_loss"], flush=True)
            validate_replay_rows(rows, protocol, name)
            all_rows[name] = rows
    if (any(p.read_bytes() != raw[n] for n,p in frozen.items())
            or provenance(root, entries) != identity["runtime"]
            or hashlib.sha256(REFERENCE.read_bytes()).hexdigest() != identity["reference_sha256"]):
        raise ValueError("Evaluation inputs changed during run")
    result = report(reference, all_rows["p8"], all_rows["p9"])
    save_json(args.out / "report.json", {**result, **identity,
                                        "wall_seconds": time.monotonic()-started})
    print(f"P8={result['baseline_loss']:.8f} P9={result['rl_loss']:.8f} "
          f"reduction={result['reduction_vs_p8']:.2%}", flush=True)
    if not result["meets_30_percent"]:
        raise SystemExit(2)


def main():
    from ..common.evaluate_all import DEFAULT_TRANSFER_WORK
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=BEST)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--transfer-work", type=Path, default=DEFAULT_TRANSFER_WORK)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.workers < 1:
        p.error("workers must be positive")
    args.out, args.transfer_work = args.out.resolve(), args.transfer_work.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    with output_writer(args.out / "report.json"):
        if (args.out / "report.json").exists():
            p.error("Choose a new output directory")
        run(args)


if __name__ == "__main__":
    main()
