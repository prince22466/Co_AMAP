"""Run a single historical case shard or assemble its verified full-panel report."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .benchmark import (
    cases,
    default_data_root,
    panel_digest,
    prepare,
    replay,
    save_json,
    score_report,
    simulator_working_directory,
)

VERSIONS = (33, 34, 35, 36, 37)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--case", type=int)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = default_data_root()
    sys.path.insert(0, str(root))
    work = args.work.resolve()
    paths = cases(work)
    if args.case is not None:
        if not 0 <= args.case < len(paths) or work.is_relative_to(root):
            parser.error("Use a valid case index and an external work directory")
        case = paths[args.case]
        if case.is_relative_to(work):
            with simulator_working_directory(root):
                prepare(work, only=case)
        jobs = [(v, case, 42 + args.case) for v in VERSIONS]
        with ProcessPoolExecutor(args.workers) as pool:
            rows = list(pool.map(replay, jobs))
        save_json(
            args.out / f"case-{args.case}.json",
            {"panel_sha256": panel_digest(), "episodes": rows},
        )
        return
    if not args.ledger:
        parser.error("Supply --ledger when assembling shards")
    rows = []
    for i, path in enumerate(paths):
        shard = json.loads((args.out / f"case-{i}.json").read_text())
        expected = "/".join(path.parts[-2:])
        actual = shard["episodes"]
        if (
            shard["panel_sha256"] != panel_digest()
            or sorted(r["version"] for r in actual) != list(VERSIONS)
            or any(
                r["scenario"] != expected
                or r["seed"] != 42 + i
                or r["steps"] not in (8640, 8641)
                for r in actual
            )
        ):
            raise ValueError(f"Invalid shard for {expected}")
        rows.extend(actual)
    save_json(args.out / "historical.json", score_report(rows, args.ledger.read_text()))


if __name__ == "__main__":
    main()
