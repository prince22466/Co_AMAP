"""Reproduce the fixed five-scenario pilot in a fresh directory, one case per process."""
import argparse
import csv
import json
import os
import re
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def read_manifest(path=HERE/"pilot_panel.tsv"):
    with path.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    names = [r["case"] for r in rows]
    if len(set(names)) != len(names) or not all(re.fullmatch(r"[a-zA-Z0-9_-]+", n) for n in names):
        raise ValueError("Unsafe or reused case identifier")
    if not rows or any(r["split"] not in ("train", "holdout") for r in rows):
        raise ValueError("Expected a nonempty manifest of train/holdout cases")
    fit = [r for r in rows if r["split"] == "train"]
    layouts = {r["scenario"].split("/")[0] for r in fit}
    cities = {r["scenario"].split("/")[1].rsplit("_", 1)[0] for r in fit}
    for r in rows:
        layout, strip = r["scenario"].split("/")
        city = strip.rsplit("_", 1)[0]
        if r["split"] == "holdout":
            cohort = (("known layout, unseen city" if city not in cities else "known layout, known city")
                      if layout in layouts else ("unseen layout, known city" if city in cities
                                                 else "unseen layout and city"))
            if not cohort or cohort != r["cohort"]:
                raise ValueError(f"Incorrect cohort in manifest: {r['case']}")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path.cwd())
    p.add_argument("--out", type=Path, required=True, help="new directory")
    p.add_argument("--manifest", type=Path, default=HERE/"pilot_panel.tsv", help="predeclared TSV case table")
    p.add_argument("--safety-details", action="store_true", help="also export worst occupied excursions and first-opening-hour cold/hot counts")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    from environment import snapshot
    (args.out/"environment.json").write_text(json.dumps(snapshot(args.repo), indent=2) + "\n")
    rows = read_manifest(args.manifest)
    collected = []
    for r in rows:
        case_dir = args.out / r["case"]
        cmd = [sys.executable, str(HERE/"collect.py"), "--repo", str(args.repo.resolve()),
               "--scenario", r["scenario"], "--case", r["case"], "--split", r["split"],
               "--start", r["start"], "--seed", r["seed"], "--samples", r["samples"],
               "--probe-steps", "80", "--end-tick", "312", "--out", str(case_dir)]
        if args.safety_details:
            cmd.append("--safety-details")
        subprocess.run(cmd, check=True, env=env)
        collected += [json.loads(line) for line in (case_dir/"pairs.jsonl").read_text().splitlines()]
    (args.out/"pairs.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in collected))


if __name__ == "__main__":
    main()
