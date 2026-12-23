"""Reproduce the fixed five-scenario pilot in a fresh directory, one case per process."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def read_manifest():
    with (HERE/"pilot_panel.tsv").open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    fit = [r for r in rows if r["split"] == "train"]
    layouts = {r["scenario"].split("/")[0] for r in fit}
    cities = {r["scenario"].split("/")[1].rsplit("_", 1)[0] for r in fit}
    for r in rows:
        layout, strip = r["scenario"].split("/")
        city = strip.rsplit("_", 1)[0]
        if r["split"] == "holdout":
            cohort = (("known layout, unseen city" if city not in cities else None)
                      if layout in layouts else ("unseen layout, known city" if city in cities
                                                 else "unseen layout and city"))
            if not cohort or cohort != r["cohort"]:
                raise ValueError(f"Incorrect cohort in manifest: {r['case']}")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path.cwd())
    p.add_argument("--out", type=Path, required=True, help="new directory")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    rows = read_manifest()
    collected = []
    for r in rows:
        case_dir = args.out / r["case"]
        cmd = [sys.executable, str(HERE/"collect.py"), "--repo", str(args.repo.resolve()),
               "--scenario", r["scenario"], "--case", r["case"], "--split", r["split"],
               "--start", r["start"], "--seed", r["seed"], "--samples", r["samples"],
               "--probe-steps", "80", "--end-tick", "312", "--out", str(case_dir)]
        subprocess.run(cmd, check=True, env=env)
        collected += [json.loads(line) for line in (case_dir/"pairs.jsonl").read_text().splitlines()]
    (args.out/"pairs.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in collected))


if __name__ == "__main__":
    main()
