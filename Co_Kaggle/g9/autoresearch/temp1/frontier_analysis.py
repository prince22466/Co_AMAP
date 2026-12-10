"""Compare submission 7 with public coordinates and reported leaderboard lengths."""

import csv
import json
import math
from pathlib import Path

from profile_baselines import ROOT, WORK, SIZES, bounds, grid_side, groups, score, side


def load_sides(path):
    return {
        n: min(grid_side(n), side(bounds(tuple(map(float, r)) for r in rows)))
        for n, rows in groups(path)
    }


def main():
    history = WORK / "public" / "nevska_history"
    explorer = WORK / "public" / "nevska_explorer"
    base = load_sides(ROOT / "submissions" / "submission_7.csv")
    public = load_sides(explorer / "public_frontier_packings.csv")
    exact = {}
    with (history / "puzzle_evolution_summary.csv").open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            n = int(row["n"])
            chosen = row["v70_L_full"] or row["v70_L_display"] or row["baseline_v29_L"]
            if chosen and float(chosen) > 0:
                exact[n] = (float(chosen), row["v70_team"], row["v70_date_utc"])
    combined, ideal, rows = {}, {}, []
    for n in SIZES:
        baseline = base.get(n, grid_side(n))
        public_side = public.get(n, grid_side(n))
        record, team, date = exact.get(n, (baseline, "", ""))
        combined[n] = min(baseline, public_side)
        ideal[n] = min(combined[n], record)
        rows.append((n, baseline, public_side, record, (baseline - ideal[n]) / math.sqrt(n),
                     (baseline - combined[n]) / math.sqrt(n), team, date))
    rows.sort(key=lambda t: -t[4])
    with (WORK / "frontier_targets.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["n", "baseline_side", "public_side", "record_side", "record_gain",
                         "public_gain", "record_team", "record_date"])
        writer.writerows(rows)
    print(json.dumps({"baseline": score(base), "public_geometry": score(public),
                      "geometric_merge": score(combined), "records_envelope": score(ideal),
                      "gap_above_records": score(combined) - score(ideal)}, indent=2))
    for row in rows[:25]:
        print(f"{row[0]:4}  L={row[1]:.9f}  record={row[3]:.9f}  gain={row[4]:.9f}  {row[6]}")


if __name__ == "__main__":
    main()
