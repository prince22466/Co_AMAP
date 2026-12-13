"""Screen each submitted group for a shorter box by rigid whole-layout rotation."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from autoresearch.common.geometry import groups, save_candidates
from autoresearch.common.score_official import file_hash
from autoresearch.temp4.tighten_roundtrip import evaluate_transports
from autoresearch.temp6.screen import orientation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    candidates, trials, count = {}, [], 0
    for n, rows in groups(args.baseline):
        count += 1
        if n < 2:
            continue
        old_side, new_side, angle = orientation(rows)
        if old_side-new_side < 1e-8:
            continue
        x, y, tile_angle = np.asarray(rows, dtype=float).T
        centers = x+1j*y
        centers = (centers-centers.mean())*np.exp(1j*angle)*(1+1e-10)
        offered = list(zip(map(str, centers.real), map(str, centers.imag),
                           map(str, tile_angle+angle), strict=True))
        checks = evaluate_transports(n, offered)
        valid = all(q["side"] is not None for q in checks.values())
        worst = max(float(q["side"]) for q in checks.values()) if valid else math.inf
        gain = (old_side-worst)/math.sqrt(n) if worst < old_side else 0
        if gain > 0:
            candidates[n] = offered
        trials.append({"n": n, "before": old_side, "predicted_side": new_side,
                       "angle": angle, "checks": checks, "conservative_estimated_gain": gain})
    if candidates:
        save_candidates(args.output/"rotation_groups.csv", candidates)
    result = {"baseline_sha256": file_hash(args.baseline), "screened_groups": count,
              "accepted_groups": len(candidates), "trials": trials,
              "estimated_conservative_gain": math.fsum(t["conservative_estimated_gain"] for t in trials)}
    text = json.dumps(result, indent=2)+"\n"
    (args.output/"rotation_receipt.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
