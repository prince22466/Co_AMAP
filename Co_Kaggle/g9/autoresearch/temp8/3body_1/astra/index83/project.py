"""Counterfactual score leverage from n83 plus integer L-frames, not a real pack."""
import csv
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

from autoresearch.common.metric_v20 import evaluate_single_puzzle, score_puzzle

BASELINE = 22.077132078057012
TARGET = 22.04
SEED = 83
SOURCE_SHA256 = "ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616"
src = Path(sys.argv[1])
assert hashlib.sha256(src.read_bytes()).hexdigest() == SOURCE_SHA256
nominal_side = 9.560534
frame_offset = math.floor(nominal_side)
rungs = {SEED + 2*frame_offset*r + r*r:r for r in range(1000)
         if SEED + 2*frame_offset*r + r*r <= 1000}
rows = defaultdict(list)
with src.open() as f:
    for row in csv.DictReader(f):
        n = int(row["n"])
        if n in rungs:
            rows[n].append(row)
comparators = {}
for n in rungs:
    if n in rows:
        _, official_score, width, reason = evaluate_single_puzzle(n, rows[n])
        assert reason == "ok"
    else:
        width = str(math.ceil(math.sqrt(n)))
        official_score = score_puzzle(n, float(width))
    assert width is not None
    comparators[n] = width, official_score

def gains(side):
    assert math.floor(side) == frame_offset
    out = []
    for n, r in rungs.items():
        width, actual = comparators[n]
        counterfactual_side = side + r
        gain = actual - score_puzzle(n, counterfactual_side)
        if gain > 0:
            out.append({"n": n, "S13_side": width, "projected_side": counterfactual_side,
                        "gain": gain})
    return math.fsum(x["gain"] for x in out), out

# Largest unpadded side, up to floating rounding, for this family alone to cross
# the target if every relevant hypothetical geometry passed all parser routes.
lo, hi = math.sqrt(SEED), nominal_side
assert BASELINE - gains(lo)[0] < TARGET < BASELINE - gains(hi)[0]
for _ in range(48):
    mid = (lo + hi) / 2
    if BASELINE - gains(mid)[0] < TARGET:
        lo = mid
    else:
        hi = mid
gain, parts = gains(nominal_side)
print(json.dumps({"metric": "pinned_v20_score_puzzle", "candidate_was_found": False,
                  "input_sha256": SOURCE_SHA256, "counterfactual_seed_side": nominal_side,
                  "parts": parts, "aggregate_gain": gain, "counterfactual_score": BASELINE-gain,
                  "family_only_target_approximate_critical_side_excluding_clearance": (lo+hi)/2,
                  "critical_active_sizes": [p["n"] for p in gains(lo)[1]]}, indent=2))
