"""Optional S13 literal v20 scalar verification only. No candidate geometry."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

source = Path(sys.argv[1])
expected = "ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616"
if sha256(source.read_bytes()).hexdigest() != expected:
    raise ArithmeticError("Unexpected baseline")
from autoresearch.common.metric_v20 import evaluate_single_puzzle, METRIC_VERSION
groups = {446: [], 462: [], 463: []}
with source.open() as stream:
    for row in csv.DictReader(stream):
        n = int(row["n"])
        if n > 463:
            break
        if n in groups:
            groups[n].append({k:row[k] for k in ("square_id","x","y","angle")})
sides = {}
for n, group in groups.items():
    i, _, side, status = evaluate_single_puzzle(n, group)
    if i != n or status != "ok" or len(group) != n:
        raise ArithmeticError("Baseline verification failed")
    sides[n] = str(side)
print(json.dumps({"sha256":expected, "v":METRIC_VERSION,"sides":sides}, indent=2))
