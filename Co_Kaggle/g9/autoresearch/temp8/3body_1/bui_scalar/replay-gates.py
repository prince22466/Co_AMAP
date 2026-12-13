"""Replay the released exact nanounit gate tables, without source packing data."""
import csv
import hashlib
import json
from pathlib import Path
from check import scan, M, NANO

here = Path(__file__).parent
data = (here / "bui-gates-widths.csv").read_bytes()
assert hashlib.sha256(data).hexdigest() == "bae9b89f3d2289de0ab9732e8cbb0cc498602b03014ab69d70fde2a813b36dc1"
rows = list(csv.DictReader(data.decode().splitlines()))
assert len(rows) == len({row["n"] for row in rows}) == 959
receipt = json.loads((here / "receipt.json").read_text())
for source in ("s9", "s13"):
    gates = {int(r["n"]): int(r[source.upper() + "_width_nanounits"]) * (M // NANO) for r in rows}
    assert scan(gates) == receipt[source]
print("Both sets of 8,826 finite (n,q) gates replayed.")
