"""Emit and independently test a selected fixed-FeMoCo atlas lookup."""
import argparse, json
from pathlib import Path
import numpy as np
from unlock_sixth import emit

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("archive",type=Path);p.add_argument("receipt",type=Path);p.add_argument("out",type=Path)
a=p.parse_args()
r=json.loads(a.receipt.read_text())
with np.load(a.archive,allow_pickle=False) as d:words=d["actual"]
print(json.dumps(emit(words,r["best_resource_scenario"],a.out,True)))
