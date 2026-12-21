"""Exact dirty-word XOR and undo check on a saved factorial table."""
import argparse
from pathlib import Path
import numpy as np
from dfthcsos.example_submission.angle_k_reference_circuit import batch_deltas
from prefix_dfs import build_cached_prefix
from check_words import check

a=argparse.ArgumentParser(description=__doc__)
a.add_argument("archive",type=Path)
a.add_argument("out",type=Path)
p=a.parse_args()
p.out.mkdir()
with np.load(p.archive,allow_pickle=False) as d:
    words=d["actual"]
    bits=int(d["bits"])
np.savez_compressed(p.out/"submission.npz",angle_words=words)
for slot,w in enumerate(batch_deltas(words,7)):
    c=build_cached_prefix(w,bits,6,0,compress_output=True)
    c.to_file(p.out/f"angle_k_{slot}.kmb",format="kmb")
check(p.out,seed=90347)
