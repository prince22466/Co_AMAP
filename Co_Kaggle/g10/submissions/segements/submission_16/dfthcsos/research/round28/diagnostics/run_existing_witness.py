"""Run the previous group witness on a candidate-specific orbital tree."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from quantized_pursuit import read_target
from group_witness import witness

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("s14",type=Path);p.add_argument("archive",type=Path)
p.add_argument("out",type=Path);p.add_argument("--sweeps",type=int,default=4)
a=p.parse_args()
H,pair,_=read_target(a.s14)
d=np.load(a.archive,allow_pickle=False)
r,b,c=d["w"].shape
words=d["angle_words"] if "angle_words" in d else d["actual"]
u=reconstruct_u_vectors(words[pair.n:]/(1<<(int(d["bits"])-1)),d["tree_edges"]).reshape(r,b,pair.n)
np.testing.assert_allclose(u,d["u"],rtol=0.,atol=5.e-14)
g=pair.feature(u).reshape(r,b,-1)
x=(d["w"].transpose(0,2,1)@g).reshape(r*c,-1)
got=witness(H,g,a.sweeps)
got.update(archive_sha256=hashlib.sha256(a.archive.read_bytes()).hexdigest(),
           s14_sha256=hashlib.sha256(a.s14.read_bytes()).hexdigest(),shape=[r,b,c],
           fitted_E2_Ha=float(np.linalg.norm(H-x.T@x)))
assert got["combined_floor_Ha"]<=got["fitted_E2_Ha"]+2.e-8
a.out.write_text(json.dumps(got,indent=2)+"\n")
print(got["combined_floor_Ha"],flush=True)
