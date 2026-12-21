"""Compare the packed molecular fits from two eigensolver starting-vector seeds."""
import argparse,json
from pathlib import Path
import numpy as np
from quantized_pursuit import PairBasis

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("work",type=Path)
a=p.parse_args()
out={}
for arm in ("stock","cross"):
    with np.load(a.work/arm/"diverse/diagnostic.npz") as x, np.load(a.work/f"seed2-{arm}"/"diverse/diagnostic.npz") as y:
        u,v=x["u"],y["u"]
        b=PairBasis(u.shape[-1])
        z=x["w"].transpose(0,2,1)@b.feature(u)
        zz=y["w"].transpose(0,2,1)@b.feature(v)
        xf=z.reshape(-1,z.shape[-1]);yf=zz.reshape(-1,zz.shape[-1])
        out[arm]={"same_word_table":bool(np.array_equal(x["actual"],y["actual"])),
                  "same_projector_rows":int(np.count_nonzero(np.abs(np.sum(u*v,axis=-1))>1-1.e-10)),
                  "total_rows":u.shape[0]*u.shape[1],
                  "packed_gram_difference":float(np.linalg.norm(xf.T@xf-yf.T@yf))}
print(json.dumps(out,indent=2))
