"""Diagnose local channel truncation versus cross-group rank overlap."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from quantized_pursuit import read_target


def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("s14",type=Path);q.add_argument("out",type=Path)
    q.add_argument("inputs",nargs="+",type=Path)
    a=q.parse_args()
    t,p,_=read_target(a.s14)
    out={}
    for path in a.inputs:
        with np.load(path,allow_pickle=False) as d:
            f=p.feature(d["u"])
            w=d["w"]; x=w.transpose(0,2,1)@f
        local=np.linalg.matrix_rank(f,tol=1.e-10)
        assigned=np.linalg.matrix_rank(x,tol=1.e-10)
        out[hashlib.sha256(path.read_bytes()).hexdigest()]=dict(
            name=path.parent.name,geometry_ranks=local.tolist(),fit_ranks=assigned.tolist(),
            sum_local_caps=int(np.minimum(local,w.shape[-1]).sum()),sum_local_fit=int(assigned.sum()),
            assembled_rank=int(np.linalg.matrix_rank(x.reshape(-1,len(t)),tol=1.e-10)))
    a.out.write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":
    main()
