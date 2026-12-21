"""Matched five zero-start PSD sweeps for the canonical or rotated atlas."""
import argparse, json
from pathlib import Path
import numpy as np
from quantized_pursuit import read_target,fit_block
from unlock_sixth import official,sha

def refit(t,f,c,sweeps):
    r,b,p=f.shape
    weights=np.zeros((r,b,c)); x=[np.zeros((c,p)) for _ in range(r)]
    residual=t.copy()
    fit=[]
    for h in range(sweeps):
        for g in (range(r) if h%2==0 else reversed(range(r))):
            residual+=x[g].T@x[g]
            _,weights[g],x[g]=fit_block(residual,f[g],c)
            residual-=x[g].T@x[g]
        fit.append(float(np.linalg.norm(residual)))
    return weights,fit

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("s14",type=Path);p.add_argument("out",type=Path)
    p.add_argument("archive",nargs="+",type=Path)
    a=p.parse_args()
    t,pair,edges=read_target(a.s14)
    rec={}
    for path in a.archive:
        with np.load(path,allow_pickle=False) as dat:
            actual,u,c=dat["actual"],dat["u"],dat["w"].shape[-1]
        w,tr=refit(t,pair.feature(u),c,5)
        e2,uu=official(actual,w,pair,edges,u.shape[1])
        np.testing.assert_allclose(uu,u,rtol=0.,atol=2e-14)
        np.testing.assert_allclose(e2,tr[-1],rtol=0.,atol=2e-9)
        rec[path.stem]=dict(input_sha256=sha(path),exact_after_five_zero_start_refit_e2_ha=e2,trace=tr)
        print(path.stem,rec[path.stem],flush=True)
    a.out.write_text(json.dumps(rec,indent=2)+"\n")

if __name__=="__main__":main()
