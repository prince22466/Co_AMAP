"""Matched rank refits on the exact R14 six-bit FeMoCo geometry."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from fixed_geometry_rank import fit
from quantized_pursuit import read_target
from unlock_sixth import bill

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('s14',type=Path);p.add_argument('seed',type=Path);p.add_argument('receipt',type=Path)
    p.add_argument('--sweeps',type=int,default=5)
    a=p.parse_args()
    t,pair,edges=read_target(a.s14)
    with np.load(a.seed,allow_pickle=False) as dat: d=dict(dat)
    r,b,c0=d['w'].shape
    actual=d['actual']
    assert int(d['bits'])==6
    u=reconstruct_u_vectors(actual[pair.n:]/32,edges).reshape(r,b,-1)
    np.testing.assert_allclose(u,d['u'],atol=5e-14,rtol=0.)
    f=pair.feature(u)
    out=dict(archive_sha256=sha(a.seed),s14_sha256=sha(a.s14),sweeps=a.sweeps,rows=[])
    for c in (10,11,12,16,23):
        w,trace=fit(t,pair,u,d['w'],c,a.sweeps)
        x=w.transpose(0,2,1)@f
        storage_ranks=[int(np.linalg.matrix_rank(z,tol=1e-10)) for z in x]
        row=dict(C=c,rank_cap=r*c,stored_rank_sum=sum(storage_ranks),stored_ranks=storage_ranks,
          exact_E2_ha=trace[-1],trace_ha=trace,resources=bill(actual,(r,b,c)))
        print(c,trace[-1],sum(storage_ranks),flush=True)
        out['rows'].append(row)
        a.receipt.write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
