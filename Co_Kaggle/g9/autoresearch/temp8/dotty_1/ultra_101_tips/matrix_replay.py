"""Recheck frozen feasible integer vector, then reproduce solver status."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import csc_matrix

def main():
    q=argparse.ArgumentParser();q.add_argument('matrix',type=Path);q.add_argument('--disp',action='store_true');o=q.parse_args()
    z=np.load(o.matrix,allow_pickle=False)
    M=csc_matrix((z['data'],z['indices'],z['indptr']),shape=tuple(z['shape']))
    x=z['x'];h=z['high'];a=z['lower'];b=z['upper'];v=M@x
    assert M.dtype==x.dtype==np.int64
    assert np.all(x>=0) and np.all(x<=h) and np.all(a<=v) and np.all(v<=b)
    assert np.all(a[np.isfinite(a)]==np.rint(a[np.isfinite(a)])) and np.all(b==np.rint(b))
    R=dict(scipy=scipy.__version__,highs_log_version='1.8.0, 222cce7 (see --disp)',
           sha256=hashlib.sha256(o.matrix.read_bytes()).hexdigest(),rows=M.shape[0],cols=M.shape[1],
           nnz=M.nnz,planted_nonzero=int((x!=0).sum()),verified_by_exact_int64=True,solver=[])
    for p in (True,False):
        opts=dict(time_limit=2.5,mip_rel_gap=0.,presolve=p,disp=o.disp)
        r=milp(np.zeros(len(h)),integrality=np.ones(len(h)),bounds=Bounds(np.zeros(len(h)),h),
               constraints=LinearConstraint(M,a,b),options=opts)
        R['solver'].append(dict(options=opts,status=r.status,message=r.message))
    print(json.dumps(R,indent=2))
if __name__=='__main__':main()
