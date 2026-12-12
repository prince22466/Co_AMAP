"""Guarded Taylor-dual lower bounds on fixed signed contact neighborhoods."""
import argparse,hashlib,json,math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from autoresearch.common.geometry import groups
from autoresearch.common.score_official import verify
from ..contact_slope import model,normalize,PAD
from .drop import PIN

def checkjob(job):
    ix,p,r=job
    p,W=normalize(np.delete(p,ix,axis=0))
    A,b=model(p,W)
    # Pair signed unit normal rotates by dti; the separation of reference
    # centers is <=1.65. Taylor error of this part <= 1.65*r*r/2+
    # (2*sqrt(2))*r*r. A rotated neighbor corner changes relative angle
    # by at most 2r and has norm sqrt(.5), costing at most sqrt(2)*r*r.
    # A wall vertex remainder is <=sqrt(.5)*r*r/2. Uniform 6r² covers both.
    B=b+PAD+6*r*r+1e-8
    n=p.size
    lo=np.r_[np.full(n,-r),-.1];hi=np.r_[np.full(n,r),.1]
    c=np.r_[np.zeros(n),1.]
    s=linprog(c,A_ub=A,b_ub=B,bounds=list(zip(lo,hi)),method='highs',
              options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not s.success:return dict(drop=ix,radius=r,success=False)
    m=np.minimum(s.ineqlin.marginals,0)
    D=c-A.T@m
    dual=math.fsum((m*B).tolist())+math.fsum(np.minimum(D*lo,D*hi).tolist())
    # Use evaluated nonpositive dual, not the solver's primal objective.
    # Additional guard for arithmetic and canonical decimal conversion.
    return dict(drop=ix,radius=r,success=True,side_lower=W+dual-5e-8,opt=float(W+s.fun),
        active=int(np.sum(m < -1e-8)),stationarity=float(np.max(abs(D))))

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('baseline',type=Path);a.add_argument('out',type=Path);z=a.parse_args()
    assert hashlib.sha256(z.baseline.read_bytes()).hexdigest()==PIN
    R={n:r for n,r in groups(z.baseline)if n in [147,148]}
    p=np.asarray(R[148],float);target=float(verify((147,R[147]))[2])
    with ProcessPoolExecutor(2) as pool:
        out=list(pool.map(checkjob,[(i,p,r)for i in range(len(p))for r in [.004,.008,.012]],chunksize=2))
    stats=[]
    for r in [.004,.008,.012]:
        a=[x['side_lower']for x in out if x['radius']==r and x['success']]
        stats.append(dict(radius=r,worst_lower=min(a),closed=sum(x>target for x in a),solved=len(a)))
    print(stats)
    z.out.write_text(json.dumps(dict(comparator=target,records=out,summary=stats),separators=(',',':'))+'\n')
if __name__=='__main__':main()
