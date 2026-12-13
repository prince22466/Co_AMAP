"""Bounded asymmetric transfer. Keep the 3 core quadrants and the outer A layer fixed; only add alternative poses in the fourth core quadrant. Every tile remains optional. Solve the full finite conflict graph."""
import itertools,json,sys,time
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix
from scipy.stats import qmc
from scipy.spatial import cKDTree
from .core_transfer import S,R
from .transfer import gate
from ..vacancy_relax import repair_uniform,check

def banks(L,a,t):
    d=(L/2.-.5)%1
    A=np.array([[L/2-.5-i,L/2-.5-j] for i in range(int(L)) for j in range(int(L)) if min(L/2.-.5-i,L/2.-.5-j)>=-1e-12 and (d>=.5 or L/2.-.5-i>=.5)])
    ij=np.array(list(itertools.product(range(int(L)),repeat=2)))+[t,1-t]
    p=ij@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    wh=(np.cos(a)+np.sin(a))/2
    B=p[np.max(abs(p),axis=1)<=L/2-wh+1e-10]
    fixed=np.vstack([np.r_[np.c_[A@np.linalg.matrix_power(R,k),np.zeros(len(A))],np.c_[B@np.linalg.matrix_power(R,k),np.full(len(B),a)]] for k in range(4)])
    return fixed,ij
def alternative(z,ij,L,a):
    da,curve,dx,dy=z
    v=ij+np.array([dx,dy])
    radius=np.sqrt(np.sum(v*v,axis=1))/(L/2)
    ang=a+da+curve*(radius-.70)**2
    c,s=np.cos(ang),np.sin(ang)
    p=np.c_[c*v[:,0]-s*v[:,1],s*v[:,0]+c*v[:,1],ang]
    w=.5*(abs(s)+abs(c))
    return p[np.max(np.abs(p[:,:2]),axis=1)+w<L/2+1e-10]
def solve(pool):
    p=np.unique(np.round(pool,12),axis=0)
    # Pair-exact separating axis test at sampled poses, including within the changed arm.
    i,j=cKDTree(p[:,:2]).query_pairs(1.415,output_type='ndarray').T
    D=p[j,:2]-p[i,:2];a,b=p[i,2],p[j,2]
    dx,dy=D.T
    gap=np.maximum.reduce((abs(dx*np.cos(a)+dy*np.sin(a)),abs(-dx*np.sin(a)+dy*np.cos(a)),abs(dx*np.cos(b)+dy*np.sin(b)),abs(-dx*np.sin(b)+dy*np.cos(b))))-.5*(1+abs(np.sin(a-b))+abs(np.cos(a-b)))
    ii,jj=i[gap< -1.5e-10],j[gap< -1.5e-10]
    row=np.arange(len(ii))
    H=coo_matrix((np.ones(len(ii)*2),(np.r_[row,row],np.r_[ii,jj])),shape=(len(ii),len(p))).tocsc()
    out=milp(-np.ones(len(p)),integrality=np.ones(len(p)),bounds=Bounds(0.,1.),constraints=LinearConstraint(H,-np.inf,1.),options=dict(mip_rel_gap=0.,time_limit=2.))
    if out.x is None:return None,None,None
    return p[out.x>.5],out.status,float(-out.mip_dual_bound)
def run(target=72,bits=8):
    base=next(r for r in json.loads((S/'phase_receipt.json').read_text()) if r['target']==target)
    L,a,t=base['params'];fixed,ij=banks(L,a,t)
    # Freeze all three other arms, original (unmodified) poses in the fourth remain optional.
    basepack,bstat,bub=solve(fixed);assert len(basepack)==base['best'] and bstat==0
    H=qmc.Sobol(d=4,scramble=True,seed=532721).random_base2(bits)
    candidates=(2*H-1)*[.75,.65,.95,.95]
    candidates=np.r_[[[0,0,0,0]],candidates]
    best=[0,None,None];closed=0;hist={};maxu=0;start=time.time()
    for i,z in enumerate(candidates):
        alt=alternative(z,ij,L,a)
        p,s,u=solve(np.vstack([fixed,alt]));maxu=max(maxu,u or 0)
        if p is None:continue
        n=len(p);hist[n]=hist.get(n,0)+1;closed+=(s==0 and abs(n-u)<1e-4)
        if n>best[0]:
            q,approx=repair_uniform(p);rows,span=check(q)
            if rows:
                best=[n,float(span),dict(trial=i,delta=z.tolist(),gate=gate(n,rows,'arm_'+str(target)+'.csv'))]
                print('new',target,n,span,z,flush=True)
    receipt=dict(target=target,side_limit=L,unchanged_count=len(basepack),best=best,trials=len(candidates),closed=int(closed),maximum_pool_bound=maxu,histogram=hist,seconds=time.time()-start)
    (S/('arm_'+str(target)+'.json')).write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 72)
