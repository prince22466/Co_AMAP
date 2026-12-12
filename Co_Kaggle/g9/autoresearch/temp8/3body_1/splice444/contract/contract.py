"""One guarded and one relaxed fixed-bearing LP on each of two saved cuts."""
import resource
resource.setrlimit(resource.RLIMIT_CPU,(60,60))
import time
import sys
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from material import ensure
from inputs import REGISTRATION,HASH,inputs,decimal
from proof import synthetic
from audit import audit_one, compare

T=.005
LIMIT=10000


def library(z):
    # One row per nearby pair. Supporting directions are in this exact
    # order: owner i then j; +first axis,+second,−first,−second.
    n=len(z)
    i,j=np.array(sorted(cKDTree(z[:,:2]).query_pairs(1.44))).T
    t=z[:,2]
    c,s=np.cos(t),np.sin(t)
    h=(abs(c)+abs(s))*.5
    basis=np.stack((np.c_[c,s],np.c_[-s,c],np.c_[-c,-s],np.c_[s,-c]),axis=1)
    axes=np.concatenate((basis[i],basis[j]),axis=1)
    dot=np.einsum('ijk,ik->ij',axes,z[j,:2]-z[i,:2])
    da=t[i]-t[j]
    g=dot-(.5*(1+abs(np.sin(da))+abs(np.cos(da))))[:,None]
    p=np.arange(len(i))
    pick=g.argmax(1)
    fixed=axes[p,pick]
    relaxed=np.max(g+2*T*abs(axes-fixed[:,None,:]).sum(2),axis=1)
    # Pair rows first, then each tile's right, left, top, bottom walls.
    idx=np.arange(n)
    pairs=np.column_stack((i,j,pick))
    walls=np.column_stack((np.repeat(idx,4),np.full(4*n,-1),np.tile(np.arange(4),n)))
    ids=np.vstack((pairs,walls))
    q=np.arange(len(i),len(ids))
    truewall=(h[:,None]+np.c_[z[:,0],-z[:,0],z[:,1],-z[:,1]]).ravel()
    # A*[d,W]>=b, where W is the whole side, d is a displacement.
    rows=np.r_[np.repeat(p,4),np.repeat(q,2)]
    cols=np.r_[np.c_[2*i,2*i+1,2*j,2*j+1].ravel(),
               np.c_[np.repeat(np.arange(2*n),2),np.full(4*n,2*n)].ravel()]
    vals=np.r_[np.c_[-fixed,fixed].ravel(),np.c_[np.tile([-1,1],2*n),np.full(4*n,.5)].ravel()]
    M=coo_matrix((vals,(rows,cols)),shape=(len(ids),2*n+1)).tocsr()
    guarded=np.r_[2e-8-g[p,pick],truewall+1e-8]
    lower=np.r_[-relaxed,truewall]
    return ids,M,guarded,lower


def solve(z,ids,M,b,lower):
    t=T if lower else T-2e-14 # reserve last decimal at trust limit
    result=linprog(np.r_[np.zeros(2*len(z)),1.],A_ub=-M,b_ub=-b,
             bounds=[(-t,t)]*(2*len(z))+[(0,None)],method='highs-ds',
             options=dict(threads=1,maxiter=LIMIT,primal_feasibility_tolerance=1e-10,
                          dual_feasibility_tolerance=1e-10))
    out=dict(status=int(result.status),message=result.message,nit=int(result.nit))
    if not result.success:
        return out
    out['objective']=float(result.fun)
    out['min_computed_slack']=float((M@result.x-b).min())
    if lower:
        mass=np.rint(np.maximum(0,-result.ineqlin.marginals)*1e12).astype(np.int64)
        out['dual']=np.column_stack((ids[mass>0],mass[mass>0])).tolist()
    else:
        end=z.copy()
        end[:,:2]+=result.x[:-1].reshape(-1,2)
        out['centers']=[r[:2] for r in decimal(end)]
    return out


def main(s13,dest):
    rec=dict(registration=REGISTRATION,stage1=HASH,analytic=synthetic(),arms={})
    def save():
        dest.write_text(json.dumps(rec,indent=2,sort_keys=True)+'\n')
    save()
    print('precheck',rec['analytic'],flush=True)
    stats={}
    for arm,(z,keep,sha) in inputs(s13).items():
        ids,M,guarded,lower=library(z)
        out=rec['arms'][arm]=dict(sha=sha,pairs=len(ids)-4*len(z))
        for mode,b in [('guarded',guarded),('relaxed',lower)]:
            if time.process_time()>=59:
                raise TimeoutError('no CPU left')
            out[mode]=solve(z,ids,M,b,mode=='relaxed')
            save()
            print(arm,mode,{k:v for k,v in out[mode].items() if k not in ('centers','dual')},flush=True)
            if out[mode]['status']==1:
                print('iteration cap, remaining diagnostics unresolved')
                return
        stats[arm]=out['audit']=audit_one(z,keep,out)
        save()
        print(arm,stats[arm],flush=True)
    rec['comparison']=compare(stats)
    save()
    print(rec['comparison'],'process CPU s',time.process_time())


if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]))
