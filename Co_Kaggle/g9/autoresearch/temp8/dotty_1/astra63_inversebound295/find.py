"""Find a dual weight list; not invoked in proof replay."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from geometry295 import *
import numpy as np
from scipy import sparse,optimize
import sys
def build():
    canon=np.min(np.array(images),axis=0)
    _,idx=np.unique(canon,return_inverse=True)
    obj=np.bincount(idx,weights=np.array(weights)/1000)
    reps={}
    def add(i,j,d):
        a=clique(i,j,d)
        key=tuple(sorted(idx[a]))
        reps.setdefault(key,(i,j,d))
    for i in range(L-2):
        for j in range(L-2):
            add(i,j,-1)
    for d in range(K):
        if canon[d]!=d:continue
        poss=set()
        for i in range(L):
            for j in range(L):
                if clash(d,i,j):
                    poss.update((x,y)for x in range(max(0,i-2),min(L-2,i+1))
                                     for y in range(max(0,j-2),min(L-2,j+1)))
        for i,j in sorted(poss): add(i,j,d)
    rr=[];cc=[]
    for i,t in enumerate(reps):
        rr.extend([i]*len(t));cc.extend(t)
    E=sparse.coo_matrix((np.ones(len(rr)),(rr,cc)),shape=(len(reps),len(obj))).tocsr()
    r=optimize.linprog(-obj,A_ub=E,b_ub=np.ones(len(reps)),bounds=(0,None),method='highs-ipm',options={'threads':1})
    assert r.success
    print('search objective',-r.fun)
    denom=10**9
    for extra in [0,2,10,50,100]:
        share=[[*row,int(np.ceil(y*denom))+extra]for row,y in zip(reps.values(),-r.ineqlin.marginals)if y>1e-10]
        outcome=dict(denom=denom,cliques=share)
        try:report=dual(outcome)
        except AssertionError:continue
        print(report);return outcome
    raise RuntimeError('No verified dual; the floating objective alone is not a certificate.')
if __name__=='__main__':
    dst=Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).with_name('dual.json')
    dst.write_text(json.dumps(build(),separators=(',',':'))+'\n')
