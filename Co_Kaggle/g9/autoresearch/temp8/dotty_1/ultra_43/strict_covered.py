"""Complete strict atlas targets with a different finite ILP: exact clique constraints for the axis filler bank."""
import argparse,json,math,io
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix
from scipy.stats import qmc
from . import atlas as a
S=Path(__file__).parent
def solve(p,i,j,k):
    n=len(p);x,y=p[:,:2].T
    X=[(x<=u+1e-12)&(x>u-1+2e-8+2e-12) for u in np.unique(x)]
    Y=[(y<=u+1e-12)&(y>u-1+2e-8+2e-12) for u in np.unique(y)]
    groups=[tuple(np.flatnonzero(c&d)) for c in X for d in Y if sum(c&d)>1]
    cliq=list(set(groups))
    picked=set()
    for g in cliq:
        for i0 in range(len(g)):
            for j0 in range(i0+1,len(g)):picked.add((g[i0],g[j0]))
    cliq.extend((int(u),int(v)) for u,v in zip(i,j) if (int(u),int(v)) not in picked)
    rows=np.repeat(np.arange(len(cliq)),[len(g) for g in cliq]);cols=np.concatenate(cliq)
    H=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(cliq),n)).tocsc()
    out=milp(-np.ones(n),integrality=np.ones(n),bounds=Bounds(0.,1.),
             constraints=LinearConstraint(H,-np.inf,1.),options=dict(mip_rel_gap=0.,time_limit=.40))
    lb=int(sum(out.x>.5)) if out.x is not None else -1
    ub=getattr(out,'mip_dual_bound',None)
    return dict(lb=lb,ub=None if ub is None else -float(ub),status=int(out.status),needed=k,closed=bool(ub is not None and -float(ub)<k-1e-6)),p[out.x>.5] if out.x is not None else None
def main():
    src=json.loads((S/'strict_bound.json').read_text())
    L=src['box'];lib=a.polyominoes()
    cand=qmc.Sobol(d=10,scramble=True,seed=433253).random_base2(12)
    shapes=[]
    for ang in np.linspace(np.pi/4-.08,np.pi/4+.08,13):
        for name in ('box44','box54','bevel54','lug54','step53','corner53','diamond12'):
            v=a.tl(lib[name],0,L,(.5,.5),ang,False,None)
            if v is not None:shapes.append((v,name+'-center'))
    shapes.extend(a.arm(i,u,lib,L) for i,u in enumerate(cand))
    base=a.bank(L);i,j=a.graph(base,0.)
    results=[]
    for ix,name,c in src['unresolved']:
        p,n0=shapes[ix]
        assert name==n0
        q,ii,jj=a.prefilt(base,i,j,np.min(a.gap(base,p),axis=1)>=-2e-8)
        r,f=solve(q,ii,jj,43-len(p));r.update(index=ix,shape=name,count=len(p))
        if f is not None and r['lb']>=43-len(p):
            r['candidate']=a.proof(np.r_[p,f],S/f'covered_{ix}.csv')
        results.append(r)
    ans=dict(previous_closed=src['closed'],new_closed=sum(r['closed'] for r in results),total_tested=src['closed']+len(results),remaining=sum(not r['closed'] and 'candidate' not in r for r in results),offers=[r for r in results if 'candidate' in r],max_found=max(src['max_found'],max((r['count']+r['lb'] for r in results),default=0)),details=results)
    (S/'strict_covered.json').write_text(json.dumps(ans,indent=2))
    print(json.dumps({k:v for k,v in ans.items() if k!='details'}),flush=True)
if __name__=='__main__':main()
