"""Joint choose both analytic legs while rigorously upper-bounding arbitrary upright fill."""
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_array
from .elbow import (L,E,PAD,V20,core,leg,transpose,
    construct,marker_shape,cross_edges,slice_matrix,strikes,bank,intra,verts,validate,fold)

def solve(C,A,B):
    F=np.r_[A,B];n=len(F);M=marker_shape(C,L).any(axis=0)
    free=np.flatnonzero(~M);nf=len(free);nx=n+nf
    i,j=cross_edges(A,B,threshold=-2*E)
    k,l=np.nonzero(marker_shape(F,L)[:,free])
    u=np.r_[i,k];v=np.r_[len(A)+j,n+l]
    idx=np.arange(len(u))
    M=coo_array((np.ones(2*len(idx)),(np.r_[idx,idx],np.r_[u,v])),shape=(len(idx),nx)).toarray()
    X=strikes(L)
    indices=np.c_[free//15,free%15]
    A0=[];b0=[]
    for ax in (0,1):
        A1=slice_matrix(F,X,ax)
        t=slice_matrix(C,X,ax).sum(axis=1)
        for k in range(15):
            A0.append(np.r_[A1[k],indices[:,ax]==k]);b0.append(L-t[k]+10*E)
    a=fold(F[:,2]);h=np.cos(a)+np.sin(a)
    c=(h-1)/(h+1)
    A0.append(np.r_[1-c,np.ones(nf)])
    b0.append(15*L-len(C)+10*E)
    G=np.r_[M,np.array(A0)]
    rhs=np.r_[np.ones(len(M)),b0]
    T=milp(-np.ones(nx),integrality=np.ones(nx),bounds=Bounds(0,1),
           constraints=LinearConstraint(G,-np.inf,rhs),
           options=dict(time_limit=.48,mip_rel_gap=0.))
    dual=getattr(T,'mip_dual_bound',None)
    ub=nx if dual is None or not np.isfinite(dual) else int(np.floor(-dual+5e-6))
    answer=dict(cap=len(C)+ub,status=int(T.status),dual=None if dual is None or not np.isfinite(dual) else float(dual),
                message=str(T.message),conflict_rows=len(M),tilt_atoms=n,
                chosen=None if T.x is None else int(np.sum(T.x[:n]>.5)))
    return answer,None if T.x is None else np.r_[C,F[T.x[:n]>.5]]

def tag(r):return str([r['bands'],r['phase'],r['hand']])

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('primary',type=Path);a.add_argument('out',type=Path)
    args=a.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    R=json.loads((args.primary/'report.json').read_text())
    D={tag(r):(r,A,B,C) for r,A,B,C,_,_ in construct(L)}
    assert len(D)==R['tags']
    T=[]
    for r in R['all']:
        score=max(c[1] for c in r['clips'])
        if score==242:T.append((tag(r),score))
    for r in R['matches']:
        if r['actual']['shared_elbow']>=237:T.append((tag(r),max(c[1] for c in r['upper'])))
    p_ids={(r[0],r[1]) for r in T}
    for r in R['all'][:13]:p_ids.add((tag(r),max(c[1] for c in r['clips'])))
    arr=sorted(p_ids,key=lambda r:(-r[1],r[0]))
    output=dict(width=L,official=V20,records=[],best=None)
    for i,(e,s) in enumerate(arr):
        r,A,B,C=D[e]
        result,F=solve(C,A,B)
        result.update(profile=e,fixed_matching_cap=s)
        if F is not None and intra(F)>2e-8:
            H=bank(F,L,*r['anchor'],936242+i,tries=61)
            result['actual']=len(H)
            if output['best'] is None or len(H)>output['best']['n']:
                w=validate(out,H,len(H),L);w.update(index=i);output['best']=w
        output['records'].append(result)
        print(i,s,result['cap'],result.get('actual'),result['status'],flush=True)
        (out/'report.json').write_text(json.dumps(output,separators=(',',':'))+'\n')
        if result.get('actual',0)>=242:break

if __name__=='__main__':main()
