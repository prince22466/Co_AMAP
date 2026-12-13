"""Joint linear contact gate for promising exact longitudinal-strand pairs."""
import argparse, itertools, json, math
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix,csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from .word import axisbanks
from .interval_word import exact_strand,intervals,antichain
from ..ultra_slip.islands import safety
from autoresearch.common.geometry import bounds,side,groups,grid_side
S=Path(__file__).parent
PAD=2e-8
def enumerate_side(L,outer,foot,collar,lim):
    out=[]
    words=[(0,0,0,4),(3,67,0,3),(6,0,14,4),(0,75,0,4)]
    for angle,word,trans,delta in itertools.product(((5,16),(76,243),(2,7)),words,(-.72,-.34,0.,.34,.72),(0.,.45,.95,1.40,1.85) if foot==0 else (-1.85,-1.40,-.95,-.45,0.)):
        T,K,d=exact_strand(L,angle,word,foot,trans,delta)
        J=intervals(T,outer,d,L,foot,collar)
        c,ids,W=antichain(K,J,True)
        if c<8:continue
        rec=dict(tag=[angle,word,trans,delta,foot],T=T[ids],keys=K[ids],d=d,W=W)
        out.append(rec)
    out.sort(key=lambda r:-len(r['T']))
    samples=[]
    seen=set()
    for r in out:
        k=tuple(np.round(np.r_[r['T'].ravel(),r['W'].ravel()],5))
        if k not in seen:
            samples.append(r);seen.add(k)
        if len(samples)>=lim:break
    return samples
def geometry(A,B):
    X,Y=A['T'],B['T'];W,V=A['W'],B['W'];u,v=A['d'],B['d'];n,m=len(X),len(Y)
    angleA=float(X[0,2]);angleB=float(Y[0,2])
    rad=.5*(1+abs(math.cos(angleA-angleB))+abs(math.sin(angleA-angleB)))-PAD
    a=np.array([angleA,angleA+np.pi/2,angleB,angleB+np.pi/2])
    N=np.c_[np.cos(a),np.sin(a)]
    N=np.r_[N,-N]
    a1=N@(-u);b1=N@v
    y=Y[None,:,:2]-X[:,None,:2]
    base=np.einsum('ijk,nk->ijn',y,N)
    need=rad-base
    h1=np.maximum(W[:,0,None]*a1,W[:,1,None]*a1)
    h2=np.maximum(V[:,0,None]*b1,V[:,1,None]*b1)
    l1=np.minimum(W[:,0,None]*a1,W[:,1,None]*a1)
    l2=np.minimum(V[:,0,None]*b1,V[:,1,None]*b1)
    high=h1[:,None,:]+h2[None,:,:]
    low=l1[:,None,:]+l2[None,:,:]
    opts=high>=need-1e-10
    i,j=np.where(~np.any(opts,axis=2))
    E=csr_matrix((np.ones(len(i),dtype=np.int8),(i,j)),shape=(n,m))
    match=maximum_bipartite_matching(E,perm_type='column')
    cap=int(n+m-sum(match>=0))
    return cap,(a1,b1,need,low,opts)
def solve(A,B,needN,data,seconds):
    # n continuous strand shifts, then n binary keep variables, then
    # a binary for each possible cross-face, with guard-relaxed SAT.
    X,Y=A['T'],B['T'];W,V=A['W'],B['W'];k,l=len(X),len(Y);n=k+l
    a,b,w,e,opts=data
    ni=2*n;rows=[];cols=[];coeff=[];lo=[];hi=[]
    def add(cc,dd,lower=-np.inf,upper=np.inf):
        r=len(lo);lo.append(lower);hi.append(upper)
        rows.extend([r]*len(cc));cols.extend(cc);coeff.extend(dd)
    for G,off in ((A,0),(B,k)):
        K=G['keys']
        u,v=np.where((K[:,None,0]<=K[None,:,0])&(K[:,None,1]>=K[None,:,1]))
        for s,t in zip(u,v):
            if s!=t:add([off+s,off+t],[1.,-1.],upper=2e-9)
    for i,j in itertools.product(range(k),range(l)):
        if np.any(e[i,j]>=w[i,j]):continue
        z=[]
        for t in np.flatnonzero(opts[i,j]):
            M=max(0.,w[i,j,t]-e[i,j,t])+1e-10
            add([i,k+j,ni],[a[t],b[t],-M],w[i,j,t]-M)
            z.append(ni);ni+=1
        add([n+i,n+k+j,*z],[1.,1.]+[-1.]*len(z),upper=1.)
    add(list(range(n,2*n)),[1.]*n,lower=needN)
    bds=np.r_[W,V]
    E=coo_matrix((coeff,(rows,cols)),shape=(len(lo),ni)).tocsc()
    out=milp(-np.r_[np.zeros(n),np.ones(n),np.zeros(ni-2*n)],integrality=np.r_[np.zeros(n),np.ones(ni-n)],
             bounds=Bounds(np.r_[bds[:,0]-1e-9,np.zeros(ni-n)],np.r_[bds[:,1]+1e-9,np.ones(ni-n)]),constraints=LinearConstraint(E,lo,hi),options=dict(time_limit=seconds,mip_rel_gap=0.))
    R=dict(status=int(out.status),vars=ni,rows=len(lo),nodes=getattr(out,'mip_node_count',None))
    if out.x is None:return R,None
    keep=out.x[n:2*n]>.5
    p=np.r_[X,Y].copy()
    D=np.r_[np.broadcast_to(A['d'],(k,2)),np.broadcast_to(B['d'],(l,2))]
    p[:,:2]+=out.x[:n,None]*D
    R['count']=int(sum(keep))
    return R,p[keep]
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True)
    a.add_argument('--baseline',type=Path,default=Path('submissions/submission_13.csv'))
    arg=a.parse_args()
    o=Path(arg.out);o.mkdir(parents=True,exist_ok=True)
    base={n:grid_side(n) for n in range(1,1001)}
    for n,r in groups(arg.baseline):
        base[n]=min(base[n],side(bounds([tuple(map(float,x)) for x in r])))
    out=dict(records=[],offers=[])
    for n,L,m,collar in ((108,10.9047,(8,9),1.85),(111,10.9996,(9,8),2.6),(111,10.9996,(8,9),1.85)):
        O=axisbanks(L,*m,True);need=n-len(O)
        A=enumerate_side(L,O,0,collar,46)
        B=enumerate_side(L,O,1,collar,26)+enumerate_side(L,O,2,collar,26)
        model=[];forced=0;paired=0;maxposs=0
        for a,b in itertools.product(A,B):
            if len(a['T'])+len(b['T'])<need:continue
            cap,D=geometry(a,b);paired+=1;maxposs=max(maxposs,cap)
            if cap<need:forced+=1;continue
            model.append((cap,a,b,D))
        R=dict(n=n,L=L,axes=m,eligible=paired,precheck_excluded=forced,best_relaxed_core=maxposs,exact_trials=[],needed=need)
        sol=sorted(model,key=lambda x:-x[0])
        for i,(cap,a,b,D) in enumerate(sol[:36]):
            rec,P=solve(a,b,need,D,1.3)
            rec.update(cap=cap,first=a['tag'],second=b['tag'])
            if P is not None:
                try:
                    v=safety(np.r_[O,P][:n],o/f'candidate_{n}_{len(out["records"])}_{i}.csv',L)
                    rec['witness']=v
                    if v['side']<base[n]-1e-8:out['offers'].append(dict(n=n,verified=v,old=base[n]))
                except AssertionError as E:rec['failed_exact_check']=list(E.args)
            R['exact_trials'].append(rec)
        out['records'].append(R)
        print(n,m,paired,forced,maxposs,len(model),[(k,sum(r['status']==k for r in R['exact_trials'])) for k in (0,1,2)],'offers',len(out['offers']),flush=True)
        (o/'receipt.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
