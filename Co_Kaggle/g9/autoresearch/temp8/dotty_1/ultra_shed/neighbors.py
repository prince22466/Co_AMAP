"""Neighbor marker cuts with continuous support conditioned on retained tilted tiles."""
import argparse, itertools,json,math
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds,LinearConstraint,milp
from scipy.sparse import coo_matrix
from .router import angle,lattice,marks,normals,in_cell,control
S=Path(__file__).parent
def profiles(D,depth):
    nei=D['nei'];P=D['z'];bl=D['blocked']
    good=np.flatnonzero(bl.any(axis=0)&~bl.all(axis=0))
    ret=[]; E=[]
    for depth0 in range(depth+1):
        for a in itertools.combinations(good,depth0):
            keep=~bl[:,a].any(axis=1)
            if not np.any(keep):continue
            u,v=P[keep].min(axis=0),P[keep].max(axis=0)
            row=np.r_[u-3e-8,v+3e-8]
            key=frozenset(int(nei[j]) for j in a)
            dominated=False
            for b,w in zip(ret,E):
                if b.issubset(key) and np.max(abs(w-row))<1e-10:dominated=True;break
            if dominated:continue
            ret.append(key);E.append(row)
    return ret,np.array(E)
def conflict(a,b):
    A,lo=a;B,hi=b
    if not len(A) or not len(B):return []
    dist=np.maximum(hi[None,:,2:]-lo[:,None,:2],lo[:,None,2:]-hi[None,:,:2]).max(axis=2)
    I,J=np.where(dist<1-1e-8)
    if not len(I):return []
    pat=set(A[i]|B[j] for i,j in zip(I,J))
    keep=[]
    for c in sorted(pat,key=lambda c:(len(c),tuple(sorted(c)))):
        if not any(w.issubset(c) for w in keep):keep.append(c)
    return keep
def solve(tilts,P,cuts,seconds,chain_cuts=(),return_x=False):
    nT=len(tilts);K=len(P);rows=[];cols=[];coeff=[];lhs=[];rhs=[]
    def add(cc,dd,upper,lower=-np.inf):
        r=len(lhs);lhs.append(lower);rhs.append(upper)
        rows.extend([r]*len(cc));cols.extend(cc);coeff.extend(dd)
    nv=nT+K
    for i,pat in enumerate(P):
        j=nT+i
        if not pat:add([j],[1.],0.)
        elif len(pat)==1:
            for t in pat[0]:add([j,int(t)],[1.,1.],1.)
        else:
            ids=[]
            for item in pat:
                for t in item:add([nv,int(t)],[1.,1.],1.)
                ids.append(nv);nv+=1
            add([*ids,j],[1.]*len(ids)+[-1.],0.,0.)
    for i,j,S in cuts:
        add([nT+i,nT+j,*sorted(S)],[1.]*(len(S)+2),len(S)+1.)
    for cells,S in chain_cuts:
        v=[nT+i for i in cells]+list(sorted(S))
        add(v,[1.]*len(v),len(v)-1.)
    A=coo_matrix((coeff,(rows,cols)),shape=(len(lhs),nv)).tocsc()
    out=milp(-np.r_[np.ones(nT+K),np.zeros(nv-nT-K)],integrality=np.ones(nv),bounds=Bounds(0.,1.),
             constraints=LinearConstraint(A,lhs,rhs),options=dict(time_limit=seconds,mip_rel_gap=0.))
    dual=getattr(out,'mip_dual_bound',None)
    r=dict(status=int(out.status),upper=(None if dual is None else math.floor(-dual+1e-6)),incumbent=(None if out.x is None else int(sum(out.x[:nT+K]>.5))),variables=nv,rows=len(lhs),node_count=getattr(out,'mip_node_count',None))
    return (r,None if out.x is None else out.x[:nT+K]>.5) if return_x else r
def scan(n,L,R,ph,depth,seconds):
    aa,_,_=angle(*R);T,ij=lattice(L,aa,*R,ph);F,H=normals(aa)
    P=[];caps=[]
    for m in marks(L):
        pat,w,z=in_cell(m,L,T,F,H,True)
        P.append(pat);caps.append(profiles(z,depth))
    k=math.floor(L);res=[];adj=0
    for i in range(k):
        for j in range(k):
            a=i*k+j
            for di,dj in ((1,0),(0,1),(1,1),(1,-1)):
                if 0<=i+di<k and 0<=j+dj<k:
                    b=(i+di)*k+j+dj
                    c=conflict(caps[a],caps[b])
                    if c:adj+=1
                    res.extend((a,b,p) for p in c)
    stat=solve(T,P,res,seconds)
    return dict(n=n,L=L,angle=R,phase=ph,depth=depth,cut_size=len(res),pair_cells=adj,profiles=sum(len(t[0]) for t in caps),**stat)
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True)
    arg=a.parse_args()
    o=Path(arg.out)
    tests=[(5,2.7071088,(1,1),(0.,0.),2,3.),
           (344,18.9906,(1,3),(.50,.10),2,8.),
           (384,19.988,(1,3),(.50,.10),2,8.),
           (344,18.9906,(1,2),(0.,0.),2,8.),
           (384,19.988,(1,2),(0.,0.),2,8.),
           (344,18.9906,(1,1),(0.,0.),2,8.)]
    out=[]
    for R in tests:
        r=scan(*R)
        if R[0]==5:assert r['upper']==5,r
        out.append(r)
        print(r,flush=True)
        o.write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
