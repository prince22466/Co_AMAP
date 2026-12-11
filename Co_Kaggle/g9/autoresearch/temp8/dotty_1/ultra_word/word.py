"""Rational balanced-word contact substitutions in a diagonal staircase corridor."""
import argparse, itertools, json, math
from pathlib import Path
from fractions import Fraction
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from autoresearch.common.geometry import bounds,side,groups,grid_side
from ..ultra_slip.islands import safety
from ..ultra_exchange.multi_exchange import gap_pairs
S=Path(__file__).parent
P=4e-8
X=np.array([[1.,0.],[0.,1.]])
def rot_rational(p,q):
    f=Fraction(p,q); c=(1-f*f)/(1+f*f);s=2*f/(1+f*f)
    assert c*c+s*s==1
    return c,s
def build_word(L,pq,word,branch,foot,braid=0):
    # Unit rungs are exactly separated by their common longitudinal normal.
    c,s=rot_rational(*pq)
    a=math.atan2(-float(s),float(c))
    R=np.array([[float(c),-float(s)],[float(s),float(c)]])
    rho=(c-s)/(c+s)
    u=branch/8
    stride,rate,gap,break0,band=word
    advance=(c-s)*Fraction(stride,100)
    j=range(-3,int(L*1.7)+4)
    V=[Fraction(i)+Fraction(gap,100)*(i>=break0) for i in j]
    if rate==0:
        U=[advance*math.floor((rho*v)/advance+Fraction(branch,8)) for v in V]
    else:
        z=Fraction(rate,100)
        U=[advance*math.floor(z*v+Fraction(branch,8)) for v in V]
    # Rung width choice is discrete, actual tiles outside the corridor are
    # removed by exact contacts. V increments by at least 1 at each step.
    slope=Fraction(braid,100)
    assert 2*band*slope<1
    base=np.array([(float(x)+i,float(y-slope*i)) for x,y in zip(U,V) for i in range(-band,band+1)])
    pose=base@R
    if foot==1:pose=L-pose
    elif foot==2:
        pose=L-pose[:,::-1];a=-a
    return np.c_[pose,np.full(len(pose),a)]
def axisbanks(L,m,n,pegs):
    nw=[(.5+i,L-.5-j,0.) for j in range(m) for i in range(m-j)]
    se=[(L-.5-i,.5+j,0.) for j in range(n) for i in range(n-j)]
    if pegs:
        for peg in ((.5,.5,0.),(L-.5,L-.5,0.)):
            if all(max(abs(peg[0]-x),abs(peg[1]-y))>=1+P for x,y,_ in nw+se):nw.append(peg)
    return np.array(nw+se)
def shifts(P0,Q,L,foot,trans,overlap):
    # Test all placing shifts x=y=delta for the given transverse offset.
    p=P0.copy()
    p[:,:2]+=np.array([trans,-trans])
    a=float(p[0,2]);hw=.5*(abs(math.sin(a))+abs(math.cos(a)))
    low=(-1.5 if foot==0 else -1.7);high=(2.65 if foot==0 else 1.65)
    l=np.maximum(low,hw+P-p[:,:2].min(axis=1))
    u=np.minimum(high,L-hw-P-p[:,:2].max(axis=1))
    if foot==0:u=np.minimum(u,(L+overlap-p[:,:2].sum(axis=1))/2)
    if foot!=0:l=np.maximum(l,(L-overlap-p[:,:2].sum(axis=1))/2)
    ok=l<=u
    l,u=l[ok],u[ok];p=p[ok]
    if not len(p):return [],0
    pair=cKDTree(p[:,:2]).sparse_distance_matrix(cKDTree(Q[:,:2]),math.sqrt(2)+max(abs(low),abs(high))*math.sqrt(2)+.001,output_type='coo_matrix')
    i,j=pair.row,pair.col
    dy=p[i,:2]-Q[j,:2]
    c,s=math.cos(a),math.sin(a);axes=np.array([[1.,0.],[0.,1.],[c,s],[-s,c]])
    v=axes.sum(axis=1);proj=dy@axes.T
    z=.5+hw+P
    nz=abs(v)>1e-11;safev=np.where(nz,v,1.)
    z0=(-z-proj)/safev;z1=(z-proj)/safev
    lo=np.max(np.where(nz,np.minimum(z0,z1),-np.inf),axis=1)
    hi=np.min(np.where(nz,np.maximum(z0,z1),np.inf),axis=1)
    m=np.all(nz|(abs(proj)<z),axis=1)&(lo<hi)&(lo<u[i])&(hi>l[i])
    i,lo,hi=i[m],lo[m],hi[m]
    events=np.unique(np.round(np.r_[low,high,l,u,np.maximum(lo,l[i]),np.minimum(hi,u[i])],11))
    E=np.r_[events,(events[:-1]+events[1:])*.5]
    legal=(E[:,None]>=l[None,:]-2e-11)&(E[:,None]<=u[None,:]+2e-11)
    blocked=(E[:,None]>lo[None,:]+2e-11)&(E[:,None]<hi[None,:]-2e-11)
    # Map each (event, blocking axis tile) to the constructed tilted tile.
    r,jj=np.where(blocked)
    legal[r,i[jj]]=False
    c=legal.sum(axis=1)
    rank=np.argsort(-c,kind='stable')
    keep=[];pos=[]
    for t in rank[:max(50,len(rank)//8)]:
        if c[t]<=0:break
        q=p[legal[t]].copy();q[:,:2]+=E[t]
        if all(abs(E[t]-x)>.10 for x in pos):
            keep.append((q,float(E[t])));pos.append(E[t])
        if len(keep)>=3:break
    return keep,len(E)
def combine(A,B,poses=False):
    ep=cKDTree(A[:,:2]).sparse_distance_matrix(cKDTree(B[:,:2]),1.415,output_type='coo_matrix')
    i,j=ep.row,ep.col
    keep=gap_pairs(A[i],B[j])<P
    i,j=i[keep],j[keep]
    graph=csr_matrix((np.ones(len(i),dtype=np.int8),(i,j)),shape=(len(A),len(B)))
    m=maximum_bipartite_matching(graph,perm_type='column')
    c=int(len(A)+len(B)-sum(m>=0))
    if not poses:return c,None
    rev=np.full(len(B),-1)
    for k,j in enumerate(m):
        if j>=0:rev[j]=k
    reachedA=m<0;reachedB=np.zeros(len(B),bool)
    todo=list(np.flatnonzero(reachedA))
    while todo:
        i=todo.pop()
        for j in graph.indices[graph.indptr[i]:graph.indptr[i+1]]:
            if j==m[i] or reachedB[j]:continue
            reachedB[j]=True
            if rev[j]>=0 and not reachedA[rev[j]]:reachedA[rev[j]]=True;todo.append(rev[j])
    p=np.r_[A[reachedA],B[~reachedB]]
    assert len(p)==c
    return c,p
def search(n,L,stairs,pivot,goal,braided=False):
    outer=axisbanks(L,*stairs,goal)
    A=[];B=[];st=0
    angles=[(5,16),(76,243),(2,7),(1,3)]
    words=[(100,0,0,3,2),(100,67,0,3,2),(100,0,17,4,2),(115,0,0,3,2),
           (88,0,0,3,2),(100,67,12,4,2),(100,75,0,4,3)]
    if braided:
        angles=[(5,16),(76,243),(2,7)]
        words=[(100,0,0,3,2),(100,67,0,3,2),(100,0,17,4,2),(100,67,12,4,2)]
    braids=(8,15,20) if braided else (0,)
    for pq,word,b,br in itertools.product(angles,words,(0,3,6),braids):
        for f in (0,1,2):
            x0=build_word(L,pq,word,b,f,br)
            for trans in (-.70,-.34,0.,.34,.70):
                r,z=shifts(x0,outer,L,f,trans,pivot)
                st+=z
                for p,e in r:
                    K=(f,int(len(p)),round(trans,3),pq,word,b,e,br)
                    (A if f==0 else B).append((p,K))
    # Keep diverse highest-population strips, not dozens of near-identical event positions.
    def keep(P):
        z={};q=[]
        for p,k in sorted(P,key=lambda z:-len(z[0])):
            f,n,tr,pq,w,b,e,br=k
            key=f,pq,w,b,br
            if z.setdefault(key,0)>=3:continue
            z[key]+=1;q.append((p,k))
            if len(q)>=150:break
        return q
    a=keep(A);b=keep(B);best=(0,None)
    ct=0
    for p,k in a:
        if len(p)+len(b[0][0])<best[0]:break
        for z,l in b:
            if len(p)+len(z)<best[0]:break
            c,_=combine(p,z);ct+=1
            if c>best[0]:best=(c,(p,k,z,l))
    if best[1] is None: return dict(n=n,L=L,stairs=stairs,pivot=pivot,cap=len(outer),phases=st,paired=ct),outer
    p,k,z,l=best[1];t,w=combine(p,z,True)
    rec=dict(n=n,L=L,stairs=stairs,pegs=goal,pivot=pivot,nominal_outer=len(outer),core=t,cap=len(outer)+t,phases=st,paired=ct,left=k,right=l)
    return rec,np.r_[outer,w]
def control(o):
    # Explicit recursive contact tests: successive exact rational rungs keep
    # their full unit face-normal separation (the staircase can change phase).
    L=5.
    r=build_word(L,(5,16),(100,0,17,3,1),3,0)
    p=r[9:18]
    n=angle=float(p[0,2])
    v=np.array([-math.sin(angle),math.cos(angle)])
    levels=(p[::3,:2]@v)
    assert np.all(np.diff(levels)>=1-2e-12)
    z=safety(p,o/'contact_word9.csv')
    woven=build_word(L,(5,16),(100,0,17,3,1),3,0,17)
    w=safety(woven[9:18],o/'braid_control9.csv')
    core=np.asarray([[0.,0.,np.pi/4]])
    from ..ultra_slip.islands import refill
    H=2+1/math.sqrt(2)+2e-6
    end=refill(core,H,None,0)
    assert len(end)==4
    return dict(word9=z,braid9=w,diagonal5=safety(np.r_[core,end],o/'control5.csv',H))
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True);a.add_argument('--mode',choices=['word','braid'],default='word')
    a.add_argument('--baseline',type=Path,default=Path('submissions/submission_13.csv'))
    arg=a.parse_args()
    o=Path(arg.out);o.mkdir(parents=True,exist_ok=True)
    base={n:grid_side(n) for n in range(1,1001)}
    for n,r in groups(arg.baseline):
        base[n]=min(base[n],side(bounds([tuple(map(float,x)) for x in r])))
    R=dict(control=control(o),records=[],best={},offers=[])
    jobs=((107,10.84671,[(8,9)]),(111,10.9996,[(8,9),(9,9),(7,10),(8,8),(9,8)])) if arg.mode=='word' else ((107,10.84671,[(8,9)]),(108,10.9047,[(8,9),(9,8)]),(111,10.9996,[(8,9),(9,8)]))
    for n,L,stas in jobs:
        for st,pivot in itertools.product(stas,(1.28,2.75) if arg.mode=='word' else (1.76,)):
            rec,p=search(n,L,st,pivot,True,arg.mode=='braid')
            key=str(n)
            print(n,st,pivot,rec['cap'],rec['core'],flush=True)
            if key not in R['best'] or rec['cap']>R['best'][key]['exact']['count']:
                w=safety(p,o/f'best{n}.csv',L);R['best'][key]=dict(recipe=rec,exact=w)
            if len(p)>=n:
                w=safety(p[:n],o/f'candidate{n}.csv',L)
                if w['side']<base[n]-1e-8:
                    R['offers'].append(dict(n=n,verified=w,baseline=base[n]));print('OFFER',w,flush=True)
            R['records'].append(rec)
            (o/'receipt.json').write_text(json.dumps(R,indent=2))
if __name__=='__main__':main()
