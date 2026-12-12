"""n456: continuous necessary physical separator test. Run in temp8."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,sys,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20

W=21.841667192843801
L=21.846667192843801
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
source_csv=next(p for p in (Path("submission_13.csv"),Path("submissions/submission_13.csv")) if p.is_file())
assert all(sha(source_csv if k=="submission_13.csv" else k)==v for k,v in pins.items())
raw=[[r[k]for k in('x','y','angle')]for r in csv.DictReader(open(source_csv))if r['n']=='456']
A=np.asarray(raw,float)

assert len(A)==456
A[:,:2]-=verts(A).min((0,1))
A[:,2]=(A[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
N=len(A)
np.set_printoptions(precision=6,suppress=True,linewidth=150)
assert abs(verts(A).max()-L)<1e-10

spans=verts(A).max((0,1))
A[:,:2]-=spans/2
groups=((440,445),(135,149),(434,441),(151,165))
U=[u for pair in groups for u in pair]

from itertools import product
from fractions import Fraction as F

import math
K=10**11
T=2**35
WKEEP=2184666719285 # rounded upwards
WDIAG=2184566719285
WMAT=2184166719285
D=K//20+2  # move and rounding outward
SIDE=K-100 # common inner proxy side for aligned posts, fixed tilted
FIRST=(440,149,434,165)
MATCH=(440,445,135,149)
def rat(t,b,size):
    return b*b-t*t,2*b*t,b*b+t*t,size
def proxy(lo,hi):
    return rat(lo+hi,2*T,K*T//(T+hi-lo))
FLAT=rat(0,1,SIDE)
theta=A[440,2]
TILT=rat(round(math.tan(theta/2)*T),T,SIDE)
links=[(435,440,445,454),(120,135,149,152),(431,434,441,442),(136,165,151,169)]
postcounts=((19,2),(1,19)),((18,3),(2,18))
def chains(r):
    a,_,_,b=links[r]
    sg=1-2*(r%2)
    result=[]
    for t,axis,u in [(a,0,1),(a,1,1),(b,0,-1),(b,1,-1)]:
        ids=np.flatnonzero((abs(A[:,1-axis]-A[t,1-axis])<.15)&(abs(A[:,2])<.01)&(u*sg*(A[:,axis]-A[t,axis])<=1e-6))
        ids=ids[np.argsort(u*sg*A[ids,axis])]
        assert ids[-1]==t and len(ids)==postcounts[r//2][int(u<0)][axis]
        assert max(abs(A[ids,2]))<1e-12
        if len(ids)>1:
            assert max(abs(np.diff(A[ids,1-axis])))+.101<SIDE/K
            assert min(u*sg*np.diff(A[ids,axis]))>.101
        result.append(ids.tolist())
    return result
def coord(t,r):
    return [round(float(z)*K)*(1-2*(r%2)) for z in A[t,:2]]
def box(t,r):
    x,y=coord(t,r)
    return (x-D,y-D,x+D,y+D)
def scopes(r,w):
    a,x,y,b=links[r]
    P,Q=box(a,r),box(b,r)
    nl,nr=postcounts[r//2]
    P=tuple(max(P[i],((2*nl[i]-1)*SIDE-w)//2)if i<2 else P[i] for i in range(4))
    Q=tuple(min(Q[i],(w-(2*nr[i-2]-1)*SIDE+1)//2)if i>1 else Q[i]for i in range(4))
    assert all(H[i]<=H[i+2] for H in (P,Q)for i in [0,1])
    return P,box(x,r),box(y,r),Q
def normals(P,Q):
    # Signed SAT forms u dx+v dy>=h in scaled integer coordinates.
    for (a,b,d,g),(c,s,z,e) in ((P,Q),(Q,P)):
        h=(g*d*z+e*(abs(a*c+b*s)+abs(a*s-b*c)))//(2*z)
        for u,v in [(a,b),(-b,a),(-a,-b),(b,-a)]:
            yield u,v,h
def sup(B,u,v):
    return (B[2]if u>=0 else B[0])*u+(B[3]if v>=0 else B[1])*v
def cut(B,u,v,h):
    # Vertices of rectangle intersected with closed half-plane; homogeneous triples
    x,y,X,Y=B
    if sup(B,u,v)<h:return []
    out=[(r,s,1) for r in (x,X)for s in (y,Y)if u*r+v*s>=h]
    if v:
        for r in (x,X):
            t=(h-u*r)*(1 if v>0 else -1)
            if y*abs(v)<t<Y*abs(v):out.append((r*abs(v),t,abs(v)))
    if u:
        for s in (y,Y):
            t=(h-v*s)*(1 if u>0 else -1)
            if x*abs(u)<t<X*abs(u):out.append((t,s*abs(u),abs(u)))
    return out
def support(points,u,v):
    return max(-((-x*u-y*v)//t)for x,y,t in points)
def possible(B,I,J):
    P,X,Y,Q=B
    L=[];R=[]
    for a,b,h in normals(FLAT,I):
        L+=cut(X,a,b,h-sup(P,-a,-b))
    if not L:return 1
    for a,b,h in normals(J,FLAT):
        R+=cut(Y,-a,-b,h-sup(Q,a,b))
    if not R:return 2
    for a,b,h in normals(I,J):
        if support(L,-a,-b)+support(R,a,b)>=h:return 0
    return 3
def test(r,free,w,maxdep=21,limit=8000):
    B=scopes(r,w); Lft=links[r][1]==free
    if free is None:return dict(fixed=possible(B,TILT,TILT))
    assert free in links[r][1:3]
    leaves=[];depth=0
    stack=[(-T//2,T//2,0)]
    while stack:
        lo,hi,dep=stack.pop();depth=max(depth,dep)
        m=proxy(lo,hi)
        ans=possible(B,m if Lft else TILT,TILT if Lft else m)
        if ans:
            leaves.append((lo,hi,ans));assert len(leaves)<=limit
            continue
        assert dep<maxdep
        mid=(lo+hi)//2
        stack.extend([(lo,mid,dep+1),(mid,hi,dep+1)])
    leaves.sort()
    assert leaves[0][0]==-T//2 and leaves[-1][1]==T//2
    assert all(v[1]==u[0]for v,u in zip(leaves,leaves[1:]))
    return dict(depth=depth,leaves=leaves)

def forced(P,X,T1,T2):
    a,b,d,g=TILT
    feasible=[(u,v,h)for u,v,h in normals(T1,T2) if sup(P,-u,-v)+sup(X,u,v)>=h]
    assert len(feasible)>0 and all((u,v)==(a,b)for u,v,h in feasible)
    return min(h for u,v,h in feasible)
def extra():
    z=A[439]
    ids=np.flatnonzero((abs(A[:,1]-z[1])<.15)&(abs(A[:,2])<.01)&(A[:,0]<=z[0]+1e-6))
    ids=ids[np.argsort(A[ids,0])]
    assert len(ids)==20 and ids[-1]==439
    assert min(np.diff(A[ids,0]))>.101 and max(abs(np.diff(A[ids,1])))+.101<SIDE/K
    assert max(abs(A[ids,2]))<1e-12
    return ids.tolist()
def match(w,baseline=False):
    a,b,d,g=TILT
    P,X,Y,Q=scopes(2,w)
    # P = #431, X = #434, Y = #441, Q = #442.
    # Fixed TILT pair can only separate on U=(a,b) or V=(b,-a).
    ux=forced(P,X,FLAT,TILT)
    uy=forced(Y,Q,TILT,FLAT)
    u_room=sup(Q,a,b)+sup(P,-a,-b)-ux-uy
    assert -sup(Y,-a,-b)-sup(X,a,b)>0 and -sup(Y,-b,a)-sup(X,b,-a)>0
    M,H,E,B=[box(t,0)for t in (439,444,451,445)]
    M=(max(M[0],(39*SIDE-w)//2),max(M[1],(SIDE-w)//2),M[2],M[3])
    uh=forced(M,H,FLAT,TILT)
    ue=forced(H,E,TILT,TILT)
    Ue=-sup(M,-a,-b)+uh+ue
    Xe=F(w*d-SIDE*(a+b),2*d)
    Ve=(d*d*Xe-a*Ue)/b
    # Disk through each adjacent face midpoint forces >= SIDE transverse
    # center spacing, irrespective of the free #445 orientation.
    bounds=[]
    for src,dst in [(Y,B),(B,E)]:
        cap=max(sup(src,-f,-h)+sup(dst,f,h) for f,h in [(a,b),(-a,-b)])
        assert 2*cap<SIDE*d
        assert -sup(dst,-b,a)-sup(src,b,-a)>0
        bounds.append(float(F(cap,K*d)))
    v_room=Ve-2*SIDE*d+sup(X,-b,a)
    if baseline:
        assert u_room>=d*SIDE
    else:
        assert u_room<d*SIDE and v_room<d*SIDE
    return dict(max_U=float(F(u_room,d*K)),max_V=float(v_room/(d*K)),max_abs_tangents=bounds,
                required=SIDE/K,blocked=not baseline)

from functools import lru_cache
from autoresearch.common.score_official import verify
@lru_cache(None)
def tr(axis):
    a=F(axis);assert abs(a)<F(8,5)
    v=[F(0),F(0)];t=F(1)
    for k in range(35):
        v[k%2]+=t*(-1)**(k//2)
        t*=a/(k+1)
    # |R| <= 1.6^35/35!, enclosed in each component to < 1e-22.
    R=10**23
    return tuple(F(round(x*R),R)for x in v)
def contain(t,axis):
    a,b,d,g=axis
    c,s=tr(raw[t][2])
    assert (abs(c*a+s*b)+abs(c*b-s*a)+F(d,10**20))*g<K*d
def baseline():
    answer=verify((456,raw))
    assert answer[3]=='ok' and abs(float(answer[2])-L)<1e-12
    assert F(answer[2])*K<WKEEP
    exact=[[F(z)for z in row[:2]]for row in raw]
    h=[sum(map(abs,tr(row[2])))/2 for row in raw]
    for i in [0,1]:
        low=min(x[i]-a for x,a in zip(exact,h))
        high=max(x[i]+a for x,a in zip(exact,h))
        mid=(low+high)/2
        for t,x in enumerate(exact):
            assert abs((x[i]-mid)*K-coord(t,0)[i])<1
    for t in U+[444,451]:
        contain(t,TILT)
    def witness(ids,r,axis,sign):
        for t in ids:contain(t,FLAT)
        for t,u in zip(ids,ids[1:]):
            x,y=coord(t,r),coord(u,r)
            assert abs(y[1-axis]-x[1-axis])+2*D<SIDE
            assert sign*(y[axis]-x[axis])>2*D
    runs=[chains(r)for r in range(4)]
    for r,rows in enumerate(runs):
        assert [row[-1] for row in rows]==[links[r][0]]*2+[links[r][-1]]*2
        for j,row in enumerate(rows):
            witness(row,r,j%2,1 if j<2 else -1)
        assert not possible(scopes(r,WKEEP),TILT,TILT)
    extra_run=extra()
    witness(extra_run,0,0,1)
    b=np.asarray(raw,float)
    ii,jj=np.triu_indices(456,1)
    p=sat_pairs(b,b,ii,jj).min()
    assert p>-1e-12
    return dict(decimal_v20=answer,raw_min_float_sat=p,all_pairs=len(ii),wall_runs=runs,
                matched_extra=extra_run,control=match(WKEEP,True))
def main(out):
    old=baseline()
    menu=list(product(*groups))
    assert len(menu)==16 and FIRST in menu and MATCH not in menu
    cases=[]
    for choice in [FIRST]+[v for v in menu if v!=FIRST]:
        assert len(set(choice))==4
        affected=[next(v for v in lead if v in choice)for lead in groups[:2]]
        cases.append(dict(free=choice,independently_excluding=affected))
    packet=dict(inputs=pins,reference=old,lists=cases,matched=MATCH,tilt=TILT,scale=K,T=T,
                main=FIRST,proofs={})
    for key,w in [('material',WMAT),('diagnostic',WDIAG),('near',WKEEP-10000)]:
        certificates={}
        for r in range(2):
            for t in links[r][1:3]:
                certificates[t]=test(r,t,w,30)
        assert all(t in certificates for case in cases for t in case['independently_excluding'])
        other=match(w)
        packet['proofs'][key]=dict(width_integer=w,certificates=certificates,noncoverage=other)
        print(key,w/K,'leaves',[len(v['leaves']) for v in certificates.values()],
              'matched',other['max_U'],other['max_V'])
    out.mkdir(exist_ok=True,parents=True)
    file=out/'receipt.json'
    file.write_text(json.dumps(packet,sort_keys=True,separators=(',',':'))+'\n')
    print(sha(file),'CPU',process_time()-tick)
if __name__=='__main__':
    main(Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent)

