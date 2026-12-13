"""n730 fresh, unrestricted, variable-bearing entrant for two fixed n729 hosts."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,sys,hashlib,itertools
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20,intra,hv
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=27.5091626
L=27.5118391340573894
src=Path(__file__).parent.parent / 'astra63_cut785'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
pins={'receipt':'fe7569b09c77a3ab594f5dd03263c934e035f4e897dedc3ad86c0dda00c3e26e','v20':V20}
assert sha(src/'receipt.json')==pins['receipt']
assert sha('autoresearch/common/official_v20.ipynb')==V20
raw=json.loads((src/'receipt.json').read_text())
def read(mode):
    a=raw[mode]
    path=src/mode/a['guarded']['file']
    assert sha(path)==a['guarded']['sha256']
    rows=[[r[k]for k in ('x','y','angle')] for r in csv.DictReader(open(path))]
    P=np.asarray(rows,float)
    assert len(P)==729
    return P,np.asarray(a['anchor_ids'])//4,rows,path
def frame(P):
    c=np.cos(P[:,2]);s=np.sin(P[:,2])
    return np.stack((np.c_[c,s],np.c_[-s,c]),axis=1)
def gauge(P,X,w=W,diag=False):
    a=X[2]; c=np.cos(a);s=np.sin(a); B=np.array([[c,s],[-s,c]])
    v=X[:2]-P[:,:2]
    C=np.abs(np.cos(P[:,2]-a))+np.abs(np.sin(P[:,2]-a))
    U=frame(P)
    own=(np.abs(np.einsum('ijk,ik->ij',U,v)).max(1)*2-1)/C
    new=np.abs(v@B.T).max(1)*2-C
    gh=np.maximum(own,new)
    wall=np.minimum(X[:2],w-X[:2])*2/(abs(c)+abs(s))
    if diag:return wall,gh,own,new
    return min(gh.min(),wall.min())
from scipy.optimize import root
def fit(P,k):
    if k=='straight':
        H=[31,42,55]
        def f(X):
            wall,g,own,new=gauge(P[H],X,diag=True)
            return [new[0]-wall[1],own[1]-wall[1],new[2]-wall[1]]
        X=root(f,[7.11155,.527445,-.3891817],tol=1e-13).x
    else:
        H=[81,100]
        def f(Q):
            X=np.r_[Q,P[81,2]]
            wall,g,own,new=gauge(P[H],X,diag=True)
            return [own[0]-wall[1],own[1]-wall[1]]
        X=np.r_[root(f,[9.862667,.460864],tol=1e-13).x,P[81,2]]
    return X,H
from fractions import Fraction as F
import math
K=10**15
T=1<<43
G=2500    # 2.5e-12 margin
def rational(P):
    hosts=[]
    for x,y,a in P:
        x=F(str(x));y=F(str(y));a=F(str(a))
        assert abs(a)<F(1,2)
        c=s=0;e=1
        for i in range(17):
            if i%2:s+=e*(-1)**(i//2)
            else:c+=e*(-1)**(i//2)
            e=e*a/(i+1)
        hosts.append(tuple(round(k*K) for k in (x,y,c,s)))
    return hosts

def shadows(X,Y,dx,dy,c,s):
    ac=abs(c);aS=abs(s)
    return abs(c*X+s*Y)+ac*dx+aS*dy,abs(c*Y-s*X)+aS*dx+ac*dy

def circles(H,ids,x,y,u,v,size):
    for j in ids:
        px,py,c,s=H[j]
        nu,nv=shadows(x+u-2*px,y+v-2*py,u-x,v-y,c,s)
        if max(0,nu-K*K)**2+max(0,nv-K*K)**2 < size*size*K*K:
            return j
    return -1
def intersect(H,ids,x,y,u,v,t,l,size,box):
    # All projections exact integers. Compatible entrant orientations described by
    # t<=T*tan(theta/2)<=l. The central one has exact normalized axes and
    # an inner gauge covering the full interval (uniform lower bound).
    q=t+l;d=2*T
    c=d*d-q*q;s=2*d*q;z=d*d+q*q
    g=(size*T)//(T+l-t)-G
    if 2*min(u,v,box-x,box-y)*z<g*(abs(c)+abs(s)):return -2
    for j in ids:
        px,py,a,b=H[j];X=x+u-2*px;Y=y+v-2*py;dx=u-x;dy=v-y
        HN=abs(a*c+b*s)+abs(a*s-b*c)
        nu,nv=shadows(X,Y,dx,dy,a,b)
        if max(nu,nv)*z>=K*K*z+g*HN:continue
        mu,mv=shadows(X,Y,dx,dy,c,s)
        if max(mu,mv)<g*z+HN:return j
    return -1
def cover(P,H,g,box,dirs=True,limit=300000):
    from collections import Counter
    tally=Counter()
    root=64
    W0=box
    cells=[(i*box//root,j*box//root,(i+1)*box//root,(j+1)*box//root) for i in range(root) for j in range(root)]
    n=cKDTree(P[:,:2]).query(np.array([[(x+u)/(2*K),(y+v)/(2*K)]for x,y,u,v in cells]),k=12)[1].tolist()
    arcs=[]
    for (x,y,u,v),idx0 in zip(cells,n):
        todo=[(x,y,u,v)]
        while todo:
            x,y,u,v=todo.pop(); tally['disk']+=1
            if 2*min(u,v,box-x,box-y)<g-G:
                tally['disk_wall']+=1;continue
            if circles(H,idx0,x,y,u,v,g-G)>=0:
                tally['disk_host']+=1;continue
            if (max(u-x,v-y)<K//32):
                arcs.append((x,y,u,v,idx0))
                continue
            r=(x+u)//2;h=(y+v)//2
            todo.extend(((x,y,r,h),(r,y,u,h),(x,h,r,v),(r,h,u,v)))
    tally['disk_unsure']=len(arcs)
    if dirs:
        todo=[(x,y,u,v,-T//2,T//2,ids)for x,y,u,v,ids in arcs]
        while todo:
            x,y,u,v,t,l,ids=todo.pop()
            tally['sat']+=1
            if tally['sat']>limit:
                print('limit',tally,len(todo),[x/K,y/K,u/K,v/K,t/T,l/T])
                return None
            b=intersect(H,ids,x,y,u,v,t,l,g,box)
            if b!=-1:
                if b==-2:tally['sat_wall']+=1
                else:tally['sat_host']+=1
                continue
            if max(u-x,v-y)<1000 and l-t<=4:
                print('survivor',tally,len(todo),[x/K,y/K,u/K,v/K,t/T,l/T]);return None
            if (l-t)*K>=max(u-x,v-y)*T:
                m=(l+t)//2
                todo.append((x,y,u,v,t,m,ids))
                todo.append((x,y,u,v,m,l,ids))
            elif u-x>=v-y:
                m=(x+u)//2
                todo.append((x,y,m,v,t,l,ids))
                todo.append((m,y,u,v,t,l,ids))
            else:
                m=(y+v)//2
                todo.append((x,y,u,m,t,l,ids))
                todo.append((x,m,u,v,t,l,ids))
    return dict(tally)
def positive(H,X,g,box):
    # The gauge uses exactly these rational center coordinates and half-angle.
    x,y=[round(float(t)*K)for t in X[:2]];q=round(math.tan(X[2]*.5)*T)
    c=T*T-q*q;s=2*T*q;z=T*T+q*q
    den=2*K*K*z
    wall=(2*min(x,y,box-x,box-y)*z-g*(abs(c)+abs(s)))*K
    gaps=[]
    for px,py,a,b in H:
        dx=2*(x-px);dy=2*(y-py)
        A=max(shadows(dx,dy,0,0,a,b))
        B=max(shadows(dx,dy,0,0,c,s))
        HN=abs(a*c+b*s)+abs(a*s-b*c)
        gaps.append(max((A-K*K)*z-g*HN,(B-g*z-HN)*K))
    assert min(min(gaps),wall)*K>G*den
    return dict(x_num=x,y_num=y,side_num=g,scale=K,tan_half_num=q,tan_half_den=T,
                wall_gap_num=wall,min_pair_gap_num=min(gaps),gap_den=den,
                conservative_gap=(min(min(gaps),wall)/den-G/K))

from autoresearch.common.score_official import verify
import io,pandas as pd
def audit(path,X,g):
    # Never submit the extra gauge to a full-unit evaluator.
    with path.open()as f:rows=[[r[k] for k in ('x','y','angle')] for r in csv.DictReader(f)]
    B={'decimal':rows,'python':[[repr(float(x))for x in r]for r in rows]}
    for label,mode in [('pandas_default',None),('pandas_round_trip','round_trip')]:
        v=pd.read_csv(path,float_precision=mode).to_csv(index=False)
        B[label]=list(map(tuple,pd.read_csv(io.StringIO(v),dtype=str)[['x','y','angle']].to_numpy()))
    receipts={}
    for k,b in B.items():
        p=np.array(b,float);v=verts(p);i,j=np.triu_indices(len(p),1)
        gap=float(sat_pairs(p,p,i,j).min());r=verify((729,b))
        assert gap>2.e-8 and r[2] is not None and float(r[2])<W and v.min()>0 and v.max()<W
        chk=positive(rational(b),X,g,BOX)
        receipts[k]=dict(v20=r,sat=gap,wall=min(v.min(),W-v.max()),gauge_gap=chk['conservative_gap'])
    return receipts

BOX=int(F('27.5091626')*K)
def probe(k,lo,hi):
    P,D,rows,path=read(k); H=rational(rows);low=int(F(lo)*K);high=int(F(hi)*K)
    fast=cover(P,H,97*K//100,BOX,False)
    assert fast['disk_unsure']==0
    X,J=fit(P,k)
    assert low/K < gauge(P,X) < high/K
    lower=positive(H,X,low,BOX)
    upper=cover(P,H,high,BOX,True)
    assert upper and upper['sat']+upper['disk_unsure']==2*(upper['sat_wall']+upper['sat_host'])
    routes=audit(path,X,low)
    print(k,lo,hi,'min verified gap',min(q['gauge_gap']for q in routes.values()))
    print('quick',fast,'upper',upper)
    print('contacts',J,D[J])
    return dict(sha256=sha(path),host_n=len(P),upper_box=BOX,guard_integer=G,
        quick_gate_097=fast,bracket=[lo,hi],candidate=lower,contact_indices=J,
        contact_source_labels=D[J].tolist(),angle_degrees=math.degrees(X[2]),
        proof=upper,routes=routes)
def main():
    out=Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent
    out.mkdir(exist_ok=True,parents=True)
    data=dict(board='6595c6a',pins=pins,width=W,incumbent=L,score_offer=False,
        straight=probe('straight','0.808570089','0.808570090'),
        free=probe('free','0.703116357','0.703116358'))
    (out/'receipt.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print('cpu',process_time()-tick)
    assert process_time()-tick<30
if __name__=='__main__':main()

