"""n365: pay for four registered defects. Run in temp8 (pinned S13, v20)."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,sys,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=19.594535464849556
L=19.599535464849556
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
baseline=next(p for p in (Path('submission_13.csv'), Path('submissions/submission_13.csv')) if p.is_file())
pins={baseline:'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
A=np.array([[float(r[k])for k in ('x','y','angle')] for r in csv.DictReader(baseline.open()) if r['n']=='364'])


A[:,:2]-=verts(A).min((0,1))
A[:,2]=(A[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
N=len(A)
np.set_printoptions(precision=6,suppress=True,linewidth=150)
U=np.flatnonzero(abs(A[:,2])<.1)
B=np.flatnonzero(abs(A[:,2])>.1)
S=verts(A).max()

from itertools import product
delta=W-19-8e-6
R0=np.array([[0,1.],[-1.,0.]])
def feat(ids,offset):
 p=A[ids].copy();p[:,:2]-=offset
 return p
CORE=feat([*range(14,28),42,45],(6,6))
def shift(P,d):
 Q=P.copy();Q[:,:2]+=d
 return Q

def mirror(G,r):
 C=G.copy()
 C[:,:2]=(G[:,:2]-(5+4/7)/2)@np.linalg.matrix_power(R0,r)+(5+4/7)/2
 return C
D=np.array(list(product([0.,delta],repeat=2)))
def slots(P):
 u=np.arange(19)
 U=np.stack(np.meshgrid(u,u),2).reshape(-1,2)
 Q=np.c_[(U[:,None,:]+D[None,:,:]+.5).reshape(-1,2),np.zeros(len(U)*len(D))]
 i,j=np.indices((len(Q),len(P))).reshape(2,-1)
 g=sat_pairs(Q,P,i,j).reshape(len(U),len(D),len(P)).min(2)
 return U,g

from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
def checker(P):
 U,g=slots(P)
 ai,bi=np.where(g>1e-8)
 Q=np.c_[U[ai]+D[bi]+.5,np.zeros(len(ai))]
 i,j=cKDTree(Q[:,:2]).query_pairs(1.415,output_type='ndarray').T
 pick=sat_pairs(Q,Q,i,j)<-1e-8;i=i[pick];j=j[pick]
 M=coo_matrix((np.ones(2*len(i)),(np.r_[np.arange(len(i)),np.arange(len(i))],np.r_[i,j])),shape=(len(i),len(Q))).tocsr()
 c=-np.ones(len(Q))
 res=milp(c,integrality=np.ones(len(Q)),constraints=LinearConstraint(M,-np.inf,np.ones(len(i))),bounds=Bounds(0.,1.),
          options={'threads':1,'time_limit':4,'presolve':False,'mip_rel_gap':0.})
 assert res.x is not None
 return Q[res.x>.5],list(set(range(len(U)))-set(ai[res.x>.5])),U
def rack(ranks):
 return np.concatenate([shift(mirror(CORE,r),np.array([.0115,.0115])+[x,y])for x,y,r in ranks])

arms={'paid':[(0,13,0),(6,6,1),(13,0,1)],
      'split':[(0,13,0),(4,8,1),(8,4,1),(13,0,1)]}

def guarded(P):return np.c_[P[:,:2]*(1+2.e-7)+1.e-6,P[:,2]]

def chamber(P,tiles,rad=.023):
    r=.70
    q=np.array(tiles,float)+.8
    for it in range(13):
        if not len(q):return True,it,0
        Z=np.c_[q,np.zeros(len(q))]
        i,j=np.indices((len(Z),len(P))).reshape(2,-1)
        g=sat_pairs(Z,P,i,j).reshape(len(Z),len(P)).min(1)
        if g.max()>-rad:return False,it,g.max()
        bad=q[g>=-rad-r*1.415-1e-8]
        r*=.5
        q=(bad[:,None,:]+r*np.array(list(product([-1,1],repeat=2)))[None,:,:]).reshape(-1,2)
    return False,13,len(q)

def specs(r):
 P=mirror(CORE,r%4)
 if r>=4:P[:,[0,1]]=P[:,[1,0]];P[:,2]=-P[:,2]
 return shift(P,[.0115,.0115])
def cross(p,q,delta):
 a,b=np.indices((len(p),len(q))).reshape(2,-1)
 return sat_pairs(p,shift(q,delta),a,b).min()
def gate(M):
 H=set(k for k,v in M.items()if v==0)
 assert len(H)==15
 for ax in (0,1):
    for t in range(5):
       v=[x[1-ax] for x in H if x[ax]==t]
       assert len(v)==max(v)-min(v)+1
       for top in (0,1):
          x=(t,max(v)+1 if top else min(v)-1)
          if ax:x=x[::-1]
          modes=M.get(x,15)
          need=[[5,10],[3,12]][ax][top]
          if modes&~need:return False,(x,ax,t,top,modes,need)
 return True,None

PHASE=.61
def masks(P,n=16,slack=.023):
    u=np.array(list(product(np.arange(-1,6),repeat=2)))
    # bound exact signed SAT distance via cells.
    x=PHASE*(np.arange(n)+.5)/n
    t=np.array(list(product(x,repeat=2)))
    Z=np.c_[(u[:,None,:]+t[None,:,:]+.5).reshape(-1,2),np.zeros(len(u)*len(t))]
    i,j=np.indices((len(Z),len(P))).reshape(2,-1)
    g=sat_pairs(Z,P,i,j).reshape(len(u),len(t),len(P)).min(2)
    alive=g>=-PHASE/np.sqrt(2)/n-slack-1e-8
    code=2*(t[:,0]>PHASE/2)+(t[:,1]>PHASE/2)
    opts=np.stack([alive[:,code==j].any(1)for j in range(4)],1)
    return {tuple(map(int,uv)):int(v)for uv,v in zip(u,opts@(1<<np.arange(4)))if v!=15}

def check_pairs():
 gs=[shift(specs(j),[.005,.005])for j in range(8)]
 portals=[];hs=[]
 for g in gs:
    M=masks(g)
    assert gate(M)==(True,None)
    H=sorted(k for k,v in M.items()if v==0)
    assert len(H)==15 and all(0<=q<=4 for h in H for q in h)
    status,it,z=chamber(g,H)
    assert status
    hs.append(H)
    portals.append(dict(chamber_iterations=it,bitmasks=[[x,y,v] for (x,y),v in sorted(M.items())]))
 lam=.9995
 assert 19.59955/lam<19.61 and lam*(1+np.deg2rad(.028))<1
 assert max(abs((p+e)/lam-p-.005) for p in (0.,19.60) for e in (-.005,.005))<.01001
 assert .484*(1+np.deg2rad(.1))+.01001*np.sqrt(2)<.5
 assert np.sqrt(2)*.016<.023 and (1+np.sqrt(2))*.016<.04
 assert all(g[:,:2].min()>.005 and g[:,:2].max()<5.605 for g in gs)
 count=0;worst=(-1000.,)
 for r in range(8):
    for s in range(8):
        choices=set((x-z+c,y-w+d)for x,y in hs[r]for z,w in hs[s]for c,d in [(0,0),(-1,0),(1,0),(0,1),(0,-1)])
        count+=len(choices)
        for t in sorted(choices):
            worst=max(worst,(cross(gs[r],gs[s],t),r,s,t))
 assert worst[0]<-.04000001
 return dict(relative_cases=count,worst=worst,D4=portals,forbidden_cells=4*15,
             required_remaining=301,columns_required=4*5,columns_available=19,scoped_cap=364)

from fractions import Fraction as F

K=10**15

G=2500    # 2.5e-12 margin
def rational(P):
    hosts=[]
    for x,y,a in P:
        x=F(str(x));y=F(str(y));a=F(str(a))
        assert abs(a)<F(4,5)
        c=s=0;e=1
        for i in range(25):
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
def cover(P,H,g,box):
    from collections import Counter
    tally=Counter()
    root=64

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
    return dict(tally)

def audit(path,p,w):
    i,j=np.triu_indices(len(p),1)
    gap=sat_pairs(p,p,i,j);v=verts(p)
    assert gap.min()>1.5e-7 and v.min()>1.5e-7 and v.max()<w-1.5e-7
    r=audit_control(path,p,w)
    assert r['n']==len(p)and r['side']<w and len(r['routes'])==4
    info=dict(poses_sha256=sha(path/r['file']),hard_units=len(p),hard_pairs=len(i),min_gap=gap.min(),verification=r)
    info["min_wall"]=min(v.min(),w-v.max())
    return info


def main(out):
 out.mkdir(parents=True,exist_ok=True)
 assert N==364 and (len(U),len(B))==(319,45) and abs(S-19.57142857142866)<1e-10
 assert abs(W-(L-.005))<1e-12
 result=dict(pins=pins,material=W,incumbent=L,donor=dict(side=S,n=N),
             rank_check=check_pairs(),witnesses={})
 for key in ['held','paid','split']:
    info={}
    if key=='held':
        X=guarded(A);tilted=len(B);paid=len(U)
    else:
        P=rack(arms[key])
        Q,empty,idx=checker(P)
        X=guarded(np.r_[P,Q])
        tilted=len(P);paid=len(Q)
        uv,g=slots(P)
        forced=np.flatnonzero(g.max(1)<=1e-8)
        gaps=sorted(set(empty)-set(forced))
        assert len(forced)==15*len(arms[key])
        assert (tilted,paid)==dict(paid=(48,316),split=(64,289))[key]
        assert abs(X[:tilted,:2]-P[:,:2]).max()<.005
        info.update(anchors=arms[key],blocked=len(forced),unfilled_accessible=uv[gaps].tolist())
    info.update(audit(out/key,X,W),tilted=tilted,near_axis=paid)
    if len(X)==364:
        # A fresh square contains the same-side diameter disk. Select blockers
        # via KD-tree; certify all cells using only integer disk comparisons.
        counts=cover(X,rational(X),int(F(".65")*K),int(F("19.59955")*K))
        assert counts['disk_unsure']==0
        info.update(disk_counts=counts,extra_side_strictly_below=.65,disk_frame=19.59955)
    result['witnesses'][key]=info
    print(key,len(X),info['verification']['side'],info['min_gap'],info['min_wall'])
 path=out/'receipt.json'
 path.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
 print('receipt',sha(path),'CPU',process_time()-tick)
if __name__=='__main__':
 main(Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent)

