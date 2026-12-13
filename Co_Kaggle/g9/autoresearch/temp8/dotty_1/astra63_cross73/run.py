"""73: crossed opposed ports. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=8.995
L=8.9440715575703234
def locate(p):
    p=str(p)
    if p=='submission_13.csv':return Path('submissions')/p
    if p.startswith('dotty_1/'):return Path(__file__).resolve().parent.parent/p.removeprefix('dotty_1/')
    return Path(p)
def sha(p):return hashlib.sha256(locate(p).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
def donor(n):
    assert n in (70,71)
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(open('submissions/submission_13.csv')) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(71)
C=8.994995
def sat(H,P):
    i,j=np.indices((len(H),len(P)))
    return sat_pairs(H,P,i.ravel(),j.ravel()).reshape(len(H),len(P))
ii=np.arange(len(q))
T=ii[np.abs(q[:,2])>1e-8]
A=ii[np.abs(q[:,2])<1e-8]


MARK=np.array([[x,y]for x in range(1,9)for y in range(1,9)],float)
def cost(X,M=MARK):
    x,y,a=X.T;u=M[:,0]-x[:,None];v=M[:,1]-y[:,None]
    c=np.cos(a[:,None]);s=np.sin(a[:,None])
    return np.maximum(abs(u*c+v*s),abs(v*c-u*s))<.5-1.e-9
Q=q+[.5*(C-L),.5*(C-L),0]
def ports(offset=.02,same=False):
    R=np.array([[4.5+offset,2.5-offset,0],[2.5-offset,4.5+offset,0]])
    base=Q[[51,70]]
    if same:base[1,2]=base[0,2]
    e=np.array([[np.cos(base[0,2]),np.sin(base[0,2])],[-np.sin(base[1,2]),np.cos(base[1,2])]])
    if same:e[1]=-e[0]
    g=.5*(1+np.sum(abs(e),axis=1))
    u=(e*(base[:,:2]-R[:,:2])).sum(1)
    J=base+np.c_[e*(g-u)[:,None],np.zeros(2)]
    return R,J



def legal(X,H):
    m=sat(X,H).min(1)>=-1.e-10
    m&=np.minimum(X[:,:2],C-X[:,:2]).min(1)>=.5*(abs(np.cos(X[:,2]))+abs(np.sin(X[:,2])))-1.e-10
    return m
def cross(A,B,same=False):
 # n.x=h equations. one hit from each old support line set.
 n,h,i=A;m,k,j=B
 p,r=np.nonzero(abs(n[:,0,None]*m[:,1]-n[:,1,None]*m[:,0])>1.e-6)
 if same:
  z=p<r;p=p[z];r=r[z]
 det=n[p,0]*m[r,1]-n[p,1]*m[r,0]
 x=(h[p]*m[r,1]-n[p,1]*k[r])/det
 y=(n[p,0]*k[r]-h[p]*m[r,0])/det
 ok=(x>=.499999)&(x<=C-.499999)&(y>=.499999)&(y<=C-.499999)
 return x[ok],y[ok],i[p[ok]],j[r[ok]]
def normals(H,t,wall=True):
 a=H[:,2]
 u=np.c_[a,a+np.pi/2,np.full(len(a),t),np.full(len(a),t+np.pi/2)]
 u=np.c_[u,u+np.pi].ravel()
 n=np.c_[np.cos(u),np.sin(u)]
 i=np.arange(len(H)).repeat(8)
 h=np.einsum('ij,ij->i',H[i,:2],n)+.5*(1+np.abs(np.cos(a[i]-t))+np.abs(np.sin(a[i]-t)))
 if wall:
  n=np.r_[n,[[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]]];h=np.r_[h,.5*(abs(np.cos(t))+abs(np.sin(t)))-np.array([0,0,C,C])];i=np.r_[i,[-1]*4]
 return n,h,i
def compress(X):
 return X[np.sort(np.unique(np.round(X,9),axis=0,return_index=True)[1])]
def menu(H,angles):
 R=None
 I=np.arange(len(H))
 A=H[I];B=A if R is None else R
 U=[]
 for t in angles:
  x,y,i,j=cross(normals(A,t),normals(B,t,R is None),R is None)
  P=np.c_[x,y,np.full(len(x),t)]
  ok=np.ones(len(P),bool)
  for G,r in ((A,i),(B,j)):
   mask=np.flatnonzero(r>=0)
   sat=sat_pairs(P,G,mask,r[mask])
   ok[mask]&=abs(sat)<1.e-9
  P=compress(P[ok])
  U.append(P[legal(P,H)])
 return np.vstack(U)

def advance(P):
    c=np.cos(P[:,2]);s=np.sin(P[:,2]);h=np.c_[c,s,np.zeros(len(P))]
    j=np.c_[s,-c,np.zeros(len(P))]
    return np.vstack([P+h,P-h,P+j,P-j])

anchors=np.array([48,49,55,57,60,61,63,64,65])
def frame(d=.025,same=False):
    R,J=ports(d,same)
    H=np.r_[R,J,Q[anchors]]
    assert legal(H[:2],H[2:]).all()
    return H
def options(H):
    v=np.r_[np.arange(.5,8),C-np.arange(.5,8)]
    bank=np.array([[x,y,0.]for x in v for y in v])
    near=menu(H,[0,Q[51,2],Q[70,2]])
    return compress(np.r_[bank[legal(bank,H)],near,Q[legal(Q,H)]])


from scipy.optimize import milp,Bounds,LinearConstraint,linprog,OptimizeWarning
import warnings,resource
warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
from scipy.sparse import csr_matrix
def mesh(P):
    K=cKDTree(P[:,:2]).query_pairs(1.415,output_type='ndarray')
    i,j=K.T
    z=sat_pairs(P,P,i,j)<-1.e-10
    G=np.zeros((len(P),len(P)),bool)
    G[i[z],j[z]]=G[j[z],i[z]]=True
    return G
def packs(G):
    P=[]
    E=G.copy()
    for i in np.argsort(G.sum(1),kind='stable'):
        left=set(np.flatnonzero(E[i]))
        S=set(np.flatnonzero(G[i]))
        while left:
            j=min(left,key=lambda j:(G[j].sum(),j))
            b=[i,j]
            u=S & set(np.flatnonzero(G[j]))
            while u:
                k=max(u,key=lambda j:(int(j in left),sum(G[j,r]for r in b),-j))
                b.append(k)
                u&=set(np.flatnonzero(G[k]))
            left.difference_update(b)
            E[np.ix_(b,b)]=False
            P.append(b)
    assert not E.any()
    return P
def matrix(P,G):
    subsets=packs(G)
    i,j=zip(*((u,v)for u,c in enumerate(subsets) for v in c))
    return csr_matrix((np.ones(len(i)),(i,j)),shape=(len(subsets),len(P)))
def fit(P,G,X,t=.0):
    c=-np.ones(len(P))-t*(abs(P[:,2])>.01)
    sol=milp(c,integrality=1,bounds=Bounds(0,1),constraints=LinearConstraint(X,ub=1),options={'threads':1,'time_limit':15,'random_seed':0,'mip_rel_gap':0.})
    assert sol.x is not None
    ids=sol.x>.5
    assert not G[ids][:,ids].any()
    return P[ids],sol


def banks(H,R=3):
    P=options(H)
    stages=[len(P)]
    for _ in range(R):
        X=advance(P); P=compress(np.r_[P,X[legal(X,H)]])
        stages.append(len(P))
    return P,stages


F=(W-1)/8
MC=.5+(MARK-.5)*F
def soundzones(H,res,guard):
    x=(np.arange(res)/res+.5/res-.5)*F
    X,Y=np.meshgrid(x,x)
    e=np.sqrt(.5)*F/res+(guard+.00045)/2
    z=np.c_[X.ravel(),Y.ravel(),np.zeros(X.size)]
    U=[]
    for i,c in enumerate(MC):
        p=z+[c[0],c[1],0]
        U.append(p[sat(p,H).min(1)>-e])
    return U,e

def mtile(H,T,guard,res=24,bins=4):
   # Explicit cells for arbitrary-return centers across the whole legal box.
   assert res%bins==0
   A,e=soundzones(H,res,guard)
   G=sat(T,T)<-guard; np.fill_diagonal(G,False)
   n=len(T)
   D=[];I=[];VV=[];CC=[]
   for i,z in enumerate(A):
      if not len(z):continue
      X=((z[:,:2]-MC[i])/F+.5)
      zbin=np.floor(X*bins).astype(int)@[1,bins]
      B=sat(z,T)<-e
      U=np.array([B[zbin==k].all(0) for k in np.unique(zbin)])
      sub=list(range(n,n+len(U)))
      n+=len(U)
      I.append(i);D.append(len(U))
      for k,r in zip(np.unique(zbin),sub):
        a,b=divmod(int(k),bins)
        VV.append((r,int(MARK[i,0]-1)*bins+b,int(MARK[i,1]-1)*bins+a))
      CC.extend(U)
   GA=np.zeros((n,n),dtype=bool)
   u=np.array([[a,b]for _,a,b in VV])
   m=len(T)
   GA[:m,:m]=G
   GA[m:,:m]=CC;GA[:m,m:]=np.array(CC).T
   GA[m:,m:]=np.abs(u[:,None]-u[None,:]).max(2)<bins
   np.fill_diagonal(GA,False)
   return GA,I,D,VV

def priced(G,steps=3):
    # LP outputs do not certify bounds: only integer clique covers are accepted.
    n=len(G)
    A=[(i,) for i in range(n)]
    adj=[int.from_bytes(x,'little')for x in np.packbits(G,axis=1,bitorder='little')]
    order=range(n)
    for it in range(steps+1):
       rows=sorted(set(A))
       i,j=zip(*((u,v)for u,a in enumerate(rows)for v in a))
       X=csr_matrix((np.ones(len(i)),(i,j)),shape=(len(rows),n))
       r=linprog(np.ones(len(rows)),-X.T,-np.ones(n),method='highs-ds',options={'threads':1})
       assert r.success
       p=-r.ineqlin.marginals
       z=np.ceil(np.maximum(r.x,0)*1000000).astype(np.int64)
       assert min(X.astype('int64').T@z)>=1000000
       if it==steps:break
       prev=len(rows)
       for diag in (1,-1):
        order=sorted(range(n),key=lambda j:(-p[j],diag*j))
        for i in order:
           u=[i]; left=adj[i]
           for j in order:
              if not left:break
              if not (left>>int(j))&1:continue
              u.append(j);left&=adj[j]
           if p[u].sum()>1+1e-8:A.append(tuple(sorted(u)))
       if prev==len(A):break
    return int(z.sum()),z,rows

def audit(out,X,W=W,C=C):
    # Positive margins while preserving side-one squares.
    Z=np.c_[X[:,:2]*(1+2.e-7)+1.e-6,X[:,2]]
    i,j=np.triu_indices(len(Z),1)
    raw=sat_pairs(X,X,i,j)
    p=sat_pairs(Z,Z,i,j);V=verts(Z);wall=np.minimum(V,W-V).min()
    assert np.minimum(verts(X),C-verts(X)).min()>-1e-10 and raw.min()>-1e-10 and p.min()>1.9e-7 and wall>2.e-7
    rec=audit_control(out,Z,W)
    assert rec['n']==len(Z) and len(rec['routes'])==4 and rec['side']<W
    return dict(n=len(Z),upright=int((abs(Z[:,2])<1e-8).sum()),pairs=len(i),
        nominal_min=raw.min(),min_sat=p.min(),min_wall=wall,
        v20=rec,sha256=sha(out/rec['file']))


root=Path(__file__).parent


M0=MARK-[.002434134243,.00314892216]
def certificate(G):
    v,z,rows=priced(G)
    cover=[[int(k),list(c)] for k,c in zip(z,rows) if k>0]
    cost=np.zeros(len(G),np.int64)
    for k,c in cover:
        assert len(c)==len(set(c)) and np.sum(G[np.ix_(c,c)])==len(c)*(len(c)-1)
        cost[c]+=k
    assert min(cost)>=1000000 and v==sum(k for k,c in cover)
    return dict(vertices=len(G),mass=v,unheld_cap=v//1000000,total_cap=13+v//1000000,cliques=cover)
def main():
    report={'pins':pins,'W':W,'working_width':C,'seed':0,'anchors':anchors.tolist(),
            'bank_generations':3,'held_labels_in_order':['new U','new V',51,70]+anchors.tolist()}
    l70=8.880960371555584
    report['calibration70']=audit(root/'source70',donor(70),l70+.00001,l70)
    report['calibration71']=audit(root/'source71',q,L+.00001,L)
    assert cost(Q[T],M0).sum()==16 and cost(Q[A],M0).sum()==48
    report['old_oblique_hits']=int(cost(Q[T],M0).sum())
    report['old_port_markers']=[MARK[cost(Q[[i]],M0)[0]].tolist() for i in [51,70]]
    for s,key in enumerate(['mixed','same']):
        H=frame(same=s)
        D=sat(H[:4],Q)
        assert np.max(abs(np.diag(sat(H[:2],H[2:4]))))<1e-10
        assert np.min(sat(H,H)+np.eye(13)*2)>-1e-10
        P,depths=banks(H)
        G=mesh(P);X=matrix(P,G);Y,o=fit(P,G,X,.001)
        physical=audit(root/key,np.r_[H,Y])
        assert o.status==0 and len(Y)==51
        finite=certificate(G)
        assert finite['total_cap']==physical['n']
        extra=P[np.abs(P[:,2])>.01]
        regions={}
        for d,guard,res in [(.0005,.0022,24),(.04,.170,16),(.06,.255,16)]:
            # Twice the maximal center+support displacement has a strict spare.
            assert guard>2*(np.sqrt(2)+np.sqrt(.5))*d
            B,I,J,sets=mtile(H,extra,guard,res)
            cert=certificate(B)
            assert cert['total_cap']<73
            cert.update(mobile_radius=d,guard=guard,subdivision=res,occupied_classes=len(I),axis_nodes=len(sets))
            regions[str(d)]=cert
        rec=dict(port_poses=H[:4].tolist(),old_conflicts=[{str(z):float(g[z])for z in np.flatnonzero(g<-1.e-9)} for g in D],
            port_hits=cost(H[:4],M0).sum(1).tolist(),held_markers=int(cost(H,M0).sum()),
            pair_support=sat(H[:2],H[2:4]).tolist(),needed=60,
            recovered=len(Y),recovered_tilt=int((abs(Y[:,2])>.01).sum()),depths=depths,
            extra_tilt_choices=len(extra),solver_status=o.message,hard=physical,finite=finite,regions=regions)
        report[key]=rec
        print(key,physical['n'],depths,[r['mass'] for r in regions.values()])
    outfile=root/'receipt.json'
    outfile.write_text(json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
    print(sha(outfile),'process_seconds',process_time()-tick,'peak_RSS_KiB',resource.getrusage(0).ru_maxrss)
if __name__=='__main__':main()

