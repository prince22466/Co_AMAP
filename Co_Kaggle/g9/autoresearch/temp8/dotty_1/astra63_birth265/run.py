"""265: paired birth. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=16.7770
L=16.772168302260265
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
    assert n==264
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(open('submissions/submission_13.csv')) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(264)
C=W-7e-6
def sat(H,P):
    i,j=np.indices((len(H),len(P)))
    return sat_pairs(H,P,i.ravel(),j.ravel()).reshape(len(H),len(P))



D=C-L
assert D>0
Q=q+[.5*D,.5*D,0]
def scope(ids):
    hold=np.setdiff1d(np.arange(len(Q)),ids)
    return Q[hold],hold
def blockers(X):
    return [np.flatnonzero(g<-1.e-9)for g in sat(X,Q)]


trunk=[114,105,104,109,110,115,116]
oldleft=[5,16,23,15,31,166]
oldright=[77,82]
free=oldleft+[175]+oldright+[97]
def link(t=0):
 X=np.array([[x,Q[114,1],0.] for x in Q[111,0]-np.arange(8,0,-1)])
 s=np.sin(t);c=np.cos(t);h=.5*(1+s+c)
 x=X[1,0]-h
 y=Q[174,1]+(h-s*(x-Q[174,0]))/c
 X[0]=[x,y,-t]
 return X


from scipy.optimize import brentq
def elbow(a):
    s=np.sin(a); c=np.cos(a);g=.5*(1+c+s)
    M=np.array([[s,c],[c,-s]])
    X=link(0)
    X[0,:2]=M.T@np.array([M[0]@Q[174,:2]+g,M[1]@X[1,:2]-g])
    X[0,2]=-a
    return X
def rootfun(t):
    return elbow(t)[0,0]+.5*(1+np.cos(t)+np.sin(t))-Q[176,0]
tiny=brentq(rootfun,.05,.08);large=brentq(rootfun,.4,.45)
def armed(a):
    H,ids=scope(trunk+free)
    X=Q[trunk] if a is None else elbow(a)
    F=np.r_[H,X]
    assert np.min(sat(F,F)+np.eye(len(F))*10)>-1e-10
    return F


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

def advance(P,both=True):
    c=np.cos(P[:,2]);s=np.sin(P[:,2]);h=np.c_[c,s,np.zeros(len(P))]
    j=np.c_[s,-c,np.zeros(len(P))]
    return np.vstack([P+h,P-h,P+j,P-j])


zones=[np.array([[1.1,8.15],[5.75,10.75]]),np.array([[9.5,5.75],[12.35,7.65]])]
def build(H,z):
    lo,hi=zones[z]
    near=H[(np.minimum(H[:,:2]-lo,hi-H[:,:2]).min(1)>-1.42)]
    def keep(P):
        return P[(np.minimum(P[:,:2]-lo,hi-P[:,:2]).min(1)>=-1.e-10)&legal(P,near)]
    angles=[0.,Q[5,2],Q[16,2],Q[77,2],Q[97,2],-Q[97,2],tiny,-tiny,large,-large]
    P=compress(np.r_[keep(Q[free]),keep(menu(near,angles))])
    steps=[len(P)]
    for _ in range(2):
      P=compress(np.r_[P,keep(advance(P))]);steps.append(len(P))
    assert legal(P,H).all()
    return P,steps

import resource
def mesh(P):
    K=cKDTree(P[:,:2]).query_pairs(1.415,output_type='ndarray')
    i,j=K.T
    z=sat_pairs(P,P,i,j)<-1.e-10
    G=np.zeros((len(P),len(P)),bool)
    G[i[z],j[z]]=G[j[z],i[z]]=True
    return G

def pick(P,G):
  # Maximum independent set via bit-parallel branching on color classes.
  A=~G;np.fill_diagonal(A,False)
  adj=[int.from_bytes(x,'little')for x in np.packbits(A,axis=1,bitorder='little')]
  solution=[]
  visited=0
  def search(part,C):
    nonlocal solution,visited
    visited+=1
    if len(part)>len(solution):solution=part
    if C.bit_count()+len(part)<=len(solution):return
    groups=[]
    while C:
      d=C;r=0
      while d:
        l=d&-d; i=l.bit_length()-1
        C^=l; r|=l;d^=l; d&=~adj[i]
      groups.append(r)
    if len(groups)+len(part)<=len(solution):return
    C=sum(groups)
    while groups:
       if len(groups)+len(part)<=len(solution):return
       d=groups.pop()
       while d:
         l=d&-d; i=l.bit_length()-1
         C^=l; d^=l
         search(part+[i],C&adj[i])
  search([],(1<<len(P))-1)
  return solution,visited


def clearbox(F,lo,hi,pad=.0,limit=9):
    lo=np.r_[lo,-np.pi/4];hi=np.r_[hi,np.pi/4]
    step=np.array(np.meshgrid([-1.,1.],[-1.,1.],[-1.,1.])).reshape(3,-1).T
    X=np.array([.5*(lo+hi)])
    h=(hi-lo)*.5
    log=[]
    for level in range(limit+1):
        reach=np.linalg.norm(h[:2])+np.sqrt(.5)*h[2]+pad
        g=sat(X,F)
        A=np.argmin(g,axis=1)
        z=-g[np.arange(len(X)),A]-reach
        keep=z<1.e-9
        hist=np.bincount(A[~keep],minlength=len(F))
        log.append([level,len(X),int(keep.sum()),hist.tolist()])
        if not keep.any():return True,log,None
        if level==limit or keep.sum()>20000:return False,log,X[keep][np.argmin(z[keep])]
        h=h/2
        X=(X[keep,None,:]+step[None,:,:]*h).reshape(-1,3)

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


def geometry():
    X=link()
    a=Q[174,0]-X[1,0]+1
    b=Q[174,1]-X[1,1]
    d=X[1,0]-Q[176,0]
    poly=[d,2*(1-b),2*d+4*a,2*(1+b),d]
    results=np.sort(2*np.arctan(np.roots(poly)))
    assert np.max(abs(results[:2]-[tiny,large]))<1e-10 and results[2]>np.pi/4
    x=brentq(lambda z:z**3+3*z-2,0.,1.)
    return dict(polynomial_desc=poly,roots=results.tolist(),critical_dx=(1+x**3)/(1+x*x),
       pin_delta=(Q[31]-Q[174]).tolist(),gap_east=Q[116,0]-Q[115,0]-1,gap_west=Q[23,0]-Q[16,0]-1)
def chamber(tag,F,lo,hi,pad):
    ok,log,point=clearbox(F,lo,hi,pad,12)
    assert ok
    return dict(labels=tag,box=[lo,hi],guard=pad,levels=log)
def seal():
    R=elbow(tiny)
    out={'east':chamber([59,77,82,98,'X6'],np.r_[Q[[59,77,82,98]],R[6:7]],(10.5,6.5),(12.,7.8),.02)}
    for t,name,guard in [(tiny,'small',.005),(large,'steep',.02)]:
      X=elbow(t)
      out[name]=chamber([15,32,176,'X0'],np.r_[Q[[15,32,176]],X[:1]],(4.5,9.2),(5.75,9.85),guard)
    return out
def arm(key,t):
    H=armed(t)
    ret=[]; banks=[]
    for z in range(2):
        P,depths=build(H,z)
        # Non-random ordering preferring alternatives to a duplicate of the starting seat.
        novelty=np.linalg.norm(P[:,None,:]-Q[free][None,:,:],axis=-1).min(1)
        P=P[np.argsort(-novelty,kind='stable')]
        G=mesh(P)
        sel,states=pick(P,G)
        assert not G[sel][:,sel].any()
        ret.append(P[sel])
        banks.append(dict(menu_sizes=depths,edges=int(G.sum()//2),nodes=states,returned=len(sel),poses=P[sel].tolist()))
    assert not (sat(ret[0],ret[1])<-1e-10).any()
    A=np.vstack([H]+ret)
    X=H[-(7 if t is None else 8):]
    region=dict(host=len(H),trunk_poses=X.tolist(),deficits=[7-len(ret[0]),3-len(ret[1])],
             west=banks[0],east=banks[1],hard=audit(root/key,A))
    if t is not None:
        overlap=blockers(X)
        region['direct_collisions']=[u.tolist()for u in overlap]
        region['hinge_gaps']=sat(X[:1],np.r_[Q[[174,176,31]],X[1:2]])[0].tolist()
        s,c=np.sin(t),np.cos(t)
        if t:
            g=.5*(1+s+c)
            delta=Q[31,0]-Q[174,0]
            region['support_extra_height']=g+min(g,(g-s*delta)/c)-2
            assert np.max(np.abs(np.array(region['hinge_gaps'])[[0,1,3]]))<1e-9
    return region
def main():
    report=dict(pins=pins,target=W,workbox=C,donor_side=L,seed=0,stochastic=False,
                original_links=trunk,left=oldleft+[175],right=oldright+[97],
                held_order=scope(trunk+free)[1].tolist(),derived=geometry(),chambers=seal())
    report['source']=audit(root/'source',q,L+1e-5,L)
    for name,t in [('unchanged',None),('raised',0.),('small',tiny),('steep',large)]:
        r=arm(name,t);report[name]=r
        print(name,r['host'],r['west']['returned'],r['east']['returned'],r['hard']['n'],r['hard']['v20']['side'])
    assert [report[k]['hard']['n']for k in ('unchanged','raised','small','steep')]==[264,263,262,262]
    file=root/'receipt.json'
    file.write_text(json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
    print(sha(file),'process_seconds',process_time()-tick,'peak_RSS_KiB',resource.getrusage(0).ru_maxrss)
if __name__=='__main__':main()

