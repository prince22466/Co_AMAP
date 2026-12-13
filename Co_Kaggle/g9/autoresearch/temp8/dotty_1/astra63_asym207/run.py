"""Single 207 asymmetric grain and shoulder. Local hard counts only, no submission."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,csv,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
from scipy.spatial import cKDTree
W=14.875960371555593
L=14.880960371555593
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
pins={'submission_13.csv':'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
source_csv=next(p for p in (Path('submission_13.csv'),Path('submissions/submission_13.csv')) if p.is_file())
assert all(sha(source_csv if k=='submission_13.csv' else k)==v for k,v in pins.items())
def donor(n):
    assert n in (207,)
    q=np.array([[float(r[k])for k in('x','y','angle')] for r in csv.DictReader(source_csv.open()) if r['n']==str(n)])
    q[:,:2]-=verts(q).min((0,1))
    q[:,2]=(q[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
    return q
np.set_printoptions(precision=6,suppress=True,linewidth=150)
q=donor(207)
C=14.875953
ii=np.arange(len(q));ax=np.abs(q[:,2])<.001;theta=-q[1,2]
def shift(X,C):
 q=X.copy()
 q[ax,:2]-=np.where((q[ax,:2] % 1.)<.405,L-C,0.)
 q[(~ax)&(q[:,2]>0),:2]-=L-C
 return q
X=shift(q,C)
def contacts(P=q,reach=1.415):
    pairs=cKDTree(P[:,:2]).query_pairs(reach,output_type='ndarray')
    i,j=pairs.T
    vec=P[j,:2]-P[i,:2]
    a=P[i,2];b=P[j,2]
    AN=np.stack([a,a+np.pi/2,b,b+np.pi/2],1);axes=np.stack([np.cos(AN),np.sin(AN)],2)
    pr=np.einsum('iab,ib->ia',axes,vec)
    axes*=np.sign(pr[:,:,None])
    pr=abs(pr)
    C=(np.abs(np.cos(a-b))+np.abs(np.sin(a-b)))
    H=.5*(1+C)
    M=np.argmax(pr,1)
    return i,j,axes,pr-H[:,None],M,np.rad2deg(abs((a-b+np.pi/4)%(np.pi/2)-np.pi/4))
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.optimize import OptimizeWarning
import warnings
warnings.filterwarnings("ignore",message="Unrecognized options detected.*",category=OptimizeWarning)

from ..ultra_318.strike import hv
OPTS=dict(threads=1,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9)
R1=C-13;R2=C-14
crit=np.arctan2(R2,R1)+np.arccos(2./np.hypot(R1,R2))
phi=crit-.00001
should=[201,128,120,44,104]; tips=[52,59,113,121];target=201
live=~ax|np.isin(ii,should)
def terms(X,asym,dr=.45,lo=.90):
 # Columns: 43 independent center offsets, then the shortage 1-side of #201.
 # Choose the deepest signed separator in the NEW registered geometry.
 Y=X.copy();Y[~ax,2]=np.sign(Y[~ax,2])*phi
 if asym:Y[59,2]=phi
 i,j,axes,pr,M,_=contacts(Y,4.)
 idx=np.lexsort((j,i))
 i,j,axes,pr,M=i[idx],j[idx],axes[idx],pr[idx],M[idx]
 arm=live[i]|live[j]
 bds=live[:,None]*dr
 ub=np.minimum(C-hv(Y)[:,None]-Y[:,:2],bds)
 lb=np.maximum(hv(Y)[:,None]-Y[:,:2],-bds)
 dist=Y[j,:2]-Y[i,:2]
 A=axes.copy()
 e=Y[i,2]; f=Y[j,2]
 val=.5*(1+np.abs(np.cos(e-f))+np.abs(np.sin(e-f)))
 # oriented matrix (positive toward old position)
 Al=np.concatenate((A,-A),1)
 G=np.einsum('iab,ib->ia',Al,dist)-val[:,None]
 w=.5*np.abs(Al).sum(2)*((i==target)|(j==target))[:,None]
 # possible faces with free movement and no collision
 rng=(ub[j]-lb[i])[:,None,:]
 low=(lb[j]-ub[i])[:,None,:]
 U=G+np.maximum(Al*rng,Al*low).sum(2)+w*(1-lo)
 Lp=G+np.minimum(Al*rng,Al*low).sum(2)
 opt=(U>=-1.e-9)
 opt[(e==f),2:4]=False
 opt[(e==f),6:8]=False
 care=arm&np.all(Lp<1.e-9,1)
 edges=np.flatnonzero(care)
 N=live.sum()*2
 v=np.full((len(X),2),N+1,int)
 v[live]=np.arange(N).reshape(-1,2)
 blist=np.r_[np.c_[lb[live].ravel(),ub[live].ravel()],[[0.,1.-lo]]]
 rr,kk=np.where(opt&care[:,None])
 tmp=np.c_[Al[rr,kk],-Al[rr,kk],-w[rr,kk]]
 co=np.c_[v[i[rr]],v[j[rr]],np.full(len(rr),N)]
 B=coo_matrix((tmp.ravel(),(np.arange(len(rr)).repeat(5),co.ravel())),shape=(len(rr),N+2)).tocsr()[:,:N+1]
 rhs=G[rr,kk]
 domain=[np.flatnonzero(rr==edge)for edge in edges]
 assert all(len(k)for k in domain)
 d=np.array([p[rhs[p].argmax()] for p in domain])
 def lp(rows):
  return linprog(np.r_[np.zeros(N),1.],A_ub=B[rows],b_ub=rhs[rows],bounds=blist,method='highs',options=OPTS)
 return dict(Y=Y,lp=lp,d=d,i=i,j=j,rr=rr)
def layout(a):
 z=a['lp'](a["d"])
 assert z.success
 Y=a["Y"].copy()
 Y[live,:2]+=z.x[:-1].reshape(-1,2)
 return Y,1.-z.fun
def audit(out,X,W=W):
    # Positive margins while preserving side-one squares.
    Z=np.c_[X[:,:2]*(1+2.e-7)+1.e-6,X[:,2]]
    i,j=np.triu_indices(len(Z),1)
    raw=sat_pairs(X,X,i,j)
    p=sat_pairs(Z,Z,i,j);V=verts(Z);wall=np.minimum(V,W-V).min()
    assert raw.min()>-1e-10 and p.min()>1.9e-7 and wall>2.e-7
    rec=audit_control(out,Z,W)
    assert rec['n']==len(Z) and len(rec['routes'])==4 and rec['side']<W
    return dict(n=len(Z),upright=int((abs(Z[:,2])<1e-8).sum()),pairs=len(i),
        nominal_min=raw.min(),min_sat=p.min(),min_wall=wall,
        v20=rec,sha256=sha(out/rec['file']))

def fresh(P,width=.9351,levels=14,guard=0.):
 # P is saved padded geometry
 t=cKDTree(P[:,:2])
 cell=1/64
 xy=np.arange(0,W+cell,cell)
 xy=np.array(np.meshgrid(xy,xy)).reshape(2,-1).T
 xy=xy[np.minimum(xy,W-xy).min(1)>width*.5-cell/2-1.e-9]
 r=cell/2
 ds=t.query(xy)[0]
 xy=xy[ds>=(1+width)*.5-r*np.sqrt(2)-1.e-8-guard]
 count=len(xy)
 k=32;w=np.pi/4/k
 points=np.c_[np.repeat(xy,k,0),np.tile(np.arange(k)*2*w,len(xy))]
 stats=[]
 for level in range(levels):
    if not len(points):break
    keep=np.ones(len(points),bool)
    low=width/(np.cos(w)+np.sin(w))-1e-10
    idx=t.query(points[:,:2],k=7)[1]
    for j in range(7):
      live=np.flatnonzero(keep)
      if not len(live):break
      x,y=points[live],P[idx[live,j]]
      u=x[:,2];v=y[:,2]
      U=np.c_[u,u+np.pi/2,v,v+np.pi/2]
      A=np.stack([np.cos(U),np.sin(U)],-1)
      d=abs(np.einsum('iab,ib->ia',A,x[:,:2]-y[:,:2]))+(r+guard)*np.abs(A).sum(-1)
      H=abs(np.cos(u-v))+abs(np.sin(u-v))
      gap=d-.5*np.stack([low+H,low+H,1+H*low,1+H*low],1)
      keep[live]=gap.max(1)>-1.e-9
    points=points[keep]
    stats.append(len(points))
    if len(points)>4000:break
    r/=2;w/=2
    points=(points[:,None,:]+np.array([[a,b,c]for a in(-r,r) for b in (-r,r)for c in (-w,w)])).reshape(-1,3)
 assert len(points)==0 and stats[-1]==0
 return dict(global_upper_strict=width,initial_xy=count,remaining_xyz=stats)
def gauge_test(F,center,s):
    # #201 is upright; verify the free-space gauge against each actual square.
    # This is a separate scaled probe, never appended to a witness.
    x=F[:,2];A=np.c_[x,x+np.pi/2,np.zeros(len(F)),np.full(len(F),np.pi/2)]
    N=np.stack([np.cos(A),np.sin(A)],2)
    d=np.abs(np.einsum("iab,ib->ia",N,F[:,:2]-center))
    G=np.abs(np.cos(x))+np.abs(np.sin(x))
    gaps=(d-.5*np.stack([1+s*G,1+s*G,s+G,s+G],1)).max(1)
    wall=np.minimum(center,W-center).min()-s/2
    assert min(gaps.min(),wall)>1.e-7
    return dict(side=s,xy=center.tolist(),min_clearance=gaps.min())

root=Path(__file__).resolve().parent
def replay():
 assert len(q)==207 and abs(L-verts(q).max())<1.e-10
 result=dict(pins=pins,source_W=L,gate=W,C=C,critical=crit,phi=phi,live=ii[live].tolist(),
          calibration=audit(root/'calibration',q,L+1e-5))
 for asym in (False,True):
    name='asymmetric' if asym else 'balanced'
    a=terms(X,asym)
    Y,h=layout(a)
    F=np.delete(Y,target,axis=0)
    rec=audit(root/name,F)
    rec.update(gauge=h,nominal_gauge_role=Y[target].tolist(),side_counts=[int((F[:,2]<-.1).sum()),int((F[:,2]>.1).sum())],raw59=Y[59].tolist())
    nbr=np.delete(ii,[59,target])
    near=sat_pairs(Y,Y,np.full(len(nbr),59),nbr)
    rec['terminal_nominal_contacts']=nbr[near<1.e-7].tolist()
    rec['registered_separators']=len(a['d'])
    assert rec['terminal_nominal_contacts']==([51,52,121] if asym else [43,51,121])
    # audit_control's file contains raw center x,y and radians, same field order as S13.
    P=np.array([[float(row[k])for k in ('x','y','angle')]
                  for row in csv.DictReader(open(root/name/rec['v20']['file']))])
    assert np.abs(Y[live,:2]-X[live,:2]).max()<.18
    center=Y[target,:2]*(1+2.e-7)+1.e-6
    rec['positive_probe']=gauge_test(P,center,.9350204)
    rec['negative_probe']=fresh(P)
    rec['max_live_center_shift']=np.abs(Y[live,:2]-X[live,:2]).max()
    result[name]=rec
    print(name,rec['n'],rec['side_counts'],rec['v20']['side'],h)
 f=root/'receipt.json'
 f.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')
 print(sha(f),'CPU',process_time()-tick)
if __name__=='__main__':replay()

