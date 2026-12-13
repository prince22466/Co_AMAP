"""An original one-slip cycle with four shared turns, no donor coordinates."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,json,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
assert sha('autoresearch/common/official_v20.ipynb')==V20
W=17.992
C=W-8.e-6
s=1/np.sqrt(82)
c=9*s
theta=-np.arctan(1/9)
R=np.array([[c,s],[-s,c]])
Q=np.array([[0.,-1.],[1.,0.]])
S=np.array([0,0,.5,.5,1,1,1,1,1.5,1.5,1.5,1.5,1.5,1,1,1])
def rotate(v):return np.vstack([v@np.linalg.matrix_power(Q,k).T for k in range(4)])
def ring(d=0):
 return rotate(np.c_[np.arange(16)-7.5-d,S-8.5])
def oblique(labels):
 return np.c_[C/2+labels@R.T,np.full(len(labels),theta)]
def axial(labels):
 return np.c_[labels+C/2,np.zeros(len(labels))]
def clash(A,B,eps=1.e-6):
  i,j=np.where(np.sum((A[:,None,:2]-B[None,:,:2])**2,-1)<(1.415+eps)**2)
  v=sat_pairs(A,B,i,j)
  return np.c_[i[v<eps],j[v<eps],v[v<eps]]
def conflicts(A,eps=-1.e-8):
 t=clash(A,A,eps)
 return t[t[:,0]<t[:,1]]
from scipy import ndimage
def cavity(f=2):
 T=ring()
 n=10*f
 x=(np.arange(2*n)-n+.5)/f
 u,v=np.meshgrid(x,x)
 coords=np.c_[u.ravel(),v.ravel()]
 k=abs(coords[:,None,:]-T[None,:,:]).max(2).min(1)
 d=(k>=.50).reshape(u.shape)
 nc,t=ndimage.label(d)
 return (nc==nc[n,n]),x
from scipy.optimize import linprog,milp,LinearConstraint,Bounds
from scipy.sparse import coo_matrix
import warnings
warnings.filterwarnings('ignore',message='Unrecognized options detected.*')
def inside(d):
 T=ring(d)
 H,x=cavity()
 n=len(x);cells=np.arange(n*n).reshape(n,n)
 a,b=np.nonzero(H[1:,1:]&H[:-1,1:]&H[1:,:-1]&H[:-1,:-1])
 xy=np.c_[x[b]+.25,x[a]+.25]
 G=np.min(np.max(abs(xy[:,None,:]-T[None,:,:]),axis=2),axis=1)
 mask=G>=1.
 xy=xy[mask]
 a,b=a[mask],b[mask]
 I=np.r_[[cells[a+i,b+j]for i in range(2)for j in range(2)]].T
 B=coo_matrix((np.ones(I.size),(I.ravel(),np.repeat(np.arange(len(I)),4))),shape=(n*n,len(I)))
 return xy,B
def solve(d):
 xy,B=inside(d)
 z=milp(-np.ones(len(xy)),constraints=LinearConstraint(B,-np.inf,1.),bounds=Bounds(0,1),integrality=np.ones(len(xy)), options={'threads':1,'time_limit':6,'mip_rel_gap':0})
 assert z.success
 return xy[z.x>.5]
def phases(d):
 scale=32
 R=np.rint(ring(d)*scale).astype(int)
 lo,hi=-240,240
 X=np.arange(lo,hi+1,16)
 offsets=np.unique(np.rint([0,d*scale,-d*scale]).astype(int))
 x=np.unique((X[:,None]+offsets).ravel())
 x=x[(x>=lo)&(x<=hi)]
 p=np.array(np.meshgrid(x,x)).reshape(2,-1).T
 keep=np.max(abs(p[:,None,:]-R[None,:,:]),axis=2).min(1)>=scale
 p=p[keep]
 t=np.unique(np.r_[x-16,x+16])
 idx=np.searchsorted(t,p-16)
 idy=np.searchsorted(t,p+16)
 n=len(t)
 groups=[]
 for (a,b),(c,h) in zip(idx,idy):
  groups.append(np.ravel(np.arange(b,h)[:,None]*n+np.arange(a,c)))
 u=np.concatenate(groups)
 v=np.repeat(np.arange(len(groups)),list(map(len,groups)))
 B=coo_matrix((np.ones(len(u)),(u,v)),shape=(n*n,len(groups))).tocsr()
 return p/scale,t,B
def dual(d):
 p,t,B=phases(d)
 n=len(t)
 # C4 rotational symmetry. Orbits of atomic open cells.
 i,j=np.mgrid[:n,:n].reshape(2,-1)
 x=n-2-i;y=n-2-j
 ci=np.minimum.reduce([i*n+j,j*n+x,x*n+y,y*n+i])
 ci[(i==n-1)|(j==n-1)]=n*n
 ids,idx=np.unique(ci,return_inverse=True)
 U=coo_matrix((np.ones(n*n),(np.arange(n*n),idx)),shape=(n*n,len(ids)))
 M=(B.T @ U).tocsr()
 weights=np.asarray(U.sum(axis=0)).ravel()
 subset=(p[:,0]>=0)&(p[:,1]>=0)
 A=M[subset]
 z=linprog(weights,A_ub=-A,b_ub=-np.ones(A.shape[0]),bounds=(0,None),method='highs-ipm',options=dict(threads=1))
 assert z.success
 y=np.ceil(np.maximum(z.x,0)*10**7).astype(np.int64)
 y[y>0]+=1
 Y=np.rint(U@y).astype(np.int64)
 assert ((B.astype(np.int64).T@Y)>=10**7).all()
 return Y,int(Y.sum())/(10**7),len(p)
def lanes(d,y1,y2):
 # necessary horizontal shadows over a swept y-interval
 h=(1+c+s)/2
 blocked=[]
 for i,(u,v) in enumerate(ring(d)@R.T):
  Y1=y1-v;Y2=y2-v
  if max(abs(Y1),abs(Y2))>=h-1.e-9:continue
  left=u+max(-h,(-h+s*Y2)/c,(-h-c*Y1)/s)+1.e-9
  right=u+min(h,(h+s*Y1)/c,(h-c*Y2)/s)-1.e-9
  if left<right:blocked.append((left,right,i))
 intervals=[];r=-8.5
 for left,right,k in sorted(blocked):
  if left>=r:intervals.append((r,left))
  r=max(right,r)
 if r<=8.5:intervals.append((r,8.5))
 # clipping, if required
 return [(max(u,-8.5),min(v,8.5))for u,v in intervals if max(u,-8.5)<=min(v,8.5)]
def shelf():
 x=np.r_[-6.,np.arange(8)-4.25]
 return axial(rotate(np.c_[x,np.full(len(x),.5-C/2)]))
def covercheck(d,weights):
 p,t,B=phases(d)
 a=np.zeros(B.shape[0],np.int64)
 for j,y in weights:
  assert type(j)==int and type(y)==int and 0<y<10**9
  a[j]=y
 assert np.min(B.astype(np.int64).T@a)>=10**7
 return dict(complete_anchors=len(p),atoms=int((len(t)-1)**2),positive_weights=len(weights),
     capacity_units=int(a.sum()),denominator=10**7,upper=int(a.sum()//10**7))
def corner(d):
 T=ring(d);k=16*np.arange(4);last=k+15
 step=T[np.roll(k,-1)]-T[last]
 RS=np.array([v@np.linalg.matrix_power(Q,-j).T for j,v in enumerate(step)])
 assert np.max(abs(RS-[1+d,-d]))<1.e-14
 P=oblique(T);w=float(np.ptp(verts(P),axis=(0,1)).max())
 assert abs(w-(162+18*d)/np.sqrt(82))<1.e-10
 assert not len(conflicts(P))
 taps=conflicts(P,1.e-8)
 assert len(taps)==(68 if d==0 else 60)
 continuity=int((taps[:,0]//16!=taps[:,1]//16).sum())
 return dict(nominal_width=w,corner_step_UV=RS.tolist(),face_gap=d,transverse_error=-d,
    within_arm_contacts=60,turn_faces=4 if d==0 else 0,additional_corner_points=4 if d==0 else 0,
    turn_taps=continuity,virtual_phase=1.)
def exterior(d):
 w=corner(d)['nominal_width']
 F=lanes(d,-8.5,.5-w/2+1.e-9)
 limits=[1+int(v-u)for u,v in F]
 assert limits==[1,8]
 return dict(swept_width=[w,18.],possible_wall_x=[list(y)for y in F],spans=[v-u for u,v in F],
              upper_per_wall=sum(limits),outer_upper=4*sum(limits))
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

root=Path(__file__).parent
def main():
 import sys
 path=root/'receipt.json'
 verify='--verify' in sys.argv
 old=json.loads(path.read_text()) if verify else {}
 H,x=cavity()
 assert int(H.sum())==776
 data=dict(orientation_radians=theta,working_width=C,gate=W,target=318,
   offsets=S.tolist(),first_difference=np.diff(np.r_[S,1]).tolist(),
   closed_cavity_area=int(H.sum()//4),outside_area=C*C-64-int(H.sum()//4),
   v20_sha=V20)
 for name,d in [('closed',0.),('broken',1/32)]:
  cert=root/(name+'_cover.json')
  if not verify:
   y,_,_=dual(d)
   cert.write_text(json.dumps([[int(i),int(y[i])]for i in np.flatnonzero(y)],separators=(',',':'))+'\n')
  cap=covercheck(d,json.loads(cert.read_text()))
  ext=exterior(d)
  motif=corner(d)
  n=64+cap['upper']+ext['outer_upper']
  print(name,motif['nominal_width'],cap,ext['spans'],n)
  if verify:
   r=old[name]
   assert r['bound']==cap and r['cover_sha']==sha(cert)
   assert r['exterior']==ext and r['motif']==motif and r['n']==n
   for key,folder in [('full',name),('hard_motif',name+'_motif')]:
    rec=r[key];assert rec['sha256']==sha(root/folder/rec['v20']['file'])
   T=ring(d)
   rows=np.array(r['half_grid_anchors'])/2
   test=np.r_[oblique(T),oblique(rows),shelf()]
   assert len(test)==n and len(conflicts(test))==0
   assert np.min(verts(test))>=-1.e-10 and np.max(verts(test))<=C+1.e-10
   continue
  T=ring(d);rows=solve(d)
  assert len(rows)==cap['upper']
  carriers=oblique(T);posts=shelf()
  assembly=np.r_[carriers,oblique(rows),posts]
  assert n==len(assembly) and not len(conflicts(assembly))
  data[name]=dict(motif=motif,exterior=ext,bound=cap,cover_sha=sha(cert),n=n,
      half_grid_anchors=np.rint(rows*2).astype(int).tolist(),
      debt=318-n,hard_motif=audit(root/(name+'_motif'),carriers),
      full=audit(root/name,assembly))
 proof=old if verify else data
 closed=np.array(proof['closed']['half_grid_anchors'])/2
 broken=ring(1/32)
 a,b=np.where(np.max(abs(closed[:,None,:]-broken[None,:,:]),axis=2)<1.)
 print('carrier indices cutting the closed witness',b.tolist(),len(np.unique(a)),'seats')
 if not verify:path.write_text(json.dumps(data,sort_keys=True,allow_nan=False,indent=2)+'\n')
 print(sha(path),'CPU',process_time()-tick)
if __name__=='__main__':main()

