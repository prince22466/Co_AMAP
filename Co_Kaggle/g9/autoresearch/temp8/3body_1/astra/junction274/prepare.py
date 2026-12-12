"""Frozen donor-only measurements, eight site choices and integer phase DP proposals."""
from pathlib import Path
import hashlib,sys,json,csv,io,math,os
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from scipy.ndimage import distance_transform_edt
from autoresearch.common.metric_v20 import evaluate_single_puzzle
import pandas as pd
def verify(B,n):
 rows=list(csv.DictReader(io.StringIO(B.decode())));R={}
 for key in ['decimal','round_trip','default']:
  rr=rows if key=='decimal' else pd.read_csv(io.BytesIO(B),float_precision=None if key=='default' else key).astype(str).to_dict('records')
  _,v,W,why=evaluate_single_puzzle(n,rr);R[key]=dict(side=W,reason=why,score=v)
 return R
BASE=Path(__file__).parent
TARGET=16.990
def js(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def half(a):return .5*(abs(np.cos(a))+abs(np.sin(a)))
def sat(A,B):
 # broadcast [...,3] on both sides
 dx=A[...,0]-B[...,0];dy=A[...,1]-B[...,1];a=A[...,2];b=B[...,2]
 ca=np.cos(a);sa=np.sin(a);cb=np.cos(b);sb=np.sin(b)
 return np.maximum.reduce(np.broadcast_arrays(abs(dx*ca+dy*sa),abs(-dx*sa+dy*ca),abs(dx*cb+dy*sb),abs(-dx*sb+dy*cb)))-.5-half(a-b)
def read(src):
 rows=[];head=None
 with src.open('rb') as f:
  head=f.readline()
  for raw in f:
   spl=raw.split(b',')
   if spl[1]!=b'273':continue
   rows.append(raw)
   if len(rows)==273:break
 assert len(rows)==273 and [int(x.split(b',')[2]) for x in rows]==list(range(273))
 q=np.array([[float(v) for v in x.rstrip().split(b',')[3:6]] for x in rows]);h=half(q[:,2]);lo=(q[:,:2]-h[:,None]).min(0);hi=(q[:,:2]+h[:,None]).max(0);q[:,:2]-=(lo+hi)/2
 return q,head+b''.join(rows)
def measure(p):
 global ttilt,axis,g,e,ang,com
 g=abs(np.arctan2(np.sin(4*p[:,2]),np.cos(4*p[:,2]))/4)>.02;ttilt=np.median(np.arctan2(np.sin(4*p[g,2]),np.cos(4*p[g,2]))/4);dist=cdist(p[:,:2],p[:,:2]);s=sat(p[:,None],p[None,:]);e=(s<.01)&(dist<1.6);n,L=connected_components(e[~g][:,~g],directed=False)
 com=[np.flatnonzero(~g)[L==k] for k in range(n)];com.sort(key=lambda i:i.min());assert sorted(map(len,com))==[38]*4 and g.sum()==121
 return dist,s
def site(p,ids,part,vec):
 other=np.flatnonzero(g);inc=ids[np.any(e[ids][:,g],axis=1)];inct=other[np.any(e[ids][:,g],axis=0)];mid=p[inc,:2].mean(0);low=p[np.r_[inc,inct],:2].min(0)-.7;high=p[np.r_[inc,inct],:2].max(0)+.7
 X,Y=np.meshgrid(*[np.arange(low[k],high[k]+1.e-9,.06) for k in range(2)]);XY=np.c_[X.ravel(),Y.ravel()];sel=((XY-mid)@vec>=0)==bool(part);XY=XY[sel];kk=cKDTree(p[ids,:2]).query(XY)[0];gg=cKDTree(p[other,:2]).query(XY)[0];XY=XY[(kk<1.65)&(gg<1.65)&(np.max(abs(XY),axis=1)<TARGET/2-.499)]
 if not len(XY):raise ValueError('empty sector')
 best=(-10,None)
 for ang in [0.,ttilt,ttilt/2]:
  # Complete SAT walls/all donor tiles for each proposed site.
  for u in np.array_split(XY,max(1,len(XY)//96)):
   z=np.c_[u,np.full(len(u),ang)];wall=TARGET/2-np.max(abs(u),axis=1)-half(ang);scores=np.minimum(wall,sat(z[:,None],p[None,:]).min(1));k=int(scores.argmax())
   if scores[k]>best[0]:best=scores[k],z[k]
 return best,inc,inct
def dp(p,z,ix,v,norm):
 # Sort row ends by tangential projection; permit one extra slot between two ends.
 # Preserve this order but not the old gap or any exact old separating face.
 ix=ix[np.argsort(p[ix,:2]@v,kind='stable')];u=p[ix,:2];dist=np.linalg.norm(u-z[:2],axis=1)
 kern=np.exp(-dist/3.5)
 choices=np.array([[a,b] for a in [-.76,-.54,-.33,-.16,0,.16,.33,.54,.76] for b in [-.29,0,.29]]);V=(choices[:,:1]*v+choices[:,1:]*norm)
 Q=np.broadcast_to(p[ix,None,:],(len(ix),len(V),3)).copy();Q[:,:,:2]+=kern[:,None,None]*V
 # Unary cost includes opposite bulk lightly (it can move) and entrant at full size.
 gp=np.maximum(0,-sat(Q,z));ww=np.maximum(0,abs(Q[:,:,:2])+half(Q[:,:,2])[:,:,None]-TARGET/2)
 debt=3.0*gp**2+4*(ww*ww).sum(2)+.026*((Q[:,:,:2]-u[:,None,:])**2).sum(2)
 # Enact rank insertion: negative/positive tan displacement on opposite sides.
 t=(u-z[:2])@v;desired=.5*np.tanh(t/.28)*np.exp(-abs(t)/3.3)
 debt+=.60*((Q[:,:,:2]-u[:,None,:])@v-desired[:,None])**2
 d=debt[0];prev=[]
 for k in range(1,len(ix)):
  q0,q1=Q[k-1],Q[k];inc=np.einsum('ijk,k->ij',q1[None,:,:2]-q0[:,None,:2],v);bad=np.maximum(0,-sat(q0[:,None,:],q1[None,:,:]))
  m=d[:,None]+2.5*bad*bad+.23*((q1[None,:,:2]-u[k]-q0[:,None,:2]+u[k-1])**2).sum(2)+5*np.maximum(0,-inc)**2
  par=m.argmin(0);prev.append(par);d=debt[k]+m[par,np.arange(len(V))]
 picks=[int(d.argmin())]
 for par in prev[::-1]:picks.append(int(par[picks[-1]]))
 ans=Q[np.arange(len(ix)),picks[::-1],:2]-u;return ix,ans
def release(p,z,ii,gg,v,dist,sidevec):
 n=len(p);fix=[];d=[]
 for group,sv in [(ii,sidevec),(gg,-sidevec)]:
  ix,off=dp(p,z,group,v,sv);fix.extend(ix);d.extend(off)
 # Harmonic interpolation of row-phase into BOTH material interiors.
 w=np.exp(-2.2*np.maximum(0,dist-1)**2)*(dist<1.52);np.fill_diagonal(w,0);H=np.diag(w.sum(1)+.14)-w;F=np.array(fix);H[F,F]+=9;D=np.zeros((n,2));D[F]=9*np.array(d)
 delta=np.linalg.solve(H,D);q=p.copy();q[:,:2]+=delta
 return q,{'row_end_ids':list(map(int,F)),'max_initial_move':float(np.linalg.norm(delta,axis=1).max()),'moved_ge_0p05':int((np.linalg.norm(delta,axis=1)>=.05).sum()),'rms_initial_move':float(np.mean(delta**2,axis=0).sum()**.5)}
def prepare(src,out):
 out.mkdir(parents=True,exist_ok=True);p,bb=read(src);dist,s=measure(p);R=[];Z=[[],[]]
 for k,ids in enumerate(com):
  vec=p[ids,:2].mean(0);vec/=np.linalg.norm(vec);tan=np.array([-vec[1],vec[0]])
  for part in range(2):
   (gap,z),ij,gr=site(p,ids,part,tan);a,met=release(p,z,ij,gr,tan,dist,vec);Z[0].append(np.vstack([p,z]));Z[1].append(np.vstack([a,z]));R.append(dict(sector=k,half=part,local_best_frozen_sat=float(gap),site=z.tolist(),source_min_square_id=int(ids.min()),distributed=met))
 np.save(out/'starts.npy',np.asarray(Z));rec=dict(n=274,W=TARGET,source_n=273,source_sha256=hashlib.sha256(bb).hexdigest(),source_v20=verify(bb,273),start_array_sha256=hashlib.sha256(np.asarray(Z,dtype='<f8').tobytes()).hexdigest(),phase_start='2026-12-11',counts=[int(g.sum()),*map(len,com)],sectors=R);js(out/'preflight.json',rec)
 print([(round(r['local_best_frozen_sat'],4),r['distributed']['moved_ge_0p05']) for r in R],flush=True)
if __name__=='__main__':prepare(Path(sys.argv[1]),Path(sys.argv[2]))
