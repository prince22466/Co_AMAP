"""Nonrectangular rotors, C-space portal contours and matched open/closed seam assembly."""
import argparse,ctypes as C,itertools as it,math,json,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_array
from scipy.spatial import cKDTree
from ..insert_configuration import Overlay,rectangles,fixed_vertices,ring,obstacle_rings
from ..lattice_mis import edges
from ..ultra_transfer.experiment import routes
from ..ultra_transfer.score import polish
from autoresearch.common.geometry import groups,grid_side
from autoresearch.common.score_official import verify
from ..ultra_fans.fans import panel,modpoly
PIN='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
PAD=2e-6
def rotate(p,L,r):
 q=np.array(p).copy()
 for _ in range(r%4):
  x=q[:,0].copy();q[:,0]=L-q[:,1];q[:,1]=x
 q[:,2]=(q[:,2]+r*np.pi/2)%(np.pi/2)
 return q
def rotor(L,m,t,shift,notches):
 s,c=math.sin(t),math.cos(t);U=np.array([[c,s],[-s,c]]);g=1+3e-7
 P=[];Q=[]
 for i,j in it.product(range(m),repeat=2):
  u=i-(m-1)/2;v=j-(m-1)/2
  # Rows remain separated by >1 in their normal direction, irrespective of lateral shifts.
  lateral=shift*(2*j/(m-1)-1 if m>1 else 0)
  x,y=np.array([g*u+lateral,g*v])@U+L/2
  row=(x,y,t)
  if (i,j) in notches:Q.append(row)
  else:P.append(row)
 P=np.asarray(P).reshape(-1,3);Q=np.asarray(Q).reshape(-1,3)
 if np.min(fixed_vertices(P))<PAD or np.max(fixed_vertices(P))>L-PAD:return None,None
 return P,Q
def collect_port(core,L,x,y0,y1):
 """Conservative interval subtraction for centers of inscribed disks on a portal line."""
 all_=[];R=.5-1e-8
 for a,b,t in core:
  c,s=np.cos(t),np.sin(t);q=np.array([c*(x-a)-s*b,-s*(x-a)-c*b]);d=np.array([s,c])
  zz=[y0,y1]
  for z,v in zip(q,d):
   if abs(v)>1e-14:zz.extend((k-z)/v for k in (-.5,.5) if y0<(k-z)/v<y1)
  zz=sorted(set(zz))
  for lo,hi in zip(zz,zz[1:]):
   p=q+d*(lo+hi)/2;near=abs(p)>.5
   dd=d[near];qq=q[near]-.5*np.sign(p[near]);A=dd@dd;B=2*(dd@qq);D=qq@qq-R*R
   if A<1e-22:
    if D<0:all_.append((lo,hi))
   else:
    rad=B*B-4*A*D
    if rad>0:
     r=math.sqrt(rad);l=max(lo,(-B-r)/(2*A)+1e-9);u=min(hi,(-B+r)/(2*A)-1e-9)
     if l<u:all_.append((l,u))
 all_.sort();free=[];last=y0
 for a,b in all_:
  if a>=last:free.append((last,a))
  last=max(last,b)
 if y1>=last:free.append((last,y1))
 # At a clipped interval endpoint the forbidden tube can extend to either side;
 # discard only if the entire leftover interval is proved too close by a Lipschitz bound.
 supported=[]
 for a,b in free:
  z=(a+b)/2;best=float('inf')
  for X,Y,t in core:
   c,s=math.cos(t),math.sin(t)
   d=math.hypot(max(0,abs(c*(x-X)+s*(z-Y))-.5),max(0,abs(-s*(x-X)+c*(z-Y))-.5))
   best=min(best,d)
  if best+(b-a)/2+1e-8>=.5:supported.append((a,b))
 free=supported
 cap=0;z=-1.
 for a,b in free:
  z=max(a,z)
  while z<=b+1e-8:cap+=1;z+=1
 return dict(segments=free,capacity=cap)
class Rings(Overlay):
 def __init__(self):
  super().__init__();p=C.c_void_p;i=C.c_int;d=C.c_double;I=C.c_uint
  self.typ=self.bind('GEOSGeomTypeId_r',i,p,p)
  self.ngeom=self.bind('GEOSGetNumGeometries_r',i,p,p)
  self.geom=self.bind('GEOSGetGeometryN_r',p,p,p,i)
  self.outer=self.bind('GEOSGetExteriorRing_r',p,p,p)
  self.ninner=self.bind('GEOSGetNumInteriorRings_r',i,p,p)
  self.inner=self.bind('GEOSGetInteriorRingN_r',p,p,p,i)
  self.seq=self.bind('GEOSGeom_getCoordSeq_r',p,p,p)
  self.sz=self.bind('GEOSCoordSeq_getSize_r',i,p,p,C.POINTER(I))
  self.xy=[self.bind('GEOSCoordSeq_get'+j+'_r',i,p,p,I,C.POINTER(d)) for j in ['X','Y']]
 def rings(self,g):
  t=self.typ(self.h,g)
  if t!=3:
   out=[]
   if t in [6,7]:
    for j in range(self.ngeom(self.h,g)):out.extend(self.rings(self.geom(self.h,g,j)))
   return out
  out=[]
  for j in range(-1,self.ninner(self.h,g)):
   p=self.outer(self.h,g) if j<0 else self.inner(self.h,g,j)
   seq=self.seq(self.h,p);k=C.c_uint();self.sz(self.h,seq,C.byref(k));v=[]
   for ix in range(k.value):
    p=[];acc=C.c_double()
    for f in self.xy:f(self.h,seq,ix,C.byref(acc));p.append(acc.value)
    v.append(p)
   if len(v)>1:out.append(np.array(v))
  return out
 def contours(self,ob,box):
  L=box[1][0];h=self.h
  domain=self.decode('POLYGON('+ring(rectangles(*box))+')');ptr=[domain]
  try:
   if not len(ob):return self.rings(domain),None
   polys=self.decode('MULTIPOLYGON('+','.join('('+ring(x)+')' for x in ob)+')');ptr.append(polys)
   union=self.union(h,polys);assert union;ptr.append(union)
   free=self.difference(h,domain,union);assert free;ptr.append(free)
   rings=self.rings(free)
   if not rings:return [],None
   pp=self.point(h,free);assert pp;ptr.append(pp)
   xx=C.c_double();yy=C.c_double();self.x(h,pp,C.byref(xx));self.y(h,pp,C.byref(yy));return rings,(xx.value,yy.value)
  finally:
   for q in reversed(ptr):self.free(h,q)
def good(pts,L,P):
 a=pts[:,2];u=np.column_stack((np.cos(a),np.sin(a)));v=np.column_stack((-u[:,1],u[:,0]))
 w=(abs(u[:,0])+abs(u[:,1]))/2
 keep=np.all((pts[:,:2]>=w[:,None]+PAD/4)&(pts[:,:2]<=L-w[:,None]-PAD/4),axis=1)
 for z in P:
  dx=pts[:,:2]-z[:2]
  c,s=np.cos(z[2]),np.sin(z[2]);p=np.column_stack((np.einsum('nk,nk->n',dx,u),np.einsum('nk,nk->n',dx,v),dx@np.array([c,s]),dx@np.array([-s,c])))
  k=.5*(1+abs(np.cos(a-z[2]))+abs(np.sin(a-z[2])))
  keep&=np.max(abs(p),axis=1)>=k+2e-8
 return pts[keep]
def fan_pred(q,L,A,B):
 yes=np.zeros(len(q),bool)
 for r in range(4):
  verts=fixed_vertices(rotate(q,L,-r))
  yes|=np.all(verts[:,:,0]/A+verts[:,:,1]/B<=1-2e-8,axis=1)
 return yes
def pool(core,teeth,L,m,t):
 A=L*np.sin(t)/(np.sin(t)+np.cos(t));B=L-A;rng=np.random.default_rng(501);V=fixed_vertices(core);ov=Rings()
 candidates=[];angles=sorted({0.,t,np.pi/4,np.pi/12,-np.pi/12,np.pi/6,-np.pi/6})
 ij=np.array(list(it.product(range(-math.ceil(L),math.ceil(L)+1),repeat=2)))*(1+3e-6)
 p=modpoly(A,B)[0];pan=panel(p,np.arange(24)*np.pi/48)
 for _,z in pan[:6]:
  if z:candidates.extend([tuple(w) for r in range(4) for w in rotate(np.asarray(z),L,r)])
 for a in angles:
  c,s=np.cos(a),np.sin(a);D=np.array([[c,s],[-s,c]])
  hw=(abs(c)+abs(s))*.5+PAD
  ob=obstacle_rings(V,a)
  contours,inside=ov.contours(ob,([hw,hw],[L-hw,L-hw]))
  anchors=[]
  for ring_ in contours:
   for x,y in zip(ring_[:-1],ring_[1:]):
    n=math.ceil(np.linalg.norm(x-y)/.57)
    for t0 in np.linspace(0,1,max(2,n+1)):
     z=x*(1-t0)+y*t0;anchors.append(z)
  if inside:
   anchors.append(np.array(inside))
  if not anchors:continue
  # Candidates on complete free-space segment contours plus a small union of
  # independent tangent-contact phase lattices. The common candidate set is identical in both arms.
  for x,y in anchors:candidates.append((x,y,a))
  ii=rng.choice(len(anchors),min(11,len(anchors)),replace=False)
  R=ij@D
  seed=np.vstack([anchors[i] for i in ii]+[[hw,hw],[L-hw,hw],[hw,L-hw],[L-hw,L-hw],[L/2,L/2]])
  for x in seed:
   X=R+x;nn=np.all((X>=hw-1e-9)&(X<=L-hw+1e-9),axis=1)
   candidates.extend([(u,v,a) for u,v in X[nn]])
 ov.close()
 if len(teeth):candidates.extend([tuple(x) for x in teeth])
 raw=np.asarray(sorted({(round(x,10),round(y,10),round(a%(np.pi/2),10)) for x,y,a in candidates}));q=good(raw,L,core)
 lock=fan_pred(q,L,A,B)
 if len(teeth):
   for j in range(len(teeth)):
    loc=np.linalg.norm(q[:,:2]-teeth[j,:2],axis=1)<1e-7
    lock|=loc&(abs((q[:,2]-teeth[j,2]+np.pi/4)%(np.pi/2)-np.pi/4)<1e-7)
 return q,lock,A,B
def solve(p,L,T,seed):
 e=edges(p);n=len(p)
 if n==0:return p,dict(candidates=0,incumbent=0,mip_bound=0,status=0)
 masks=[0]*n
 for i,j in e:i=int(i);j=int(j);masks[i]|=1<<j;masks[j]|=1<<i
 r=np.random.default_rng(seed);v=np.array([m.bit_count() for m in masks]);sol=[]
 # Greedy plus stochastic beam, an independently legal lower bound even on MIP timeout.
 for k in range(84):
  st=[];w=0
  for i0 in np.argsort(v+(0. if k==0 else .7+2.7*(k%6))*r.gumbel(size=n)):
   j=int(i0)
   if (w>>j)&1:continue
   st.append(j);w|=(1<<j)|masks[j]
  if len(st)>len(sol):sol=st
 cliques={}
 for i,(x,y,a) in enumerate(p):cliques.setdefault((int(x/.7),int(y/.7)),[]).append(i)
 rr=np.repeat(range(len(e)),2).tolist();cc=e.ravel().tolist();z=len(e)
 for block in cliques.values():
  if len(block)>1:rr.extend([z]*len(block));cc.extend(block);z+=1
 M=coo_array((np.ones(len(rr)),(np.asarray(rr,dtype=np.int32),np.asarray(cc,dtype=np.int32))),shape=(z,n)).tocsc()
 ans=milp(-np.ones(n),integrality=np.ones(n),bounds=Bounds(0,1),constraints=LinearConstraint(M,-np.inf,1),options={'time_limit':T,'mip_rel_gap':0})
 if ans.x is not None and np.count_nonzero(ans.x>.5)>len(sol):sol=np.flatnonzero(ans.x>.5).tolist()
 return p[sol],dict(candidates=n,incumbent=len(sol),status=int(ans.status),mip_bound=-float(ans.mip_dual_bound) if ans.mip_dual_bound is not None else None)
def certify(P,Q):
 X=np.vstack((P,Q));raw=[tuple(repr(float(t)) for t in s) for s in X];v=routes(raw);assert all(v)
 L,w=polish(X);z=routes(w) if w else None
 return dict(n=len(raw),raw=raw,raw_sides=v,side=L,polished_witness=w,polished_sides=z)
def main():
 a=argparse.ArgumentParser();a.add_argument('out',type=Path);a.add_argument('--baseline',type=Path,default=Path('submission_13.csv'));a.add_argument('--seconds',type=float,default=2.);q=a.parse_args()
 assert hashlib.sha256(q.baseline.read_bytes()).hexdigest()==PIN;D=dict(groups(q.baseline));records=[]
 for L,m,target in [(2.709,1,5),(4.98,3,20),(6.98,5,42),(12.98,9,157)]:
  corners={(0,0),(0,m-1),(m-1,0),(m-1,m-1)}
  partial={(0,0),(m-1,m-1)}
  cfg=[(45,0.,set())] if m==1 else [(45,0.,set()),(36,0.,set()),(30,.15,set()),(42,0.,partial),(42,0.,corners),(36,.22,partial),(28,.18,corners)]
  for deg,shift,notches in cfg:
   t=math.radians(deg);p,opt=rotor(L,m,t,shift,notches)
   if p is None:continue
   S,lock,A,B=pool(p,opt,L,m,t);assert len(S)>0
   data=dict(L=L,m=m,target=target,theta=deg,row_shift=shift,notches=sorted(notches),A=A,B=B,core=len(p),remainder_area=L*L-len(p),
     portals=[collect_port(rotate(p,L,-r),L,A,.5,L/2) for r in range(4)],arms={})
   for label,U in [('locked',S[lock]),('open',S)]:
    sel,s=solve(U,L,q.seconds,1244)
    V=certify(p,sel);n=V['n'];V['S13_side']=float(verify((n,D[n]))[2]) if n in D else grid_side(n)
    data['arms'][label]=s|V|dict(seam_crossing_selected=int(np.count_nonzero(~fan_pred(sel,L,A,B))))
   if m==1:assert data['arms']['open']['n']==5 and data['arms']['locked']['n']==1,data
   records.append(data);q.out.write_text(json.dumps(records,indent=2))
   print(L,deg,shift,len(notches),[x['capacity'] for x in data['portals']],[(k,v['n'],v['side'],v['S13_side'])for k,v in data['arms'].items()],flush=True)
if __name__=='__main__':main()
