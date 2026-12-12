from pathlib import Path
import numpy as np,json,hashlib,sys
from scipy.spatial import Voronoi,cKDTree
from scipy.optimize import minimize_scalar
from transfer import read,length
from choose import align
from cavity import half
T=19.7758033825991;H=Path(__file__).parent
def placed(path): 
 p=align(read(path,[369])[369]);h=half(p[:,2,None]);span=(p[:,:2]+h).max(0);p[:,:2]+=(T-span)/2;return p
def candidates(p,L):
 # For an independent sound upper screen, cover every point by nearest node and use 1-Lipschitz distance. Voronoi events below supply un-gridded ranked defect centers, not a local optimization of sites.
 lo=.5;hi=L-.5;grid=np.linspace(lo,hi,801);ct=cKDTree(p[:,:2]);y,x=np.meshgrid(grid,grid);Q=np.c_[x.ravel(),y.ravel()];d=ct.query(Q)[0];gupper=float(d.max()+(hi-lo)/800/np.sqrt(2)+2e-7)
 v=Voronoi(p[:,:2]);cs=[z for z in v.vertices if np.all((z>=lo)&(z<=hi))]
 # all pair bisectors associated with a Voronoi ridge, intersect square-wall center-line segments.
 for i,j in v.ridge_points:
  a,b=p[[i,j],:2];n=b-a;k=(b@b-a@a)/2
  for ax in [0,1]:
   if abs(n[1-ax])<1e-10:continue
   for wall in [lo,hi]:
    yy=(k-wall*n[ax])/n[1-ax]
    if lo<=yy<=hi:cs.append([wall,yy] if ax==0 else [yy,wall])
 cs=np.unique(np.round(np.r_[cs,[[lo,lo],[hi,lo],[hi,hi],[lo,hi]]],9),axis=0);dd=ct.query(cs)[0];order=np.argsort(-dd);rr=[]
 for ix in order:
  c=cs[ix]
  if dd[ix]<.775 or any(np.linalg.norm(c-np.array(r['xy']))<.45 for r in rr):continue
  near=ct.query_ball_point(c,1.65);delta=c-p[near,:2];phi=p[near,2]
  def caps(a,full=False):
   ang=np.c_[phi,phi+np.pi/2,np.full(len(near),a),np.full(len(near),a+np.pi/2)]
   u=np.stack([np.cos(ang),np.sin(ang)],axis=2);dx=abs((delta[:,None]*u).sum(2));old=half(ang-phi[:,None]);new=half(ang-a);allow=((dx-old)/new).max(1);wall=min(*(c),*(L-c))/half(a)
   return min(allow.min(),wall) if not full else np.maximum(0,(new+old-dx).min(1))
  candidates=[0.,np.pi/4,*[float(a) for a in phi]]; ar=[]
  for a in candidates:ar.append((caps(a),a))
  # Finite context bearings (no site sweep or bulk local starts). Choosing the best observed bearing gives a witnessed side only, not a continuous upper bound.
  best,ang=max(ar);pens=caps(ang,True);rr.append(dict(xy=c.tolist(),disc_neighbor=float(dd[ix]),sampled_entrant_side=float(best),bearing=float(ang),full_max_penetration=float(pens.max()),penetrating_neighbors=int(np.sum(pens>1e-9)),summed_penetration=float(pens.sum()),nearby_tiles_3=int(len(ct.query_ball_point(c,3))),closest_three=ct.query(c,3)[1].tolist()))
 if not rr:return gupper,rr,[]
 # Score independent defects before optimization using worst required full-SAT correction as primary, shared support/total correction second. Distance 3.5..11 allows nonlocal physical interaction without selecting duplicate pockets.
 pair=[(max(r['full_max_penetration'],s['full_max_penetration']),r['summed_penetration']+s['summed_penetration'],i,j) for i,r in enumerate(rr) for j,s in enumerate(rr[:i]) if 3.5<=np.linalg.norm(np.array(r['xy'])-s['xy'])<=11]
 _,_,i,j=min(pair);return gupper,rr,[rr[i],rr[j]]
def chain(p):
 d=[]
 for k in (0,1):
  a=p[np.argsort(p[:,k],kind='stable')];v=np.ones(len(a))
  for j in range(1,len(a)):
   yy=abs(a[:j,1-k]-a[j,1-k]);w=np.sqrt(np.maximum(0,1-yy**2));v[j]=max(1.,(v[:j]+w).max())
  d.append(float(max(v)))
 return d
def go(src,out):
 out.mkdir(parents=True,exist_ok=True);res=[]
 for m in (0,2):
  path=src/f'witness_{m}.csv';p=placed(path);gu,rr,pair=candidates(p,T);res.append(dict(witness=m,input_sha=hashlib.sha256(path.read_bytes()).hexdigest(),input_side=length(p),strict_side=T,disc_radius_neighbor_upper=gu,min_mandatory_center_shift=1-gu,chain_lower_current=chain(p),above_radius_0p775=len(rr),pair=pair))
 (out/'preflight.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
if __name__=='__main__':go(*map(Path,sys.argv[1:3]))
