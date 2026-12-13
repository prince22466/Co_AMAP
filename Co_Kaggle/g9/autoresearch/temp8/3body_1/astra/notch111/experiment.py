"""Alter the macros, then arbitrary-bearing incircle capacity and finite constructions."""
import math,sys,json,time,csv,itertools,pathlib
from decimal import Decimal as D
import numpy as np
from scipy.ndimage import label,find_objects
from scipy.spatial import cKDTree
from shared import geom,matrix,checks,P,EPS
L=10.999;S=10**6;Z=10999000; H=10000;R=7080;T=705000
def make(mode):
 side=8 if mode not in ('tips','toy','toyfull','toywide','toywidefull','square') else 7
 if mode in ('toy','toyfull','toywide','toywidefull'):side=3;m=3;L0=6.1 if 'wide' in mode else 5.98;a=2
 else:m=7;L0=L;a=3
 b=geom(a,1,L0)[:-1]; c=L0/2
 g=[];holes=[]
 for i in range(side):
  for j in range(m):
   if mode in ('tips','toy','toywide','truncate') and (i,j) in ((0,m-1),(side-1,0)):
    holes.append((i,j));continue # northwest/southeast parameter corners = actual left/right tips
   u=(i-(side-1)/2)*P;v=(j-(m-1)/2)*P
   g.append([c+(u-v)/math.sqrt(2),c+(u+v)/math.sqrt(2),math.pi/4])
 g=np.array(g);keep=matrix(b,g).min(1)>2e-7
 return np.vstack([b[keep],g]),dict(corners_retained=int(keep.sum()),grain=len(g),notches=b[~keep].tolist(),tips=holes),L0
def outer(b,L0):
 Z=int(round(L0*S));u=np.arange((Z+H-1)//H,dtype=np.int64)*H+H//2;u=u[(u+H//2>=S//2)&(u-H//2<=Z-S//2)];X,Y=np.meshgrid(u,u);x=X.ravel();y=Y.ravel()
 # each serialized coordinate rounded to nearest micron, at most .71 micron Euclidean error;
 # inscribed proxies are inset by >2 micron. Distances and inequalities all integral.
 for xx,yy,a in b:
  assert max(abs(xx),abs(yy))<15 and (a==0 or abs(a-math.pi/4)<1e-14)
  dx=x-int((D(format(xx,'.16g'))*S).to_integral_value());dy=y-int((D(format(yy,'.16g'))*S).to_integral_value())
  if not a:
   d=np.maximum(abs(dx)-499998,0)**2+np.maximum(abs(dy)-499998,0)**2;ko=d>=(S//2-R)**2
  else:
   d=np.maximum(abs(dx+dy)-707103,0)**2+np.maximum(abs(dx-dy)-707103,0)**2;ko=d>=2*(S//2-R)**2
  x=x[ko];y=y[ko]
 shape=(int(u.max()//H)+1,)*2;mask=np.zeros(shape,bool);mask[y//H,x//H]=True
 lab,num=label(mask,structure=np.ones((3,3)));labid=lab[y//H,x//H]; parts=[np.stack([x[labid==i],y[labid==i]],1) for i in range(1,num+1)]
 return parts
def axis_cover(p):
 # one component: choose best rectangular grid origin mod T. Construct a bona fide
 # cover: count every occupied square, including both if a pixel crosses an edge.
 best=None
 for rot in (False,True):
  # optionally diagonal coordinates. X=x+y/Y=x-y; transformed .997-square has physical diameter .997.
  s=997000 if rot else T;d=H if rot else H//2
  z=np.stack([p.sum(1),p[:,0]-p[:,1]],1) if rot else p
  lo=z.min(0)-d
  # offsets nonnegative extend grid left, up to 1 period, test finite placements
  for i,j in itertools.product((0,80000,180000,280000,400000,540000),repeat=2):
   org=lo-[i,j]; pp=(z-org); qa=(pp-d)//s;qb=(pp+d)//s
   tags=set()
   for ax,ay in itertools.product((qa[:,0],qb[:,0]),(qa[:,1],qb[:,1])):
    tags.update(np.unique(ax*32+ay).tolist()) # all grid indices lie within [0,31]
   if best is None or len(tags)<best['cap']:
    best=dict(cap=len(tags),rot=rot,origin=org.tolist(),width=s,indices=sorted([divmod(a,32) for a in tags]))
 return best
def pre(mode):
 b,d,L0=make(mode);pts=outer(b,L0)
 covers=[axis_cover(p) for p in pts]
 result=dict(mode=mode,base=len(b),L=L0,shape=d,component_sizes=[len(p) for p in pts],covers=covers,upper=len(b)+sum(a['cap'] for a in covers))
 pathlib.Path(f'screen_{mode}.json').write_text(json.dumps(result,indent=2)+'\n')
 print(mode,len(b),len(pts),[a['cap'] for a in covers],result['upper'],flush=True)
 return result
if __name__=='__main__': 
 for arg in sys.argv[1:]:pre(arg)
