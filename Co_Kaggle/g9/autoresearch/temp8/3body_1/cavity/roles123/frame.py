"""Frame support-event enumeration and an independent guarded continuous lower bound."""
import numpy as np,json,math
from scipy.spatial import ConvexHull
from mpmath import iv
from decimal import Decimal
P=np.pi
def vertices(p):
 c=np.cos(p[:,2]);s=np.sin(p[:,2]);return p[:,None,:2]+np.array([[[x*a-y*b,x*b+y*a] for x,y in [(-.5,-.5),(-.5,.5),(.5,.5),(.5,-.5)]] for a,b in zip(c,s)])
def rot(p,a):
 q=p.copy();c=np.cos(a);s=np.sin(a);q[:,:2]=q[:,:2]@np.array([[c,s],[-s,c]]);q[:,2]+=a;return q
def support(v,a):
 c=np.cos(a);s=np.sin(a);x=v@np.array([c,-s]);y=v@np.array([s,c]);return [np.argmin(x),np.argmin(y),np.argmax(x),np.argmax(y)],[np.ptp(x),np.ptp(y)]
def exactish(p):
 v=vertices(p).reshape(-1,2);h=ConvexHull(v);vh=v[h.vertices];e=np.roll(vh,-1,axis=0)-vh;t=list(np.unique(np.round((-np.arctan2(e[:,1],e[:,0]))%(P/2),14)));edges=np.unique([0,*t,P/2]);cands=list(edges);domains=[]
 for l,r in zip(edges,edges[1:]):
  if r-l<1e-12:continue
  t=(l+r)/2;ii,ss=support(v,t);dl=v[ii[2]]-v[ii[0]];db=v[ii[3]]-v[ii[1]]
  # width x - width y = A cos t + B sin t
  a,b=dl[0]-db[1],-dl[1]-db[0];q=np.arctan2(-a,b)%P
  if l<q<r:cands.append(q)
  domains.append([float(l),float(r),[int(k//4) for k in ii]])
 ent=[(float(max(support(v,a)[1])),float(a)) for a in cands];return min(ent),domains
def rigid_lower(raw):
 # All source decimal corners enclosed to 40 decimal places using interval arithmetic,
 # then globally enclose the rigid orientation bound via integer projected diameters
 # of actual vertex differences. Angle parametrization t=tan(theta/2), rational endpoints.
 import csv,io
 rows=list(csv.DictReader(io.StringIO(raw.decode())));iv.dps=44;scale=10**14;approx=[];E=[]
 for z in rows:
  x,y,a=[iv.mpf(z[k]) for k in ('x','y','angle')];c,s=iv.cos(a),iv.sin(a)
  for u,v in [(-.5,-.5),(-.5,.5),(.5,.5),(.5,-.5)]:
   two=[x+u*c-v*s,y+u*s+v*c];ent=[int(round(float(w.mid)*scale)) for w in two]
   for n,w in zip(ent,two):assert w*scale>n-2 and w*scale<n+2
   approx.append(ent)
 V=np.asarray(approx,dtype=np.int64);vf=V/scale;from fractions import Fraction as F
 N=2048;low=None
 def xy(t,axis,x,y):
  if axis==1:x,y=y,-x
  return F(x*(N*N-t*t)-y*2*t*N,scale*(N*N+t*t))
 for i in range(N):
  a=2*np.arctan((i+.5)/N);ix,sy=support(vf,a);bounds=[]
  for k in (0,1):
   x,y=map(int,V[ix[k+2]]-V[ix[k]]);bounds.append(min(xy(i,k,x,y),xy(i+1,k,x,y))-F(8,scale))
  b=max(bounds);assert b>0
  low=b if low is None else min(low,b)
 return dict(rational_floor=str(low),lower=float(low),intervals=N,corner_coordinate_error_lt=2/scale,method='On each interval, witness a positive x or y projection of one actual corner pair; projection is concave in theta when positive, so rational endpoint projections lower bound the interval. Use outward corner error.')
