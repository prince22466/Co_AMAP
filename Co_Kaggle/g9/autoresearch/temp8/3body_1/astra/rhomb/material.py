"""Finite two-layer four-track material test; integer lattice geometry."""
import hashlib,json,sys,math,itertools
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
U=np.array([[20,0],[16,12],[0,20],[-12,16]],dtype=np.int64);S=np.array([2,2,2,2]);SEEDS=range(3191,3207);CLIP=79 # 3.95
def need(c,m):
 if not c:raise ValueError(m)
def poly(P,a,b):
 return np.array([P,P+a,P+a+b,P+b],dtype=np.int64)
def braid(seed=None):
 w=[0,0,1,1,2,2,3,3];rng=None if seed is None else np.random.default_rng(seed);f=[];pair=[];word=[]
 while w!=[3,3,2,2,1,1,0,0]:
  opts=[i for i in range(len(w)-1)if w[i]<w[i+1]];i=opts[0] if rng is None else int(rng.choice(opts));a,b=w[i:i+2];p=U[w[:i]].sum(axis=0)if i else np.array([0,0]);f.append(poly(p,U[a],U[b]));pair.append([a,b]);word.append(i);w[i:i+2]=b,a
 return np.array(f),np.array(pair),word
def normals(P):
 d=np.roll(P,-1,axis=-2)-P;return np.stack([-d[...,1],d[...,0]],axis=-1)
def cross(A,B):return A[...,0]*B[...,1]-A[...,1]*B[...,0]
H=np.array([[0,0],[40,0],[72,24],[72,64],[48,96],[8,96],[-24,72],[-24,32]],dtype=np.int64) # computed precisely via forward and reverse generator chains
def host():return np.array([np.sum(U[:i]*2,axis=0)for i in range(5)]+[np.sum(U[i:]*2,axis=0)for i in range(1,4)])
H=host()
def inside(p,h):
 d=np.roll(h,-1,axis=0)-h;return np.min(cross(d[None,:,None,:],p[:,None,:,:]-h[None,:,None,:]),axis=(1,2))>=0
def interferes(P,Q):
 # Returns P_i interior overlaps Q (one face). Each candidate has same edge directions in a batch.
 if len(P)==0:return np.zeros(0,dtype=bool)
 ax=np.concatenate([normals(P[0])[:2],normals(Q)[:2]]);tp=P@ax.T;v=Q@ax.T;return np.all((tp.min(1)<v.max(0))&(tp.max(1)>v.min(0)),axis=1)
def adjacent(f,p,q):return len({tuple(v)for v in f[p]}&{tuple(v)for v in f[q]})>=2
def connected(f,t):
 if not t:return False
 visited={t[0]}
 while 1:
  w={a for a in t if any(adjacent(f,a,b)for b in visited)}|visited
  if w==visited:return len(w)==len(t)
  visited=w
def candidates(f,pairs):
 orig=np.flatnonzero([U[a]@U[b]==0 for a,b in pairs]).tolist();slack=[j for j in range(len(f))if j not in orig];ret=[];meta=[]
 # centers fixed integers with step 2/20, up to 2 bearings; global boxes and SAT exact.
 yy,xx=np.meshgrid(np.arange(0,97,2),np.arange(-24,73,2));cent=np.c_[xx.ravel(),yy.ravel()]
 for a,b in [(0,2),(1,3)]:
  corners=poly(-(U[a]+U[b])//2,U[a],U[b]);P=cent[:,None,:]+corners[None,:,:];c=cent[inside(P,H)];P=c[:,None,:]+corners
  keep=np.ones(len(P),dtype=bool)
  for j in orig:keep&=~interferes(P,f[j])
  P=P[keep];c=c[keep];crossed=np.stack([interferes(P,f[j])for j in slack],axis=1)
  for r,q in enumerate(P):
   t=[slack[j]for j in np.flatnonzero(crossed[r])]
   if not 2<=len(t)<=4 or not connected(f,t):continue
   ret.append(q);meta.append([int(c[r,0]),int(c[r,1]),a,*t])
 return orig,np.array(ret),meta
def evaluate(f,pairs,seed):
 orig,P,M=candidates(f,pairs);origpol=f[orig];rng=np.random.default_rng(seed+531)
 # score all identical clipped windows vs raw faces, then prioritize eligible sites in seeded order.
 if len(P):keys=rng.random(len(P))
 else:keys=np.zeros(0)
 offsets=[(x,y)for x in range(-24,-6,4)for y in range(0,18,4)] # same 25 windows/arm, plus whole-host
 windows=[(u,v,CLIP)for u,v in offsets]+[(-24,0,96)]
 data=[]
 for x,y,L in windows:
  def isin(z):return ((z.min(axis=1)>=[x,y])&(z.max(axis=1)<=[x+L,y+L])).all(1)
  o=np.flatnonzero(isin(origpol)).tolist();eligible=np.flatnonzero(isin(P)).tolist()if len(P)else[];order=sorted(eligible,key=lambda j:keys[j]);sel=[]
  for j in order:
   if not sel or not any(interferes(P[j:j+1],P[k])[0]for k in sel):sel.append(j)
  data.append(dict(window=[x,y,L],faces=[orig[k]for k in o],extra=[M[j]for j in sel],count=len(o)+len(sel),face_count=len(o)))
 best=max(data[:-1],key=lambda r:(r['count'],r['face_count']));face=max(data[:-1],key=lambda r:r['face_count'])['face_count'];return dict(pose_candidates=len(P),whole=data[-1],best=best,clip_raw=face,all_counts=[[r['face_count'],r['count']]for r in data])
def micro():
 a=np.array([20,0]);b=np.array([12,16]);h=poly(np.array([0,0]),2*a,2*b);c=a+b;p=poly(c-np.array([10,10]),np.array([20,0]),np.array([0,20]));d=np.roll(h,-1,axis=0)-h;v=cross(d[:,None,:],p[None,:,:]-h[:,None,:]);need(v.min()>0 and abs(cross(a,b))<400,'micro');return dict(denominator=20,face_area_numerator=int(cross(a,b)),unit_area_numerator=400,min_oriented_doubled_area=int(v.min()),unit=p.tolist())
def main():
 out=[]
 for seed in SEEDS:
  for lane,key in [('fixed',None),('word',seed)]:
   f,p,w=braid(key);d=evaluate(f,p,seed);out.append(dict(seed=seed,lane=lane,word=w,**d))
 return dict(micro=micro(),sets=out)
if __name__=='__main__': print(json.dumps(main(),indent=1))
