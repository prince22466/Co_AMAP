"""Center-only objective derived from exact elimination against inscribed neighbor disks."""
import math,json,csv,sys
import numpy as np
from pathlib import Path
from scipy.optimize import minimize
Q=math.pi/2;D=Q/2;M=(math.sqrt(2)+1)/2;CUT=math.sqrt(5)/2
def wrap(x):return (x+D)%Q-D
def delta(r):
 r=np.asarray(r);x=np.zeros_like(r);dx=np.zeros_like(r);m=(r>1)&(r<=CUT);v=r[m];x[m]=np.arccos(1/v);dx[m]=1/(v*np.sqrt(v*v-1));m=(r>CUT)&(r<M);v=r[m];y=v+.25/v;x[m]=D-np.arccos(y/np.sqrt(2));dx[m]=(1-.25/v**2)/np.sqrt(2-y*y);x[r>=M]=D;return x,dx
def wd(d):
 d=np.asarray(d);x=np.zeros_like(d);dx=np.zeros_like(d);m=(d>.5)&(d<1/math.sqrt(2));v=d[m];x[m]=D-np.arccos(np.sqrt(2)*v);dx[m]=np.sqrt(2)/np.sqrt(1-2*v*v);x[d>=1/math.sqrt(2)]=D;return x,dx
def wall(p,L):
 ds=np.c_[p[:,0],p[:,1],L-p[:,0],L-p[:,1]];i=np.argmin(ds,axis=1);return ds[np.arange(len(p)),i],np.array([[1,0],[0,1],[-1,0],[0,-1]])[i]
def cold(n,L,seed):
 rng=np.random.default_rng(seed);v=rng.uniform(.52,L-.52,(n*120,2));chosen=[int(rng.integers(len(v)))];d=np.ones(len(v))*999
 for _ in range(1,n):d=np.minimum(d,((v-v[chosen[-1]])**2).sum(1));chosen.append(int(np.argmax(d+rng.uniform(0,.15,len(d)))))
 return v[chosen]
def fn(z,n,L,loss=0.):
 p=z.reshape(n,2);ii,jj=np.triu_indices(n,1);u=p[jj]-p[ii];r=np.linalg.norm(u,axis=1);v=u/np.maximum(r[:,None],1e-10);e=np.maximum(1.000012-r,0);d,wg=wall(p,L);we=np.maximum(.50001-d,0);E=float(e@e+we@we);g=-2*we[:,None]*wg
 np.add.at(g,ii,2*e[:,None]*v);np.add.at(g,jj,-2*e[:,None]*v)
 if not loss:return E,g.ravel()
 # each center has only physical neighbors at distance <M, plus optional wall.
 # exact pairwise arc conflict is a necessary diagnostic; pairwise overlap of
 # arcs alone is not claimed to imply a global angular solution on a circle.
 k=np.where(r<M)[0];r=r[k];u=u[k];v=v[k];I=np.r_[ii[k],jj[k]];J=np.r_[jj[k],ii[k]];rad,dp=delta(r);x=np.r_[rad,rad];t=np.tile(np.arctan2(u[:,1],u[:,0]),2);b=np.r_[np.c_[-v[:,1],v[:,0]]/r[:,None],-np.c_[-v[:,1],v[:,0]]/r[:,None]];db=np.r_[dp[:,None]*v,-dp[:,None]*v];wa,wp=wd(d);cur=0.
 for i in range(n):
  ix=np.where(I==i)[0];s=len(ix)
  if not s:continue
  # Pair incl a virtual wall axis. Wall axis fixed, width depends on center.
  T=np.r_[t[ix],0.];X=np.r_[x[ix],wa[i]];a,c=np.triu_indices(s+1,1);bt=wrap(T[a]-T[c]);ee=np.maximum(abs(bt)-X[a]-X[c],0);cur+=float(ee@ee);k1=2*loss*ee;phase=np.zeros(s+1);width=np.zeros(s+1);np.add.at(phase,a,k1*np.sign(bt));np.add.at(phase,c,-k1*np.sign(bt));np.add.at(width,a,-k1);np.add.at(width,c,-k1);G=phase[:-1,None]*b[ix]+width[:-1,None]*db[ix];np.add.at(g,J[ix],G);g[i]+=width[-1]*wp[i]*wg[i]-np.sum(G,axis=0)
 return E+loss*cur,g.ravel()
def arcs(P,L):
 ds,_=wall(P,L);ww,_=wd(ds);res=[]
 for i,p in enumerate(P):
  v=P-p;r=np.linalg.norm(v,axis=1);js=np.where((r<M)&(np.arange(len(P))!=i))[0];dd,_=delta(r[js]);a=np.arctan2(v[js,1],v[js,0])%Q
  aa=np.r_[a,0.];hh=np.r_[dd,ww[i]];end=np.unique(np.r_[0.,Q,(aa-hh)%Q,(aa+hh)%Q]);iv=[]
  for l,h in zip(end,end[1:]):
   if np.all(abs(wrap((l+h)/2-aa))<=hh+1e-14):iv.append((float(l),float(h)))
  # End-only singleton points are tested as well.
  for l in end[:-1]:
   if np.all(abs(wrap(l-aa))<=hh+1e-14)and not any(x-1e-14<=l<=y+1e-14 for x,y in iv):iv.append((float(l),float(l)))
  res.append(dict(intervals=iv,raw_targets=aa.tolist(),halfwidths=hh.tolist()))
 return res
def geom(q,a):
 d=q[1]-q[0];u=np.exp(1j*np.asarray(a[0]))[:,None];v=np.exp(1j*np.asarray(a[1]))[None,:];z=d[0]+1j*d[1];f=u.conj()*v;r=.5*(1+abs(f.real)+abs(f.imag));xi=u.conj()*z;xj=v.conj()*z;return np.maximum(np.maximum(abs(xi.real),abs(xi.imag)),np.maximum(abs(xj.real),abs(xj.imag)))-r
def decode(P,L,ivs):
 m=len(P);A=[]
 for z in ivs:
  v=list(np.arange(16)*Q/16)
  for b,e in z['intervals']:
   if e-b>1e-10:v.extend([b+(e-b)*t for t in (0.,.25,.5,.75,1.)])
   else:v.append(b)
  A.append(np.unique(np.round(np.array(v)%Q,12)))
 dw,_=wall(P,L);walls=[d-.5*(np.cos(a)+np.sin(a))for d,a in zip(dw,A)];g=[];edges=[]
 for i in range(m):
  for j in range(i):
   if np.linalg.norm(P[i]-P[j])>1.45:continue
   edges.append((i,j));g.append(geom([P[i],P[j]],[A[i],A[j]]))
 # Exact finite angle compatibility at stated slack (not a continuous feasibility proof).
 def solve(thresh):
  domains=[sum(1<<int(i)for i in np.where(v>=thresh+1e-10)[0])for v in walls];near=[[]for _ in range(m)];mats={}
  for (i,j),gg in zip(edges,g):
   z=(gg>=thresh+1e-10);mats[i,j]=[sum(1<<int(k)for k in np.flatnonzero(row))for row in z];mats[j,i]=[sum(1<<int(k)for k in np.flatnonzero(row))for row in z.T];near[i].append(j);near[j].append(i)
  def dfs(D):
   nonlocal nodes
   nodes+=1
   if nodes>160:return None
   D=D.copy();stack=list(mats)
   while stack:
    i,j=stack.pop()
    if not D[i]or not D[j]:return None
    h=D[i];old=h;new=0
    while h:
     b=h&-h;h-=b;k=b.bit_length()-1
     if mats[i,j][k]&D[j]:new|=b
    if not new:return None
    if old!=new:
     D[i]=new;stack.extend((k,i)for k in near[i] if k!=j)
   if not all(D):return None
   sz=[(z.bit_count(),-len(near[i]),i)for i,z in enumerate(D)if z.bit_count()>1]
   if not sz:return np.array([a[z.bit_length()-1]for a,z in zip(A,D)])
   _,_,i=min(sz);h=D[i];D1=D.copy()
   while h:
    b=h&-h;h-=b;D1[i]=b;out=dfs(D1)
    if out is not None:return out
   return None
  nodes=0;z=dfs(domains);return z,nodes
 for t in [0,-.005,-.015,-.035,-.07,-.12,-.20,-.35,-.65]:
  z,k=solve(t)
  if z is not None:return z,t,k
 return np.zeros(m),-1,0
