"""A conservative integer SAT graph and exact weighted Motzkin-Straus rounding certificate."""
import math,csv
from fractions import Fraction as F
from functools import lru_cache
import numpy as np
A=10**8
def need(o,msg):
 if not o:raise ValueError(msg)
@lru_cache(None)
def basis(t):
 t=F(t);need(abs(t)<1.6,'range')
 # Taylor degree 28 / 29 remainder <1.6^30/30! <1e-25.
 c=sum((-1)**k*t**(2*k)/math.factorial(2*k)for k in range(15));s=sum((-1)**k*t**(2*k+1)/math.factorial(2*k+1)for k in range(15));return round(c*A),round(s*A)
def proof(path,L):
 rs=list(csv.DictReader(open(path)));need(len(rs)<3000 and len(rs)>0,'size');mass=np.array([int(r['mass'])for r in rs],dtype=np.int64);need((mass>0).all()and mass.sum()<11000000,'mass overflow')
 vals=[(round(F(r['x'])*A),round(F(r['y'])*A),*basis(r['angle']))for r in rs];x,y,c,s=np.array(vals,dtype=np.int64).T
 Z=round(F(str(L))*A);need(((x>=0)&(x<=Z)&(y>=0)&(y<=Z)).all()and Z<=10*A,'coordinate bounds')
 # Each coordinate rounded to within .5/A; each component error <1/A.
 # Sum of component errors plus rounding slack <4/A, sufficient wall certification.
 need((2*np.minimum.reduce([x,y,Z-x,Z-y])>=abs(c)+abs(s)+4).all(),'wall')
 G=np.zeros((len(rs),len(rs)),dtype=np.int8)
 for i in range(len(rs)):
  dx=x-x[i];dy=y-y[i];dd=np.maximum.reduce([abs(dx*c[i]+dy*s[i]),abs(dx*s[i]-dy*c[i]),abs(dx*c+dy*s),abs(dx*s-dy*c)])
  # In A-scaled units doubled projected displacement error <44*A, radius
  # error <10*A; a further conservative guard uses 72*A. All int64 products bounded.
  rr=A*A+abs(c*c[i]+s*s[i])+abs(c*s[i]-s*c[i]);G[i]=2*dd<rr+72*A
 need(np.array_equal(G,G.T) and np.diag(G).all(),'asymmetric graph')
 mu=G@mass;tot=int(mass.sum());energy=int(mass@mu);f=energy;w=mass.copy();live=np.ones(len(w),bool);moves=0
 for i in range(len(w)):
  while live[i]:
   ids=np.where(live&G[i])[0];ids=ids[ids!=i]
   if not len(ids):break
   j=ids[0];keep,dead=(i,j)if mu[i]<=mu[j]else(j,i);m=w[dead];delta=2*int(m)*(int(mu[keep])-int(mu[dead]));need(delta<=0,'nondecrease');f+=delta;mu+=m*(G[:,keep].astype(np.int64)-G[:,dead]);w[keep]+=m;w[dead]=0;live[dead]=False;i=keep;moves+=1
 idx=np.where(live)[0];need(G[np.ix_(idx,idx)].sum()==len(idx) and f==int(w@w) and tot==w.sum(),'rounding proof')
 lb=(tot*tot+energy-1)//energy;need(lb<=len(idx),'illegal bound')
 return dict(support=len(rs),positive_mass_sum=tot,integer_quadratic_energy=energy,certified_floor_count=lb,independent_decode=len(idx),integer_merges=moves)
