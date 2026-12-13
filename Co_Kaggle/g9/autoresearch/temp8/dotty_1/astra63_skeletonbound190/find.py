"""Optional pressure discovery, not used by replay. Usage: python find.py NEWFILE."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import json,sys
import numpy as np,math,itertools
from scipy import sparse,optimize
from functools import lru_cache
def slots():
 return [(i/5,j/5,p)for i in range(32)for j in range(i+1)for t in slopes for p in (t,-t)]+[(i/math.sqrt(2),j/math.sqrt(2),0)for i in range(-8,9)for j in range(-8,9)if(i+j)%2==0]

def build(z):
   S=slots()
   x,y,p=np.array(S).T
   c=np.where(p==0,math.sqrt(.5),1/np.sqrt(1+p*p))
   s=np.where(p==0,math.sqrt(.5),p*c)
   C=len(S)
   masks=[(j,k,0)for j in range(7)for k in range(j,7)]+[(j,k,t)for j in range(7)for k in range(7)for t in z]
   ixmap={v:i for i,v in enumerate(masks)}
   r=[];cc=[];cost=[]
   for i,(j,k,t)in enumerate(masks):
      centers=set()
      yp=k+t
      for a in [-1,1]:
       for b in [-1,1]:
        centers.add((a*j,b*yp));centers.add((b*yp,a*j))
      cost.append(len(centers))
      for X,Y in centers:
       ix=np.where((np.abs(x-X)<.71)&(np.abs(y-Y)<.71))[0]
       dx=x[ix]-X;dy=y[ix]-Y
       live=ix[np.where(np.maximum(abs(dx*c[ix]+dy*s[ix]),abs(dx*s[ix]-dy*c[ix]))<.5-1e-8-np.where(p[ix]==0,dd,rr))[0]]
       r.extend(live);cc.extend([i]*len(live))
   aux=len(masks)
   d=len(masks)+49+145
   vals=[1]*len(r);rhs=[1]*C
   for j in range(145):
      r.append(C-j-1);cc.append(aux+49+j);vals.append(1)
   for j in range(7):
    for k in range(j,7):
     r.extend([len(rhs)]*3);cc.extend([ixmap[j,k,0],aux+j*7+k,aux+k*7+j]);vals.extend([1,1,1]);rhs.append(1)
   for j in range(7):
    for k in range(7):
     for i in range(len(z)+1):
       r.append(len(rhs));cc.append(aux+j*7+k);vals.append(-1)
       for u in range(len(z)):
        r.append(len(rhs));vals.append(1)
        if u<i:cc.append(ixmap[j,k,z[u]])
        elif k==0:cc.append(ixmap[j,0,z[-u-1]])
        else:cc.append(ixmap[j,k-1,z[u]])
       rhs.append(0)
   H=sparse.coo_matrix((vals,(r,cc)),shape=(len(rhs),d)).tocsr()
   return H,np.r_[cost,np.zeros(49),np.ones(145)],masks,S,np.array(rhs)
def opt(z):
 G,cost,labels,S,B=build(z)
 A=G;c=cost;r=optimize.linprog(c,A_ub=-A,b_ub=-B,options={'threads':1})
 print(r.fun,'r,d,a',[-sum(v)for v in [r.ineqlin.marginals[:len(S)-145],r.ineqlin.marginals[len(S)-145:len(S)],r.ineqlin.marginals[len(S):len(S)+28]]],sum(r.x>1e-9))
 return G,cost,labels,S,r

a=[0.012,0.035,0.055,0.076,0.085,0.115,0.129,0.15,0.175,0.185,0.21,0.23,0.245,0.277,0.296,0.31,0.327,0.35,0.365,0.3708,0.38,0.394,0.425,0.447,0.475,0.486]
z=sorted(a+[1-t for t in a])
if __name__=='__main__':
    out=[]
    for rr,slopes in [(.001,[.75]),(.005,[.75,5/12,8/15,7/24]),(.001,[.75,5/12,8/15,7/24])]:
        dd=rr
        H,c,labels,sets,res=opt(z)
        assert res.success
        weights=[[j,k,round(t*10000),int(np.ceil(v*10**9))+8] for (j,k,t),v in zip(labels,res.x)if v>1e-10]
        out.append(dict(scale=10**9,erosion=round(10000*rr),types=len(slopes),weights=weights))
        with open(sys.argv[1],'w')as f:json.dump(out,f,separators=(',',':'))
