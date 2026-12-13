import numpy as np,math,itertools,csv
a=np.array([[float(r[k])for k in ('x','y','angle')]for r in csv.DictReader(open('submissions/submission_13.csv'))if r['n']=='264'])
a[:,2]=(a[:,2]+math.pi/4)%(math.pi/2)-math.pi/4
ids=np.flatnonzero(abs(a[:,2])>.002)
axIds=np.flatnonzero(abs(a[:,2])<=.002)
Z=.9999;W=16.777;p=.88
import scipy.sparse as sp, scipy.optimize as so,time,resource
import json,sys
def weights(m=3,d=.03,r=.03,roles=ids,extra=None):
 t=time.process_time()
 tick=np.arange(m*16);phi=np.linspace(.78,.998,m)
 z=.9999
 X=z*(tick//m)+phi[tick%m]
 n=len(X)
 A=sp.diags(np.ones((m,n)),offsets=range(m),shape=(n+1-m,n),format='csr')
 U=sp.kron(A,A,format='csr')
 xx,yy=np.meshgrid(X,X)
 yy=yy.ravel();xx=xx.ravel()
 mask=[]
 for x,y,a0 in a[roles]:
    c=np.cos(a0);s=np.sin(a0)
    dx=xx-x;dy=yy-y
    mask.append(np.maximum(abs(c*dx+s*dy),abs(c*dy-s*dx))<.5/(1+r)-(abs(c)+abs(s))*d)
 V=sp.csr_matrix(np.array(mask,dtype='i'))
 K=sp.bmat([[U,None],[V,sp.eye(len(mask))]],format='csr')
 B=np.ones(K.shape[0]);C=np.ones(K.shape[1])
 return K,B,C,V,X
def scarce(m,d,r,amt):
   t=time.process_time(); A,b,c,V,X=weights(m,d,r)
   s=len(ids)
   E=sp.eye(s,format='csr')
   B=sp.vstack([sp.hstack([-A,sp.csr_matrix((A.shape[0],s))]),sp.hstack([sp.csr_matrix((s,len(c)-s)),-E,E]),sp.csr_matrix(np.r_[c,np.zeros(s)][None,:])],format='csr')
   C=np.r_[np.zeros(len(c)),-np.ones(s)]
   z=so.linprog(C,B,np.r_[-b,np.zeros(s),264],method='highs-ds',bounds=[(0,None)]*len(c)+[(0,amt)]*s,options={'threads':1,'time_limit':10})
   print(m,d,r,amt,z.fun,time.process_time()-t,flush=True)
   if z.success:
      R=z.x[:len(c)];print([int(i)for i,q in zip(ids,R[-s:])if q>1e-7],sum(R[-s:]),np.sum(R>1.e-7),min(R[R>1.e-7]),flush=True)
      return z.x[:len(c)],X,A

R,X,A=scarce(3,.03,.01,1)
assert np.max(abs(R-R.round()))<1e-5
P=np.flatnonzero(R[:len(X)**2]>.5)
obj=dict(points=[[int(k%len(X)),int(k//len(X))]for k in P],private=[int(i)for i,q in zip(ids,R[len(X)**2:])if q>.5])
assert len(P)==258 and len(obj['private'])==6
with open(sys.argv[1],'w')as f:json.dump(obj,f,separators=(',',':'),sort_keys=True);f.write('\n')
print('cpu',time.process_time(),'peak',resource.getrusage(0).ru_maxrss)

