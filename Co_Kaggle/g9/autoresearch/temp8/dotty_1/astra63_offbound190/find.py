"""Optional dual discovery; supply a scratch destination. Verification does not use this."""
import os,sys
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from scipy import optimize,sparse
import itertools,time
from pathlib import Path
import json
def orbits(x,y,parity=False):
 a,b=np.maximum(np.abs(x),np.abs(y)),np.minimum(np.abs(x),np.abs(y))
 if parity:
    a//=2;b//=2
 return a*(a+1)//2+b+(630 if parity else 0)
def prices():
 g=np.arange(-34,35)
 u,v=np.meshgrid(g,g)
 i,j=np.meshgrid(2*np.arange(-35,35)+1,2*np.arange(-35,35)+1)
 return np.bincount(np.r_[orbits(u,v).ravel(),orbits(i,j,1).ravel()])
def groups():
 for c,d,h,bound in ((1,0,2,32),(4,3,12,791),(1,1,3,63)):
    k=c*c+d*d
    for a in range(k):
       b,=[x for x in range(k)if (c*a+d*x)%k==0 and (c*x-d*a)%k==0]
       u0=(c*a+d*b)//k;v0=(c*b-d*a)//k
       p=np.arange(-5,6)
       x,y=np.meshgrid(p,p)
       shift=[(0,0)]if c==d else itertools.product([-1,1],repeat=2)
       mask=(abs(c*x+d*y-u0)<=h)&(abs(c*y-d*x-v0)<=h)
       X=x[mask];Y=y[mask]
       i,j=np.meshgrid(np.arange(33),np.arange(33));live=(k*i+a<=bound)&(k*j+b<=bound)
       if c==d or d==0:live&=i>=j
       i=i[live,None];j=j[live,None]
       ok=(abs(i+X).max(1)<=34)&(abs(j+Y).max(1)<=34);i=i[ok];j=j[ok];assert X.size>20
       A=orbits(i+X,j+Y)
       for du,dv in shift:
          rx=x*2+1;ry=y*2+1
          mask=(abs(c*rx+d*ry-2*u0-du)<=2*h)&(abs(c*ry-d*rx-2*v0-dv)<=2*h)
          X=rx[mask];Y=ry[mask]
          ok=(abs(2*i+X).max(1)<=69)&(abs(2*j+Y).max(1)<=69);assert X.size>20
          B=orbits(2*i+X,2*j+Y,1)
          yield (c,d,h,du,dv),np.hstack([A,B])[ok],np.hstack([i*k+a,j*k+b])[ok]
def matrix():
 masks=[];stats=[];indices=[]
 for g,m,coords in groups():
    masks.append(sparse.csr_matrix((np.ones(m.size),(np.repeat(np.arange(len(m)),m.shape[1]),m.ravel())),shape=(len(m),1260)))
    stats.append(g);indices.append(coords)
 return sparse.vstack(masks),stats,indices
def load():
 w=np.array(json.loads((Path(__file__).resolve().parent.parent/'astra63_skeleton190'/'weights.json').read_text()))
 return np.r_[w[:630],np.repeat(w[630:][::-1].cumsum()[::-1],np.arange(1,36))]

def active(num=24,th=.005):
 t=time.process_time()
 G,stats,x=matrix();c=prices();w=load()
 print(G.shape,np.min(G@w),c@w,time.process_time()-t,flush=True)
 a=G@w<10000003+th*10**7
 # trust relative to old weights
 for j in range(num):
    print('active',a.sum(),time.process_time()-t,flush=True)
    b=.08
    bounds=np.c_[np.maximum(0,w/10**7-b),np.minimum(1,w/10**7+b)]
    r=optimize.linprog(c,A_ub=-G[a],b_ub=-np.ones(a.sum()),bounds=bounds,method='highs-ipm',options={'threads':1,'time_limit':30})
    print(r.success,r.fun,time.process_time()-t,flush=True)
    if not r.success:break
    z=G@r.x
    print('minimum',z.min(),'viol',(z<1-1e-8).sum(),flush=True)
    if z.min()>=1-1e-7:
        y=np.maximum(np.ceil(r.x*1e9).astype('int64'),0)
        if min(G@y)<10**9:y+=1
        assert min(G@y)>=10**9
        return y
    a[np.argsort(z)[:min(450,int((z<1-1e-8).sum()))]]=True
    if time.process_time()-t>40:break
if __name__=='__main__':
    y=active()
    if y is None:raise RuntimeError('No verified result')
    print('cost',prices()@y)
    Path(sys.argv[1]).write_text(json.dumps(y.tolist(),separators=(',',':'))+'\n')
