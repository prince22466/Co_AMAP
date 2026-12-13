import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
def marks():
  # shape in U,V marker lattice, centered at (b,0), transform coefficients (u,v), halfspan h
  # marker grid all x,y integer. Secondary grid half displaced in both x,y.
  x,y=np.meshgrid(np.arange(-10,11),np.arange(-10,11))
  row=[]
  data=[]
  for u,v,h,maxP,upperD in ((1,0,2,1,32.),(4,3,12,25,31.64),(1,1,3,2,31.99)):
    scale=u*u+v*v
    for b in range(maxP):
      l,k=np.meshgrid(np.arange(-5,35),np.arange(-5,35))
      s=l*scale+u*b;t=k*scale+v*b
      mask=(s>=0)&(t>=0)&(s<=upperD*scale+1e-8)&(t<=upperD*scale+1e-8)
      if u==1:mask&=s>=t
      L=l[mask,None];R=k[mask,None]
      def hit(a,b0):
        high=np.maximum(abs(a),abs(b0)).astype(int)
        low=np.minimum(abs(a),abs(b0)).astype(int)
        return high*(high+1)//2+low
      U=u*x+v*y-b
      V=u*y-v*x
      in1=(abs(U)<=h)&(abs(V)<=h)
      X=L+x[in1];Y=R+y[in1]
      ok=((abs(X)<35)&(abs(Y)<35)).all(1)
      X=X[ok];Y=Y[ok];L=L[ok];R=R[ok]
      row.append(hit(X,Y))
      q=[]
      for d,e in ([(0,0)]if u+v==2 else [(i,j)for i in [-1,1]for j in [-1,1]]):
        in2=(abs(2*U+u+v-d)<=2*h)&(abs(2*V+u-v-e)<=2*h)
        A=L+x[in2];B=R+y[in2]
        out=np.maximum(abs(2*A+1),abs(2*B+1))//2
        q.append(np.sort(out,1))
      # worst (largest radius) among the possible sorted radii, valid for a radially decreasing suffix
      q=np.maximum.reduce(q)
      D=np.bincount((q+36*np.arange(len(q))[:,None]).ravel(),minlength=36*len(q)).reshape(len(q),36)
      data.append(np.cumsum(D,1)[:,:35])
  w=np.concatenate([np.array([8 if x!=y and y else 4 if x else 1 for x in range(35)for y in range(x+1)]),(np.arange(1,36)*2)**2])
  X=sp.vstack([sp.csr_matrix((np.ones(k.size),(np.repeat(np.arange(len(k)),k.shape[1]),k.ravel())),shape=(len(k),630))for k in row],format='csr')
  return X,w,np.vstack(data)
def find():
 M,W,Z=marks();F=sp.hstack([M,sp.csr_matrix(Z)],format='csr')
 cols=list(range(630))+[632,641,636,644,630]
 x=linprog(W[cols],-F[:,cols],-np.ones(F.shape[0]),bounds=(0,None),method='highs-ipm',options={'threads':1})
 assert x.success
 y=np.zeros(665,dtype=np.int64)
 y[cols]=np.maximum(np.ceil(x.x*10_000_000),0).astype(np.int64)
 y=np.ceil(y*10_000_000/int((F@y).min())).astype(np.int64)
 assert (F@y).min()>=10_000_000
 print('lp',x.fun,(W@y)/1e7)
 return y
def verify(y):
 grid=np.arange(-34,35)
 u,v=np.meshgrid(grid,grid)
 top=np.maximum(abs(u),abs(v));bot=np.minimum(abs(u),abs(v))
 vals=y[top*(top+1)//2+bot]
 i,j=np.meshgrid(np.arange(-35,35),np.arange(-35,35))
 odd=np.maximum(abs(2*i+1),abs(2*j+1))//2
 shifted=y[630:][::-1].cumsum()[::-1][odd]
 valsum=int(vals.sum()+shifted.sum())
 print('total',valsum,'max',valsum//10_000_000)
 results={}
 for c,d,h,lim in [(1,0,2,32),(4,3,12,791),(4,-3,12,791),(1,1,3,63)]:
    A,B=np.meshgrid(np.arange(-241,242),np.arange(-241,242))
    live=(abs(c*A-d*B)<=lim)&(abs(d*A+c*B)<=lim)
    a=A[live];b=B[live]
    def sums(x,y,w,shift):
        arr=np.zeros((1111,1111),dtype=np.int64)
        arr[555+c*x+d*y,555+c*y-d*x]=w
        z=arr.cumsum(axis=0).cumsum(axis=1)
        def one(da,db):
            l1=555+2*a+da-2*h-1;h1=555+2*a+da+2*h
            l2=555+2*b+db-2*h-1;h2=555+2*b+db+2*h
            assert l1.min()>=0 and h1.max()<1111 and l2.min()>=0 and h2.max()<1111
            return z[h1,h2]-z[h1,l2]-z[l1,h2]+z[l1,l2]
        ds=[1,-1]if shift and (c+d)%2 else [0]
        return np.minimum.reduce([one(da,db)for da in ds for db in ds])
    w1=sums(2*u,2*v,vals,False)
    w2=sums(2*i+1,2*j+1,shifted,True)
    total=w1+w2
    print(c,d,len(a),total.min(),a[total.argmin()],b[total.argmin()])
    assert total.min()>=10_000_000
    results[str((c,d))]=dict(count=len(a),minimum=int(total.min()))
 return results,valsum
def check(y):
 assert y.shape==(665,)and y.dtype==np.int64 and y.min()>=0 and y.max()<=10_000_000
 r,total=verify(y)
 floor=min(v['minimum']for v in r.values())
 assert total<190*floor
 return dict(charges=r,total=total,minimum=floor,bound=total//floor)
if __name__=='__main__':
 from pathlib import Path
 import json,sys
 f=Path(__file__).with_name('weights.json')
 if '--discover'in sys.argv:
    y=find()
    check(y)
    f.write_text(json.dumps(y.tolist(),separators=(',',':'))+'\n')
 print(check(np.asarray(json.loads(f.read_text()),dtype=np.int64)))

