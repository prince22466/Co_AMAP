"""Optional numerical discovery of marker prices. Proof never uses solver status."""
import os
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[v]='1'
import json
import numpy as np,math,itertools,sys,time,resource
from scipy.optimize import linprog
import scipy.sparse as sp

def lp(S,z,margin):
    n=len(z)
    i,j=np.mgrid[-7:8,-7:8]
    l,k,t=np.meshgrid(np.arange(-7,8),np.arange(-8,8),z,indexing='ij')
    X=np.r_[i.ravel(),l.ravel(),(k+t).ravel()]
    Y=np.r_[j.ravel(),(k+t).ravel(),l.ravel()]
    x,y,a,b=S.T;cost=np.r_[np.ones(len(X)),np.zeros(450)]
    R=[];C=[];V=[]
    for q in range(len(x)):
       dx=X-x[q];dy=Y-y[q]
       ok=np.where(np.maximum(abs(a[q]*dx+b[q]*dy),abs(b[q]*dx-a[q]*dy))<.5-margin)[0]
       R.extend([q]*len(ok));C.extend(ok);V.extend([1]*len(ok))
    num=len(x)
    for i in range(225):
       R.extend([num]*3);C.extend([i,len(X)+i,len(X)+225+i]);V.extend([1]*3);num+=1
    base=num
    for h in range(2):
      for i,j in itertools.product(range(15),repeat=2):
        sx=(15*i+j)if not h else (15*j+i)
        offset=225+h*n*240+(i*16+j)*n
        for z1 in range(n+1):
          R.extend([num]*(n+1));C.append(len(X)+h*225+sx)
          C.extend(offset+w+n*(w<z1)for w in range(n))
          V.extend([-1]+[1]*n);num+=1
    M=sp.coo_matrix((V,(R,C)),shape=(num,len(cost))).tocsr()
    B=np.r_[np.ones(base),np.zeros(num-base)]
    return M,cost,B,(X,Y)

def lines(z,slopes,marg,branch):
 n=len(z)
 U,C,B,(X,Y)=lp(np.zeros((0,4)),z,marg)
 M=[];N=[];count=0
 for c,s in slopes:
    d=.5/c;D=c+s-s/c*d
    for hand in [-1,1]:
      ex=c*X-hand*s*Y
      fy=hand*s*X+c*Y
      for k in range(-13,14):
        v=.5*s*D+.25*hand+k
        h=8-.5*(c+s)+marg*1.5
        a=(-h-hand*s*v)/c;b=(h-hand*s*v)/c
        L=(c*v-h)/(hand*s);R=(c*v+h)/(hand*s)
        lo=max(a,min(L,R));hi=min(b,max(L,R))
        if lo>hi:continue
        ix=np.where(abs(fy-v)<.5-marg-1e-10)[0]
        ix=ix[np.argsort(ex[ix])]
        y=ex[ix]
        # charges at left endpoint and every removal event
        K=c*c-s*s;t=((7.997495-(c+s)+s/(4*c*c))/c)%1
        z1=[A*K**(2*max(0,2-k))*(hand if hand>0 else K)for A in ([-t/K,t]if c>.95 else ([-t/K,0] if branch<0 else [0,t]))]
        # center U = hand*c*D/2 -s*d/2 +hand*(j+delta) - hand*s/c*k
        u0=hand*c*D/2-s*d/2-hand*s/c*k
        base=np.arange(-21,22)+u0
        left=base+min(z1);right=base+max(z1)
        test=np.r_[lo,y+.5-marg,left]
        active=np.logical_or.reduce([(test>=l)&(test<=r)for l,r in zip(left,right)])
        for x in test[(test>=lo)&(test<=hi)&active]:
          j=ix[abs(y-x)<.5-marg-1e-10]
          N.extend(j);M.extend([count]*len(j));count+=1
 N0=sp.coo_matrix((np.ones(len(M)),(M,N)),shape=(count,len(C))).tocsr()
 return sp.vstack([U,N0],format='csr'),C,np.r_[B,np.ones(count)],(X,Y)
slopes=[(.96,.28),(12/13,5/13)]
def rank(slopes,adv=[0,1,-1],fuzz=.04):
 out=[]
 for c,s in slopes:
    d=.5/c;D=c+s-s/c*d
    K=c*c-s*s;t=((7.997495-(c+s)+s/(4*c*c))/c)%1
    for hand in [-1,1]:
      for j in range(-12,13):
        for k in range(-12,13):
          for a in adv:
            A={-1:-t/K,0:0,1:t}[a]
            h=j+A*K**(2*max(0,2-k))*(1 if hand>0 else -K)
            x=hand*(D/2+h*c);y=hand*d/2-h*s+k/c
            if max(abs(x),abs(y))<8-(c+s)/2+fuzz:out.append((x,y,c,-hand*s))
 return np.array(out)


def propose(mode):
    # mode 0: both discrete, 1: continuum first slope, 2/3: both continuous
    k,marg=(20,.0125)if mode<2 else (19,.003)
    z=np.arange(1,k+1)/(k+1)
    if mode==0:
        U,C,B,pos=lp(rank(slopes),z,marg)
    elif mode==1:
        U,C,B,pos=lines(z,slopes[:1],marg,0)
        S=rank(slopes[1:]);M,_,_,_=lp(S,z,marg)
        U=sp.vstack([U,M[:len(S)]],format='csr')
        B=np.r_[B,np.ones(len(S))]
    else:U,C,B,pos=lines(z,slopes,marg,-1 if mode==2 else 1)
    x=linprog(C,-U,-B,method='highs-ipm',options={'threads':1,'time_limit':17})
    assert x.success
    price=[(round((k+1)*u),round((k+1)*v),int(math.ceil(max(w,0)*10**9))+3)for u,v,w in zip(*pos,x.x)if w>1.e-10]
    print(mode,len(price),x.fun,time.process_time(),resource.getrusage(0).ru_maxrss,flush=True)
    return price
if __name__=='__main__':
    with open(sys.argv[1],'w')as f:json.dump([propose(i)for i in range(4)],f,separators=(',',':'))

