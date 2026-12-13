"""Optional balancing proof discovery. From temp8/ run with original price file, separate output path, number of exceptions."""
import os,sys
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
from find import *
from fractions import Fraction as F
import math
import numpy as np
def cells():
 # θ=2 atan(t). U=(1-t²)x+2ty, with positive denominator 1+t²
 z=10**14
 roots={}
 def put(k,x,y):
    if k in roots:assert roots[k]==(x,y)
    roots[k]=x,y
 def Q(r):put(('r',r),r,r)
 def solve(a,b,c):
    if a<0:a,b,c=-a,-b,-c
    if a==0:
        if b:Q(F(-c,b))
        return
    g=math.gcd(math.gcd(a,b),c)
    a//=g;b//=g;c//=g
    D=b*b-4*a*c
    if D<0:return
    q=math.isqrt(D)
    if q*q==D:
        Q(F(-b+q,2*a));Q(F(-b-q,2*a));return
    s=math.isqrt(D*z*z)
    for k in (-1,1):
        m=-b*z+k*s
        put(('a',a,b,c,k),F(min(m,m+k),2*a*z),F(max(m,m+k),2*a*z))
 Q(F(0))
 solve(1,2,-1)
 pts=[(x,y)for x in range(-14,15)for y in range(-14,15)if (x+y)%2==0 and x*x+y*y<=200]
 for x,y in pts:
    for m in [0,10]:solve(-x-m,2*y,x-m)
 sep=sorted(roots.values())
 assert all(x[1]<y[0]for x,y in zip(sep,sep[1:]))
 inds=[k for k,t in enumerate(sep)if t[0]==0 or t==roots['a',1,2,-1,1]]
 assert len(inds)==2
 vals=[]
 for k in range(*inds):
    l,r=sep[k][1],sep[k+1][0]
    t=((l+r)/2).limit_denominator(10000)
    assert l<t<r
    vals.append((t.numerator,t.denominator))
 return pts,vals

def patterns():
 L,values=cells()
 out=set()
 for p,q in values:
    a=q*q-p*p;b=2*p*q;z=10*(p*p+q*q)
    U=lambda x,y:a*x+b*y
    V=lambda x,y:a*y-b*x
    K=[(x,y)for x,y in L if 0<U(x,y)<z]
    for i,j in K:
        if -z<V(i,j)<0:
            s=tuple((x,y)for x,y in K if 0<V(x-i,y-j)<z)
            assert len(s)>=30
            out.add(s)
 return sorted(out)

def newcuts(w,patterns,k=120):
    u,v=np.meshgrid(np.arange(-69,70),np.arange(-69,70),indexing='ij')
    a,b=np.maximum(abs(u),abs(v)),np.minimum(abs(u),abs(v))
    key=(a//2)*(a//2+1)//2+b//2+(a%2)*630
    W=np.where((a+b)%2==0,w[key],10.)
    low=1e9;bags=[]
    for p,S in enumerate(patterns):
        x,y=zip(*S)
        x0=min(x);y0=min(y);r=139-max(x)+x0;s=139-max(y)+y0
        T=np.zeros((r,s))
        for i,j in S:T+=W[i-x0:i-x0+r,j-y0:j-y0+s]
        minval=T.min()
        low=min(low,minval)
        if minval<.9:
            offs=np.nonzero(T<minval+.01)
            ix=np.argsort(T[offs])[:8]
            bags.extend((T[offs[0][j],offs[1][j]],p,offs[0][j]-x0,offs[1][j]-y0)for j in ix)
    rows=[]
    for h,p,i,j in sorted(bags):
        rows.append((h,tuple(sorted(int(key[i+x,j+y])for x,y in patterns[p]))))
        if len(rows)>=k:break
    return low,rows
def pay(g,c,k=6):
    from time import process_time
    import sys
    t=time.process_time()
    w=np.array(json.load(open(sys.argv[1])))/1e9
    base=g@w<=1.00001
    bank=set()
    P=patterns()
    best=9999
    for step in range(25):
        l,rows=newcuts(w,P,230)
        bank.update(r for h,r in rows)
        v=c@w
        crit=(190-v)/(1-l)
        print('added',len(bank),'active',base.sum(),'old cap',v,'low',l,'k',crit,'elapsed',time.process_time()-t,flush=True)
        a=[];b=[]
        for i,r in enumerate(sorted(bank)):a.extend([i]*len(r));b.extend(r)
        cuts=sparse.coo_matrix((np.ones(len(a)),(a,b)),shape=(len(bank),1260)).tocsr()
        T=sparse.vstack([g[base],cuts])
        offset=np.r_[np.zeros(base.sum()),np.ones(len(bank))]
        Q=sparse.hstack([T,-offset[:,None]])
        opt=optimize.linprog(np.r_[c,-k],A_ub=-Q,b_ub=offset-1,bounds=[(0,None)]*1260+[(0,1)],method='highs-ipm',options={'threads':1,'time_limit':30})
        if not opt.success:print(opt.message);break
        w=opt.x[:-1];lam=opt.x[-1]
        z=g@w;err=(z<1-1e-8).sum()
        print('trial',opt.fun+k,lam,min(z),err,flush=True)
        if err:
            base[np.argsort(z)[:min(250,int(err))]]=True
        else:
            l,rows=newcuts(w,P,200)
            v=c@w
            if (v+k*(1-l))<best:
                y=np.maximum(np.ceil(w*1e9).astype('int64'),0)
                if min(g@y)<10**9:y+=1
                best=v+k*(1-l)
                print('new',best,'k',(190-v)/(1-l),flush=True)
                Path(sys.argv[2]).write_text(json.dumps(y.tolist(),separators=(',',':'))+'\n')
            if l>=lam-1e-8:break
        if time.process_time()-t>70:break
def seed(x=4.6,y=4.6,t=1/3):
    gx,gy=np.meshgrid(np.arange(-69,70),np.arange(-69,70));m=((gx-gy)%2==0)
    a=gx[m];b=gy[m]
    ids=np.where(a%2,orbits(a,b,1),orbits(a//2,b//2))
    dx=a-10*x;dy=b-10*y
    yes=np.maximum(np.abs(dx+t*dy),np.abs(dy-t*dx))<5*math.sqrt(1+t*t)-1e-8
    return np.bincount(ids[yes],minlength=1260)
import math

if __name__=='__main__':
    G=matrix()[0]
    if '--seed'in sys.argv:
        G=sparse.vstack([G,sparse.csr_matrix(np.vstack([seed(),seed(y=-4.6)]))])
    pay(G,prices(),int(sys.argv[3]))
