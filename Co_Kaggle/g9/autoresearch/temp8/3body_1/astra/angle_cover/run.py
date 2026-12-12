from certificate import data,replay
from fractions import Fraction as F
import sys,numpy as np,math,gzip,json,os,warnings,itertools
from scipy import sparse
from scipy.optimize import linprog,OptimizeWarning
warnings.simplefilter('ignore',OptimizeWarning)
def tryq(side,lo,hi,q,px,py):
    xy=data(side,lo,hi,q,px,py);ix,jy=map(np.array,zip(*xy));imin,jmin=ix.min(),jy.min()
    i,j=ix-imin,jy-jmin;n=len(i);mx=i.max()+q;my=j.max()+q
    a,b=np.mgrid[:q,:q];rows=((i[:,None]+a.ravel())*my+(j[:,None]+b.ravel())).ravel()
    A=sparse.coo_matrix((np.ones(n*q*q,dtype=np.int8),(rows,np.repeat(np.arange(n),q*q))),shape=(mx*my,n)).tocsr()
    if q==1:z=np.asarray(A.sum(axis=1)).ravel().astype('int64')
    else:
        r=linprog(-np.ones(n),A_ub=A,b_ub=np.ones(mx*my),bounds=(0,None),method='highs',options={'threads':1,'time_limit':30})
        if not r.success:return None
        z=np.rint(np.maximum(0,-r.ineqlin.marginals)*10**6).astype('int64')
    D=(A.T@z).min();assert D>0
    g=math.gcd(*map(int,z[z>0]));z//=g;D//=g
    out={'L':side,'lo':str(lo),'hi':str(hi),'q':q,'px':px,'py':py,'z':[[int(k//my+imin),int(k%my+jmin),int(z[k])] for k in np.nonzero(z)[0]],'bound':int(z.sum()//D)}
    return out
def scan(side,N,scale,qs,fn):
    # The upper t endpoint is rounded UP beyond tan(pi/8); symmetry handles all other bearings.
    end=0
    while (end*end+2*end*scale<scale**2):end+=1
    found=[]
    if os.path.exists(fn):
        with gzip.open(fn,'rt') as f:found=json.load(f)
    good={(r['lo'],r['hi']) for r in found}
    phases=[(2,2),(0,0),(0,2),(1,3),(1,1),(3,2),(0,1),(2,1)]
    for k in range(end):
        lo,hi=F(k,scale),F(k+1,scale)
        if (str(lo),str(hi)) in good:continue
        best=N+1000
        for q,(x,y) in itertools.product(qs,phases):
            r=tryq(side,lo,hi,q,x,y)
            if r is not None:best=min(best,r['bound'])
            if best<N:
                assert replay(r)==best
                found.append(r)
                with gzip.open(fn+'.tmp','wt') as f:json.dump(found,f,separators=(',',':'))
                os.replace(fn+'.tmp',fn);break
        print(' '.join(map(str,[k,str(lo),str(hi),round(math.degrees(2*math.atan(float(lo))),3),best,(q,x,y)])),flush=True)
if __name__=='__main__':scan(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),list(map(int,sys.argv[4].split(','))),sys.argv[5])
