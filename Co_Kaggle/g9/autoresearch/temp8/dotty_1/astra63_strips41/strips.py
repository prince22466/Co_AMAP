"""Two opposed 4x2 strips, matched intact controls and an independent uniform integer cover."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,math,csv,json,sys,hashlib
from pathlib import Path
from ..ultra_318.strike import verts,intra,joins,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
W=6.921693094468808
L=6.926693094468808
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
baseline=next(p for p in (Path('submission_13.csv'), Path('submissions/submission_13.csv')) if p.is_file())
pins={baseline:'ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
A=np.array([[float(r[k])for k in ('x','y','angle')] for r in csv.DictReader(baseline.open()) if r['n']=='40'])
A[:,:2]-=verts(A).min((0,1))
A[:,2]=(A[:,2]+np.pi/4)%(np.pi/2)-np.pi/4
np.set_printoptions(precision=7,suppress=True,linewidth=150)

assert len(A)==40 and np.max(np.abs(A[:24,2]))<1e-10
assert np.max(np.abs(np.abs(A[24:,2])-np.pi/4))<1e-10
def base(w):
 C=w/2;r=2**-.5
 P=A.copy();P[:24,:2]=np.round(np.minimum(A[:24,:2],4+2*2**.5-A[:24,:2]),6)
 P[:24,:2]=np.where(A[:24,:2]>3.,w-P[:24,:2],P[:24,:2])
 P[24:,:2]=A[24:,:2]+C-(4+2*2**.5)/2
 P[24:,2]=np.pi/4
 return P

def build(w,arm):
    C=w/2;H=1/np.sqrt(2)
    R=base(w)
    # Keep the n40 label order: v=-1.5,-.5,.5,1.5; u descends in each band.
    v=np.repeat(np.arange(4)-1.5,4)
    u=np.tile(1.5-np.arange(4),4)
    s=(w-4-2*np.sqrt(2))*H-2e-6
    assert s>0.
    if arm=='shear':u+=np.sign(v)*s
    elif arm=='rigid_shift':u-=s
    else:assert arm=='rigid'
    R[24:,:2]=np.column_stack([u+v,u-v])*H+C
    R[24:,2]=np.pi/4
    return R,s
def audit(P,bound,last=1.):
    sizes=np.ones(len(P));sizes[-1]=last
    c=np.cos(P[:,2]);s=np.sin(P[:,2])
    F=np.stack([np.c_[c,s],np.c_[-s,c]],axis=1)
    K=P[:,None,:2]+sizes[:,None,None]*(np.array([[-.5,-.5],[-.5,.5],[.5,.5],[.5,-.5]])@F)
    i,j=np.triu_indices(len(P),1)
    N=np.concatenate((F[i],F[j]),axis=1).transpose(0,2,1)
    a=K[i]@N;b=K[j]@N
    g=np.maximum(a.min(1)-b.max(1),b.min(1)-a.max(1)).max(1)
    return dict(pairs=len(g),wall=min(K.min(),bound-K.max()),minimum=g.min(),
                conflicts=[(int(i[k]),int(j[k]),float(g[k]))for k in np.flatnonzero(g<0)])
def trial(out,arm):
    w=W-7e-7
    P,s=build(w,arm)
    P[:,:2]=P[:,:2]*(1+5e-8)+1e-7
    check=audit(P,W)
    assert min(check['wall'],check['minimum'])>2e-8
    test={}
    for d in [1,-1]:
        # Largest geometrically manifested upright on a center line facing the two tips.
        gap=W-np.max(verts(P[24:])[:,:,1]) if d==1 else np.min(verts(P[24:])[:,:,1])
        a=gap-1e-6
        g=np.r_[P,[[W/2,W/2+d*((W-a)/2-5e-7),0.]]]
        record=audit(g,W,a)
        assert min(record['wall'],record['minimum'])>2e-8
        g[-1,1]=W/2+d*((W-1)/2-5e-7)
        unit=audit(g,W)
        assert unit['minimum']<0
        test['top' if d==1 else 'bottom']=dict(diagnostic=a,polygon=record,unit_attempt=unit)
    receipt=audit_control(out,P,W)
    assert len(receipt['routes'])==4 and receipt['side']<W
    return dict(arm=arm,inventory=[24,8,8],lost=0,phase=s,relative_shear=2*s if arm=='shear' else 0,
               wings=test,checked=check,v20=receipt,sha=sha(out/receipt['file']))

# Integer cover; units are 10^-7 (Q). Angles are sectors of pi/(2n).
from fractions import Fraction as Fr
from functools import lru_cache
import math
Q=10_000_000
U=69_266_940 # L rounded outward to 6.926694
B=U//2
J=4_700_000 # upright proxies: half-edge .47
G=4_800_000 # arbitrary entrant's inradius .48
guard=100 # 1e-5 length guard
def stops():
    return np.array([(i*(B-Q//2-x*Q),j*(B-Q//2-y*Q))for i in [-1,1]for j in [-1,1] for x in range(3)for y in range(3-x)],np.int64)
def radii(n):
    # For exact 4x2 nominal strips at any pose in this cell, each point of the
    # inner proxy is covered with a radial margin of at least .005.
    return 2*Q-(150*Q+100*n-1)//(100*n)-50000, Q-(229*Q+100*n-1)//(100*n)-50000
@lru_cache(None)
def axis(n):
    pi=Fr('3.14159265358979323846')
    def one(j):
        # Reflect the second quadrant into the first.
        x=pi*Fr(2*min(j,2*n-1-j)+1,4*n)
        assert 0<x<Fr('1.571')
        vals=[]
        for k in [0,1]:
            z=sum((-1)**i*x**(2*i+k)/math.factorial(2*i+k) for i in range(11))
            d=round(z*Q)
            assert abs(z*Q-d)+Q*(Fr('1.571')**22/math.factorial(22)+Fr(1,10**18))<1
            vals.append(d)
        return vals[0] if j<n else -vals[0], vals[1]
    return np.asarray([one(j) for j in range(2*n)],dtype=np.int64)
def parts(P,n):
    # k/(2n) rounds down by less than one integer unit.
    x=P[:,0]*Q//(2*n);y=P[:,1]*Q//(2*n);c,s=axis(n)[P[:,2]].T
    return x,y,c,s
def feasible(P,n):
    a,b=radii(n)
    x,y,c,s=parts(P,n)
    width=a*abs(c)+b*abs(s);height=b*abs(c)+a*abs(s)
    ok=(abs(x)*Q+width<=(B+guard)*Q)&(abs(y)*Q+height<=(B+guard)*Q)
    h=J*(abs(c)+abs(s))
    for X,Y in stops():
        # Inner stair steps suffice as necessary conditions.
        if abs(X)+abs(Y)!=2*B-3*Q:continue
        X=x-X;Y=y-Y
        ok&=(abs(X)*Q>=width+(J-guard)*Q)|(abs(Y)*Q>=height+(J-guard)*Q)|(abs(X*c+Y*s)>=(a-guard)*Q+h)|(abs(X*s-Y*c)>=(b-guard)*Q+h)
    return ok
def pairtest(p,r,a,b):
    x,y,c,s=p;u,v,h,k=r
    x=x-u;y=y-v
    C=abs(c*h+s*k)//Q;S=abs(c*k-s*h)//Q
    t=(a-guard)*Q+a*C+b*S;z=(b-guard)*Q+b*C+a*S
    return (abs(c*x+s*y)>=t)|(abs(c*y-s*x)>=z)|(abs(h*x+k*y)>=t)|(abs(h*y-k*x)>=z)
def first(n):
    # Grid center spacing 1/n. A legal center lies within B/Q - 1 < 2.5.
    T=np.arange(-5*n,5*n+1,2,dtype=np.int64)
    A=np.stack(np.meshgrid(T,T,np.arange(2*n,dtype=np.int64)),axis=-1).reshape(-1,3)
    K=A[feasible(A,n)]
    M=K[(K[:,0]>=0)&(K[:,2]<n//2)]
    p=parts(M,n);r=parts(K,n)
    a,b=radii(n);pairs=[]
    for o in range(0,len(M),16):
        t=pairtest([v[o:o+16,None]for v in p],r,a,b)
        i,j=np.nonzero(t);pairs.append(np.c_[M[i+o],K[j]])
    return np.vstack(pairs),[len(M),len(K)]
def refine(R,n):
    D=np.array(np.meshgrid([-1,1],[-1,1],[0,1])).reshape(3,-1).T
    sides=[]
    for k in (0,3):
        T=2*R[:,None,k:k+3]+D[None,:,:]
        M=feasible(T.reshape(-1,3),n).reshape(-1,8)
        sides.append((T,M))
    i,j,k=np.nonzero(sides[0][1][:,:,None]&sides[1][1][:,None,:])
    T=sides[0][0][i,j];F=sides[1][0][i,k]
    m=pairtest(parts(T,n),parts(F,n),*radii(n))
    return np.c_[T[m],F[m]]
@lru_cache(None)
def disks(k):
    z=(np.arange(k,dtype=np.int64)*2+1-k)*(B-G)//k
    M=np.stack(np.meshgrid(z,z),axis=-1).reshape(-1,2)
    r=G-(1415*(B-G)+1000*k-1)//(1000*k)-guard-50000
    for v in stops():
        M=M[(np.maximum(0,np.abs(M-v)-J)**2).sum(1)>=r*r]
    return M,r
def entrytest(R,n,k):
    M,r=disks(k)
    a,b=radii(n)
    step=max(1,350000//len(M));live=np.zeros(len(R),bool)
    for offset in range(0,len(R),step):
        Z=R[offset:offset+step]
        good=True
        for index in (0,3):
            x,y,c,s=[f[:,None]for f in parts(Z[:,index:index+3],n)]
            u=x-M[:,0];v=y-M[:,1]
            d=np.maximum(0,abs(c*u+s*v)//Q-a)
            e=np.maximum(0,abs(c*v-s*u)//Q-b)
            good=good&((d*d+e*e)>=(r-guard)**2)
        live[offset:offset+step]=np.any(good,axis=1)
    return R[live]
def cover(trace=True):
    from time import process_time
    t=process_time()
    R,nn=first(16)
    rows=[]
    for n in [16,32,64,128]:
        if n>16:R=refine(R,n)
        row=dict(n=n,allowed_pairs=len(R))
        for k in (64,128):
            if len(R):R=entrytest(R,n,k)
            row['entry_at_'+str(k)]=len(R)
        rows.append(row)
        if trace:print(n,row,process_time()-t,flush=True)
        if not len(R):break
    return dict(first_counts=nn,rows=rows)

def main():
    root=Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent
    original,_=build(4+2*math.sqrt(2)+1e-5,'rigid')
    # Remove the tiny allowance used only to keep the shared phase parameter positive.
    original[:24,:2]-=1e-5*(original[:24,:2]>3)
    original[24:,:2]-=5e-6
    assert np.max(abs(A[:,:2]-original[:,:2]))<1e-10
    result=dict(board='d518c13',pins=pins,source_n40=float(verts(A).max()),threshold=W,
               incumbent=L,score_change=0,arms={})
    for arm in ['rigid','rigid_shift','shear']:
        t=trial(root/arm,arm)
        print(arm,t['v20']['side'],[r['diagnostic'] for r in t['wings'].values()],flush=True)
        result['arms'][arm]=t
    assert U/Q>L and L>W
    proof=cover()
    assert proof['rows'][-1]['entry_at_128']==0
    result['certificate']=proof
    (root/'receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('process CPU seconds:',process_time()-tick)
    assert process_time()-tick<110
if __name__=='__main__':main()

