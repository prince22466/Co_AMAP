"""An analytic one-sided cleave with a two-shoulder handoff, n=39 only."""
import os
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
from time import process_time
tick=process_time()
import numpy as np,math,json,sys,hashlib
from pathlib import Path
from ..ultra_318.strike import V20
from ..ultra_58_phasehub.core import audit_control
W=6.805722083068654
L=6.810722083068654
H=1/np.sqrt(2)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
assert sha('autoresearch/common/official_v20.ipynb')==V20

def F(ang,w=W):
 a=np.radians(ang);c,s=np.cos(a),np.sin(a)
 return (1.5+c/np.sqrt(2)-c*(w-5)/np.sqrt(2)+c*np.sqrt(2)+c*c+s*(w-2)/np.sqrt(2))/(c+s)

def bank(w):
    NW=[[x+.5,w-y-.5,0] for x in range(4) for y in range(4-x)]
    SE=[[w-x-.5,y+.5,0] for x in range(5) for y in range(5-x)]
    return np.array(NW+SE+[[.5,.5,0],[w-.5,w-.5,0]])
def shape(w,angle):
 # Actual world angle B2=A2=45-angle.
 H=1/np.sqrt(2);u0=w*H
 c=np.cos(np.radians(angle));s=np.sin(np.radians(angle))
 U=F(angle,w);d=np.sqrt(2)+c-U
 A2u=3.04
 A2d=d+(1+s*(A2u-U))/c
 Ahalf=[(1.95,.06,0),(A2u,A2d,angle),(u0-H,.25,0)]
 Bhalf=[(u0-2*np.sqrt(2),-.96,0),(U,d,angle),(u0-.5,-.75,0)]
 Q=c+abs(s); g=2*(u0-U)-1-Q
 def mirror(t):
    return t+[(2*u0-i,j,-a)for i,j,a in t[::-1]]
 M=mirror(Ahalf)
 N=mirror(Bhalf);N[3]=(2*u0-U-(1+Q)/2,-.75,0)
 planes=np.array(M+N)
 R=np.r_[bank(w),np.c_[planes[:,:2]@np.array([[1,1],[1,-1]])*H,np.deg2rad(45-planes[:,2])]]
 return R,g

from sympy.polys.rings import ring
from sympy.polys.domains import QQ
from math import comb
from time import process_time
def certify(w,f,tiles=1):
    R,x,y=ring("x,y",QQ)
    r=QQ(132,1000)
    def bern(P):
        n,m=P.degrees()
        z=[sum((q*QQ(comb(i,u)*comb(j,v),comb(n,u)*comb(m,v)) for (u,v),q in P.items() if u<=i and v<=j),QQ(0)) for i in range(n+1) for j in range(m+1)]
        return min(z)
    def test(P,N):
        if N==1:return bern(P)
        return min(bern(P.compose([(x,(x+i)*QQ(1,N)),(y,(y+j)*QQ(1,N))])) for i in range(N) for j in range(N))
    out=[]
    for sg in (-1,1):
        a,b=(-r+2*r*x*y,-r+2*r*x) if sg==1 else (-r+2*r*x,-r+2*r*x*y)
        A=1+a*a;B=1+b*b;ca=1-a*a;cb=1-b*b;sa=2*a;sb=2*b
        k=(A*B+ca*cb+sa*sb+sg*(sb*ca-cb*sa))*QQ(1,2)
        for q in (QQ(70710678,10**8),QQ(70710679,10**8)):
            z=(8-w)*q;T=(w-2)*q
            PA=k+ca*(B*z+cb)+A*B*QQ(1,2)+sa*B*T-(ca+sa)*B*f
            for u in [QQ(3),QQ(312,100)]:
                PB=(k*ca*B+cb*ca*A*(B*z+cb)+cb*B*A*A*QQ(1,2)+cb*sa*B*A*(T-u)+ca*A*B*(sb*u-(cb+sb)*f))
                out.append((sg,str(q),str(u),test(PA,tiles),test(PB,tiles)))
    return out

def proof(w,f,m):
    b=certify(w,f,4)
    assert min(min(z[-2:])for z in b)>0
    q0=QQ(70710678,10**8);q1=QQ(70710679,10**8)
    assert 2*q0*q0<1<2*q1*q1
    gap=2*f+3-w*2*q1-QQ(26,100)*QQ(35,1000)-QQ(142,100)*(1-m)
    assert gap>0
    return dict(width=str(w),floor=str(f),gauge_excluded=str(m),longitudinal_residual=str(gap),
                subdivisions_per_axis=4,lower_bounds=[[str(v) for v in z]for z in b])
def sat(R,w,gauge):
    lengths=np.ones(len(R))
    if len(R)==39:lengths[35]=gauge
    c=np.cos(R[:,2]);s=np.sin(R[:,2])
    F=np.stack([np.c_[c,s],np.c_[-s,c]],axis=1)
    K=R[:,None,:2]+lengths[:,None,None]*(np.array([[-.5,-.5],[-.5,.5],[.5,.5],[.5,-.5]])@F)
    i,j=np.triu_indices(len(R),1)
    N=np.concatenate((F[i],F[j]),axis=1).transpose(0,2,1)
    a=K[i]@N;b=K[j]@N
    g=np.maximum(a.min(1)-b.max(1),b.min(1)-a.max(1)).max(1)
    return dict(pairs=len(g),wall=min(K.min(),w-K.max()),minimum=g.min(),
                conflicts=[(int(i[k]),int(j[k]),float(g[k]))for k in np.flatnonzero(g<0)])
def trial(out,target,angle):
    w=target-6e-7
    X,gauge=shape(w,angle)
    # Check the shoulder contacts and the two free inner stations in the stated chart.
    def supports(Y):
        u,d=((Y[:,:2]@np.array([[1,1],[1,-1]])*H).T)
        a=math.radians(angle);n=np.array([-math.sin(a),math.cos(a)])
        c=math.cos(a)
        gap=[Y[34,0]-1-c*H,n@[u[28]-u[34],d[28]-d[34]]-1,
              n@[u[23]-u[28],d[23]-d[28]]-.5-c*H]
        assert max(abs(z)for z in gap)<1e-10
        assert 3<=u[28]<=3.12 and Y[34,2]==Y[28,2]
        return dict(x_post=gap[0],B2_A2=gap[1],A2_SE=gap[2],left_u=u[34],right_u=u[37],
                    inner_d=d[35:37].tolist(),span=u[37]-u[34])
    s=supports(X)
    # Expand centers only; physical sides stay 1. Gauge is not part of any CSV.
    X[:,:2]=X[:,:2]*(1+4e-8)+9e-8
    test=sat(X,target,1)
    assert [(i,j)for i,j,z in test['conflicts']]==[(34,35),(35,36)]
    gauge-=1e-7
    soft=sat(X,target,gauge)
    R=np.delete(X,35,axis=0)
    hard=sat(R,target,1)
    for check in [hard,soft]:
        assert check['minimum']>2e-8 and check['wall']>2e-8
    rec=audit_control(out,R,target)
    assert rec['n']==38 and rec['side']<target and len(rec['routes'])==4
    return dict(working_width=w,angle_from_diagonal=angle,nominal_supports=s,
                physical=rec,sha=sha(out/rec['file']),hard=hard,attempt39=test,
                diagnostic_gauge=dict(side=gauge,pose=X[35].tolist(),checks=soft))
def main():
    root=Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent
    records={}
    for tag,w in [('gate',W),('near_source',L)]:
        for mode,a in [('held',0.),('joint',-6.38)]:
            k=tag+'_'+mode
            r=trial(root/k,w,a)
            print(k,r['physical']['side'],r['diagnostic_gauge']['side'],r['attempt39']['minimum'])
            records[k]=r
    P=[proof(QQ(6805723,10**6),QQ(33408,10000),QQ(967,1000)),
       proof(QQ(6810723,10**6),QQ(3336,1000),QQ(979,1000))]
    result=dict(board='dcd4a03',baseline=L,gate=W,v20=V20,trials=records,proof=P,score_change=0,
        labels_in_CSV=[i for i in range(39)if i!=35])
    (root/'receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('process CPU seconds:',process_time()-tick)
    assert process_time()-tick<110
if __name__=='__main__':main()

