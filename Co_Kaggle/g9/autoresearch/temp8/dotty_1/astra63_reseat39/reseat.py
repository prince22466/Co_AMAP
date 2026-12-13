"""One physical elbow conversion + an unrestricted replacement cut with a fixed 34-unit host."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from time import process_time
tick=process_time()
import numpy as np,json,hashlib,math,sys
from pathlib import Path
from ..ultra_318.strike import verts,intra,joins,sat_pairs,V20
from ..ultra_58_phasehub.core import audit_control
src=Path(__file__).resolve().parent.parent/'astra63_support39'/'trial'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
pins={str(src/'receipt.json'):'2759b3bed21a35b81e6515c1b6cca53945031793705f5c7094d412402d20791b',
      str(src/'rotated_38.csv'):'50fba0c38364a6b89d69581e2c23d2e3911f55fdba956b0ea7ec36864088f8a7',
      'autoresearch/common/official_v20.ipynb':V20}
assert all(sha(k)==v for k,v in pins.items())
rec=json.loads((src/'receipt.json').read_text())
W=6.805722083068654
L=6.810722083068654
q=np.zeros((39,3))
q[rec['labels']]=np.loadtxt(src/'rotated_38.csv',delimiter=',',skiprows=1,usecols=(3,4,5))
q[rec['labels'],:2]+=rec['changed']['side']/2
q[34]=rec['diagnostic_tip']
np.set_printoptions(precision=7,suppress=True,linewidth=150)
ids=np.arange(39)

q[:,:2]+=3e-7
X=q.copy()
unit=np.array([[np.cos(q[34,2]),np.sin(q[34,2])],[-np.sin(q[34,2]),np.cos(q[34,2])]])
X[34,:2]+=unit.sum(0)*.005762
keep=ids[(ids>=4)&(ids!=6)]
c,s=unit[0]; h=(c+s)/2
y=X[5,1]-.5-h-2e-6
x=(unit[0]@X[34,:2]+1+2e-6-s*y)/c
X[6]=[x,y,X[34,2]]

from fractions import Fraction as F
S=10**9
def index(x):return round(float(x)*S)
def fixed_norm(a):
    t=F.from_float(float(a))
    assert 0<=t<1
    out=[]
    for j in [0,1]:
        z=sum((-1)**k*t**(2*k+j)/math.factorial(2*k+j)for k in range(10))
        m=round(z*S)
        assert abs(z*S-m)+F(S,math.factorial(20+j))<1
        out.append(m)
    return out
def support(A,B,c,s):
    return abs(A*c+B*s)+abs(B*c-A*s)
def ray(P,N=1024):
    assert set(keep)==set(list(range(4,6))+list(range(7,39)))
    fixed={int(i):[index(x)for x in P[i,:2]] for i in keep}
    cnt=0;deep=0
    def domain(x0,x1,y0,y1,k=0):
        nonlocal cnt,deep
        deep=max(k,deep)
        for x,y in fixed.values():
            if (max(abs(x-x0),abs(x-x1))+1)**2+(max(abs(y-y0),abs(y-y1))+1)**2<S*S:
                cnt+=1
                return
        assert k<40,(x0,x1,y0,y1)
        if x1-x0>y1-y0:
            z=(x0+x1)//2
            domain(x0,z,y0,y1,k+1);domain(z,x1,y0,y1,k+1)
        else:
            z=(y0+y1)//2
            domain(x0,x1,y0,z,k+1);domain(x0,x1,z,y1,k+1)
    wall=index(6.810724)
    # Fixed host locations, but an arbitrary common translation within any box through S13.
    extent=verts(P[keep]);assert np.all(extent.min((0,1))<.000001) and np.all(extent.max((0,1))>6.805)
    assert L+.000001<wall/S and 6.805-L>-.006
    for bounds in [(.494,5.,.494,6.310724),(5.,5.7,.494,3.54),(5.,5.7,4.43,6.310724)]:
        domain(*map(index,bounds))
    # #5 implies y<4.306; a contained point of #29 makes x>5.10.
    x5,y5=fixed[5]
    assert index(5.2)+1<x5<index(5.3)-1 and index(4.43)+1<y5<index(5.306)-1 and P[5,2]==0
    a,b=fixed_norm(P[29,2])
    dx=index(4.805)-fixed[29][0];dy=index(3.93)-fixed[29][1]
    assert max(abs(dx*a+dy*b),abs(dx*b-dy*a))<S*S//2-100*S
    assert index(.295)**2+index(.39)**2<index(.5)**2
    assert index(.60)**2+index(.766)**2 < S*S
    # Lower chord at the two bottom seats and #32
    for i in (11,12):
        assert P[i,2]==0 and abs(fixed[i][0]-index(5.9))<index(.49)
    a,b=fixed_norm(P[32,2])
    assert index(.794146)<a<index(.794148) and index(.607725)<b<index(.607727)
    assert index(5.49364)<fixed[32][0]<index(5.494)
    assert (index(.700935)+index(5.49364)-index(5.9))*S > index(.610)*index(.482626)
    assert index(.794148)*index(.607727) < index(.482626)*S
    # Cover all bearings in the left bay. An entrant with <.21 chord at x=5.90
    # must satisfy an x upper bound and clear both #5 and #34.
    x0=index(5.10);Y=index(4.306);y0=index(3.54)
    a34,b34=fixed_norm(P[34,2]);x34,y34=fixed[34]
    radius=(83*S+100*N-1)//(100*N);p=S-radius
    minmargin=99*S*S
    for i in range(N):
        # t=tan(theta/2) in [-.415,.415]; exact midpoint lies on the rational unit circle.
        t=83*(2*i+1-N); k=200*N
        den=k*k+t*t
        c=(S*(k*k-t*t))//den;s=(S*(2*t*k))//den
        mx=index(5.9)-(c+abs(s))//2+(21*abs(c*s))//(100*S)+radius+10
        assert mx<=index(5.402)
        def faces(a,b):
            for A,B in [(a,b),(-b,a),(c,s),(-s,c)]:
                # Downward slack of 3e-7 for rounded normals, supports and anchor positions.
                T=(support(A,B,a,b)+p*support(A,B,c,s)//S)//2-300*S
                yield A,B,T
                yield -A,-B,T
        ybound=[]
        for A,B,T in faces(S,0):
            ex=A*((mx if A>=0 else x0)-x5)
            if B>=0:
                assert ex+B*(Y-y5)<T
            else:
                ybound.append(y5+(ex-T)//(-B)+1)
        my=min(Y,max(ybound))
        for A,B,T in faces(a34,b34):
            margin=T-A*((mx if A>=0 else x0)-x34)-B*((my if B>=0 else y0)-y34)
            minmargin=min(minmargin,margin)
    assert minmargin>0
    return dict(blocked=cnt,max_depth=deep,cut=5.90,right_top_outer_limit=wall/S,box_through=L,angle_bins=N,
                test_side=p/S,strict_margin=minmargin/S**2,minimum_chord=6.82,
                placement_upper_bound=4)

def audit(P,k=None,m=1.):
    sizes=np.ones(len(P))
    if k is not None:sizes[k]=m
    c=np.cos(P[:,2]);s=np.sin(P[:,2])
    F=np.stack([np.c_[c,s],np.c_[-s,c]],axis=1)
    K=P[:,None,:2]+sizes[:,None,None]*(np.array([[-.5,-.5],[-.5,.5],[.5,.5],[.5,-.5]])@F)
    i,j=np.triu_indices(len(P),1)
    N=np.concatenate((F[i],F[j]),axis=1).transpose(0,2,1)
    a=K[i]@N;b=K[j]@N
    g=np.maximum(a.min(1)-b.max(1),b.min(1)-a.max(1)).max(1)
    return dict(pairs=len(g),wall=min(K.min(),W-K.max()),minimum=g.min(),
                conflicts=[(int(i[k]),int(j[k]),float(g[k]))for k in np.flatnonzero(g<0)])
def verify(root,Q,k):
    hard=Q[ids!=k]
    check=audit(hard)
    assert min(check['minimum'],check['wall'])>2e-8
    rec=audit_control(root,hard,W)
    path=root/rec['file']
    assert np.array_equal(hard,np.loadtxt(path,delimiter=',',skiprows=1,usecols=(3,4,5)))
    assert rec['n']==38 and rec['side']<W and len(rec['routes'])==4
    gauge=Q.copy()
    if k==2:
        # Keep all other units in the physical conversion. The displaced upright is
        # flush to the wall and #1 (up to 2e-6); the active third support is along n6.
        T=Q[1,1]-.5
        a=(unit[0]@(np.array([W,T])-Q[6,:2])-.5)/(c+s)-1e-5
        gauge[k]=[W-a/2-2e-6,T-a/2-2e-6,0.]
    else:a=.98847
    test=audit(gauge,k,a)
    assert min(test['minimum'],test['wall'])>2e-8
    attempted=audit(Q)
    assert attempted['conflicts'] and all(k in (i,j)for i,j,z in attempted['conflicts'])
    return dict(omitted=k,labels=ids[ids!=k].tolist(),physical=rec,sha=sha(path),checked=check,
                diagnostic=dict(pose=gauge[k].tolist(),side=a,polygon=test),unit_try=attempted,
                elbow={str(i):Q[i].tolist() for i in [2,3,5,6,29,32,34]})
def main():
    out=Path(sys.argv[1])if len(sys.argv)>1 else Path(__file__).parent
    held=verify(out/'held',q,34)
    moved=verify(out/'reassigned',X,2)
    same=X.copy();same[6]=q[6]
    attempt=audit(same)
    assert [(i,j)for i,j,g in attempt['conflicts']]==[(6,34)]
    assert [(i,j)for i,j,g in moved['unit_try']['conflicts']]==[(2,6)]
    chk=ray(X)
    print('held',held['physical']['side'],held['diagnostic']['side'],attempt)
    print('changed',moved['physical']['side'],moved['diagnostic']['side'],moved['unit_try'])
    print('bound',chk)
    result=dict(board='255b8e7',pins=pins,held=held,reassigned=moved,
              elbow_restored_old_6=attempt,free_retile=dict(host_labels=keep.tolist(),**chk),
              score_change=0)
    (out/'receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('s CPU incl. imports:',process_time()-tick)
    assert process_time()-tick<110
if __name__=='__main__':main()

