"""Fresh phase-lattice hub specimens; actual fixed-angle hard-square constraints."""
import itertools,math
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from ..ultra_318.strike import verts,intra,validate
from ..ultra_58_crossweave.receipt import audit as v20_audit
H=.999997
SEP=5e-7
NEAR=3e-6
M=.009

def family(angle,indices,maxcases=320):
    t=math.radians(angle);c,s=math.cos(t),math.sin(t)
    h=(c+s-H)*.5-M
    U=np.array([[c,s],[-s,c],[-c,-s],[s,-c]])
    starts=[(1,1),(4,4)]
    result=[]
    initial=0
    for extra in itertools.combinations(range(6),3):
        path=[starts[0]]
        for k in range(6):
            x,y=path[-1];path.append((x+(k in extra),y+(k not in extra)))
        A=set(path);link={}
        for x,y in starts:
            A.add((x,y))
            A|={(x+1,y),(x,y+1),(x-1,y),(x,y-1)}
            for q,(u,v) in enumerate([(x+1,y),(x,y+1),(x-1,y),(x,y-1)]):
                link[((x,y),(u,v))]=q
        assert len(A)==13
        A=sorted(A); K={x:i for i,x in enumerate(A)}
        X=np.array(A,float)*H;N=len(A)
        todos=[(a,b) for a,b in zip(path[:-1],path[1:]) if (a,b) not in link and (b,a) not in link]
        assert len(todos)==4
        def row(i,j,v):
            z=np.zeros(2*N);z[2*i:2*i+2]=-v;z[2*j:2*j+2]=v
            return z,v@(X[j]-X[i])
        for case in range(1<<len(todos)):
            initial+=1
            L=dict(link)
            for k,(a,b) in enumerate(todos):
                if a[0]==b[0]:p=(0 if case>>k&1 else 1)
                else:p=(3 if case>>k&1 else 0)
                L[a,b]=p
            W=[];K0=[];done=set()
            for (a,b),p in L.items():
                i,j=K[a],K[b]
                z,w=row(i,j,U[p]);W.append(-z);K0.append(w-1-SEP)
                for v in U:
                    z,w=row(i,j,v);W.append(z);K0.append(1+NEAR-2e-9-w)
                done.add(tuple(sorted((i,j))))
            for i,j in itertools.combinations(range(N),2):
                if (i,j) in done:continue
                V=U@(X[j]-X[i])
                if V.max()-2*h*(c+s)>=1+SEP:continue
                p=int(np.argmax(V));z,w=row(i,j,U[p]);W.append(-z);K0.append(w-1-SEP)
            bounds=[(-h,h)]*(2*N)
            for a in starts:
                if indices==0:bounds[2*K[a]:2*K[a]+2]=[(0,0)]*2
                if indices==1:bounds[2*K[a]:2*K[a]+2]=[(-h,h)]*2
            q=linprog(np.zeros(2*N),A_ub=np.asarray(W),b_ub=np.asarray(K0),bounds=bounds,method='highs')
            if not q.success:continue
            R=np.c_[X+q.x.reshape((-1,2)),np.full(N,t)]
            if intra(R)<2e-8:continue
            result.append(dict(cells=A,phase=q.x.reshape((-1,2)).tolist(),P=R.tolist(),path=path,
                               links=[(a,b,p) for (a,b),p in L.items()],tested=initial))
            return result
    return result

def place(R,L):
    X=np.asarray(R,float).copy()
    X[:,:2]+=(L-6*H)*.5+H/2
    v=verts(X)
    assert v.min()>=0 and v.max()<=L and intra(X)>2e-8
    return X

def audit_control(out,P,L):
    out.mkdir(exist_ok=True,parents=True)
    s=validate(out,P,len(P),L)
    return dict(file=s['file'],box=L,**v20_audit(out/s['file'],L))

def isolated(angle,L,out):
    t=math.radians(angle);b=(math.cos(t)+math.sin(t)-H)/2
    u=(1+1e-6-H*math.cos(t))/(math.cos(t)+math.sin(t))
    assert u<b-M
    R=np.array([(0,0,t),(H+u,u,t),(-u,H+u,t),(-H-u,-u,t),(u,-H-u,t)])
    R[:,:2]+=L*.5
    return audit_control(out,R,L)
