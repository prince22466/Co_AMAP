"""Rational rigid cover and independent edge-intersection bent check."""
from collections import Counter,deque
from decimal import Decimal as D,getcontext
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
from ..ultra_58_crossweave.receipt import audit
from ..ultra_318.strike import V20
from .chambers import E,LT
getcontext().prec=60

def d(x):return D(str(x))
def floor(x):return math.floor(x)

def segment_flow(X,Y,Hj,Vj):
    H=[(x,a,b,k) for x,t in zip(X,Hj) for a,b,k in t if k]
    V=[(y,a,b,k) for y,t in zip(Y,Vj) for a,b,k in t if k]
    p,q=len(H),len(V);n=p+q+2;T=n-1
    cap=[[0]*n for _ in range(n)]
    for i,(x,a,b,c) in enumerate(H):
        cap[0][i+1]=c
        for j,(y,l,h,k) in enumerate(V):
            if a<=y<=b and l<=x<=h:cap[i+1][p+j+1]=1
    for j,(y,l,h,k) in enumerate(V):cap[p+j+1][T]=k
    M=[a.copy() for a in cap];f=0
    while True:
        prev=[None]*n;prev[0]=0;todo=deque((0,))
        while todo and prev[T] is None:
            v=todo.popleft()
            for u in range(n):
                if M[v][u] and prev[u] is None:prev[u]=v;todo.append(u)
        if prev[T] is None:
            # Integer min-cut verified independently of the augment choices.
            assert f==sum(cap[i][j] for i in range(n) for j in range(n) if prev[i] is not None and prev[j] is None)
            return f
        m=10**9;u=T
        while u:
            v=prev[u];m=min(m,M[v][u]);u=v
        u=T;f+=m
        while u:
            v=prev[u];M[v][u]-=m;M[u][v]+=m;u=v

def coverage(boxes,a,b):
    # Prove every vertical slice of the center square is covered.
    xx=sorted(set([a,b]+[max(a,min(b,v)) for p,q in boxes for v in (p[0],q[0])]))
    probes=sorted(set(xx+[(x+y)/2 for x,y in zip(xx[:-1],xx[1:])]))
    for x in probes:
        R=sorted((p[1],q[1]) for p,q in boxes if p[0]<=x<=q[0])
        last=a
        for c,h in R:
            if c>last:break
            last=max(last,h)
        assert last>=b
    return len(probes)

def check_rigid(row,L):
    eps=D('0.000000001')
    rho=D('3.535533905932')
    assert rho*rho<D('12.5')
    boxes=[]
    hist=Counter();N=0
    for r in row['closed']:
        lo=[d(x)-eps for x in r['lo']];hi=[d(x)+eps for x in r['hi']]
        boxes.append((lo,hi))
        xy=[(a+b)/2 for a,b in zip(lo,hi)]
        g=rho-sum((b-a)/2 for a,b in zip(lo,hi))-eps
        X,Y=[[d(u) for u in q] for q in r['proof']['cuts']]
        for Z in (X,Y):
            a=[D(0)]+Z+[L]
            assert max(y-x for x,y in zip(a[:-1],a[1:]))<D(1)
        def chord(x,i):
            s=g-abs(x-xy[i])
            if s<=0:return [(D(0),L,floor(L))]
            c=xy[1-i]-s;v=xy[1-i]+s
            return [(D(0),c,floor(c)),(v,L,floor(L-v))]
        H=[chord(x,0) for x in X];V=[chord(y,1) for y in Y]
        k=segment_flow(X,Y,H,V)
        assert k<=75 and k<=r['proof']['cap']
        hist[k]+=1;N+=1
    n=coverage(boxes,rho,L-rho)
    return dict(leaves=N,vertical_slabs=n,upper_counts=dict(hist),largest=max(hist))

def bent(R,C,L):
    T=np.longdouble
    S=np.array([[-1,-1],[1,-1],[1,1],[-1,1]],dtype=T)
    polys=[]
    for r in np.asarray(R,dtype=T):
        c=np.cos(r[4]);s=np.sin(r[4])
        polys.append(r[:2]+(S*r[2:4])@np.array([[c,s],[-s,c]],dtype=T))
    def chord(x,axis):
        obs=[]
        for W in polys:
            Z=[]
            for a,b in zip(W,np.roll(W,-1,axis=0)):
                vx=a[axis];vy=b[axis]
                if (vx<=x<=vy or vy<=x<=vx) and abs(vx-vy)>1e-15:
                    Z.append(a[1-axis]+(b[1-axis]-a[1-axis])*(x-vx)/(vy-vx))
            if len(Z)>=2:
                p=max(T(0),min(Z)+T(E));q=min(L,max(Z)-T(E))
                if p<q:obs.append((p,q))
        obs.sort();U=[];a=T(0)
        for p,q in obs:
            if p>a:U.append((a,p,floor(p-a+T(E))))
            a=max(a,q)
        if L>a:U.append((a,L,floor(L-a+T(E))))
        return U
    X,Y=[np.asarray(z,dtype=T) for z in C]
    return segment_flow(X,Y,[chord(x,0) for x in X],[chord(y,1) for y in Y])

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('run',type=Path);args=a.parse_args();R=args.run
    p=R/'report.json';J=json.loads(p.read_bytes())
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    # Slightly relax the decimal target before verifying all original leaves.
    L=d(LT)+D('0.00000000005')
    only=check_rigid(J['rigid'][-1],L)
    C=Counter()
    for r in J['profiles']:
        z=bent(r['guaranteed_rects'],r['proof']['cuts'],np.longdouble(LT))
        assert z<=r['capacity'];C[z]+=1
    old=J['original'];a0=audit(R/old['file'],max(x['wall_max'] for x in old['routes'].values())+4e-10)
    Z=[]
    for x in J['leading_physical']:
        Z.append(audit(R/x['path'],LT))
    s=dict(rigid_translation_scope=dict(box_side=str(L),**only),
           bent_profile_count=len(J['profiles']),independent_bent_upper_histogram=dict(sorted(C.items())),
           original=a0,bent_physical=Z,ledger_sha=hashlib.sha256(p.read_bytes()).hexdigest())
    (R/'audit.json').write_text(json.dumps(s,indent=2)+'\n')
    print(only,'bent',sorted(C.items()),'actual',[z['n'] for z in Z],flush=True)

if __name__=='__main__':main()
