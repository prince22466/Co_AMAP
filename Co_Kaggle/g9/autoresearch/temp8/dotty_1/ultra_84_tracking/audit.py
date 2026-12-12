"""Independent Decimal rational-guard support/coverage replay for n84."""
from collections import Counter,deque
from decimal import Decimal as D,getcontext
from pathlib import Path
import argparse,hashlib,itertools,json,math
from autoresearch.common.geometry import groups
from ..ultra_58_crossweave.receipt import audit as v20_audit
getcontext().prec=60
L=D('9.692934799');STEP=D('.999997');PI=D('3.14159265358979323846264338327950288419716939937510')
W0=D('.489');S=D('.5');M=D('0.00000000001');INF=D('Infinity')
def pt(x):return tuple(D(str(v)) for v in x)
def dot(a,b):return sum(u*v for u,v in zip(a,b))
def perp(a):return (-a[1],a[0])
def sub(a,b):return tuple(u-v for u,v in zip(a,b))
def add(a,b):return tuple(u+v for u,v in zip(a,b))
def mul(s,a):return tuple(s*u for u in a)
def cs(x):
    t=D(1);c=t;u=x;s=x
    for i in range(1,63):
        t*=(-x*x)/((2*i-1)*(2*i));c+=t
        u*=(-x*x)/((2*i)*(2*i+1));s+=u
    return c,s
def support(v,r):
    p,u,w,h=r
    return w*abs(dot(v,u))+h*abs(dot(v,perp(u)))
def xbox(S):
    lo=[];hi=[]
    for i in range(2):
        a,b=((D(1),D(0)) if i==0 else (D(0),D(1)))
        lo.append(min(r[0][i]-support((a,b),r) for r in S))
        hi.append(max(r[0][i]+support((a,b),r) for r in S))
    return lo,hi
def source():
    Q=[pt(v) for v in next(x for n,x in groups(Path('submission_13.csv')) if n==84)]
    P=[((x,y),cs(a),S,S) for x,y,a in Q]
    lo,hi=xbox(P);z=tuple((a+b-L)/2 for a,b in zip(lo,hi))
    A=[(sub(r[0],z),r[1],r[2],r[3]) for r in P]
    J={i:r for i,r in enumerate(A) if min(abs(r[1][0]),abs(r[1][1]))>D('.24')}
    assert len(J)==37
    return Q,J
def enclosure(row,Q,orig,cols):
    basis=perp(cs(W0))
    K=row['column'];ss=K if isinstance(K,list) else [K] if K is not None else []
    selected={i for k in ss for i in cols[k]['members']}
    assert all(cols[k]['contact_connected'] for k in ss)
    # Independently confirm the contact connectivity of each selected
    # old column with rational support, not its index order.
    for k in ss:
        C=set(cols[k]['members']);A={min(C)};V=set()
        while A:
            V|=A;J=set()
            for u in A:
                p,x,*_=orig[u]
                for v in C-V:
                    q,y,*_=orig[v]
                    if max(abs(dot(n,sub(p,q)))-support(n,orig[u])-support(n,orig[v])
                           for n in (x,y,perp(x),perp(y)))<D('.000003'):J.add(v)
            A=J
        assert V==C
    lo,hi=pt(row['motion']);d=(hi-lo)/2;m=(hi+lo)/2
    P=[];mind=D(1)
    for (i,p),X in zip(sorted(orig.items()),row['inner']):
        x,y,a,b,theta=pt(X);T=((x,y),cs(theta),a,b)
        mid=add(p[0],mul(m,basis)) if i in selected else p[0]
        drift=abs(theta-Q[i][2])
        amp=d if i in selected else 0
        trans=D('.0004')*D('1.414213562373096') if row['jitter'] else 0
        spin=PI/3600+M if row['jitter'] else 0
        for n in (p[1],perp(p[1])):
            h=support(n,T)+abs(dot(n,sub(T[0],mid)))+amp*abs(dot(n,basis))
            s=S-h-trans-D('.707106781186548')*(drift+spin)
            assert s>M,(row['name'],i,s)
            mind=min(mind,s)
        P.append(T)
    return P,mind

def gap_at(R,z,axis):
    O=[]
    for p,u,h,v in R:
        a=-INF;b=INF
        for w,r in ((u,h),(perp(u),v)):
            k=w[axis]*(z-p[axis]);c=w[1-axis]
            o,q=sorted(((-r-k)/c,(r-k)/c))
            a=max(a,o);b=min(b,q)
        if a<b:
            a+=p[1-axis]+M;b+=p[1-axis]-M
            if a<b:O.append((a,b))
    a=-INF;F=[]
    for l,h in sorted(O):
        if l>a:F.append((z,a,l))
        a=max(a,h)
    F.append((z,a,INF));return F

def eval_flow(A,B):
    p=len(A);q=len(B);N=p+q+2;T=N-1
    C=[[0]*N for _ in range(N)]
    for i,(x,a,b,k) in enumerate(A):
        C[0][i+1]=k
        for j,(y,l,h,m) in enumerate(B):
            if a<=y<=b and l<=x<=h:C[i+1][p+j+1]=1
    for j,(_,_,_,k) in enumerate(B):C[p+j+1][T]=k
    M=[a.copy() for a in C];t=0
    while True:
        prev=[None]*N;prev[0]=0;W=deque((0,))
        while W and prev[T] is None:
            v=W.popleft()
            for u,k in enumerate(M[v]):
                if k and prev[u] is None:prev[u]=v;W.append(u)
        if prev[T] is None:
            assert t==sum(C[i][j] for i in range(N) if prev[i] is not None for j in range(N) if prev[j] is None)
            return t
        j=T
        while j:
            i=prev[j];M[i][j]-=1;M[j][i]+=1;j=i
        t+=1

def by_leaf(row,P):
    a0,b0=list(map(pt,row['domain']))
    W=[];hist=Counter();area=D(0);C={}
    for tag in ('closed','unresolved'):
        for r in row[tag]:
            a,b=pt(r['lo']),pt(r['hi']);W.append((a,b))
            assert all(a0[i]<=a[i]<b[i]<=b0[i] for i in range(2))
            if tag=='unresolved':continue
            u,v,kind=r['chosen'];U=[]
            for axis,ph in enumerate((D(str(u)),D(str(v)))):
                X=[ph+i*STEP for i in range(9)]
                assert 0<ph+a[axis] and ph+b[axis]<1
                assert X[-1]+a[axis]>L-1 and X[-1]+b[axis]<L
                T=[]
                for x in X:
                    key=(axis,x)
                    if key not in C:C[key]=gap_at(P,x,axis)
                    for z,l,h in C[key]:
                        k=math.floor(min(L,h-l,h+b[1-axis],L-l-a[1-axis]))
                        if k>0:T.append((z,l,h,k))
                U.append(T)
            k=(min(sum(v[3] for v in T) for T in U) if kind=='unary' else eval_flow(*U))
            assert k<47 and k<=r['cap'],(row['name'],r,k)
            hist[k]+=1;area+=(b[0]-a[0])*(b[1]-a[1])
    X=sorted(set(x for a,b in W for x in (a[0],b[0])))
    U=sorted(set(X+[(x+y)/2 for x,y in zip(X[:-1],X[1:])]))
    for x in U:
        t=a0[1]
        for a,b in sorted((a[1],b[1]) for a,b in W if a[0]<=x<=b[0]):
            assert a<=t;t=max(t,b)
        assert t==b0[1]
    return dict(checked_closed=sum(hist.values()),audited_caps=dict(sorted(hist.items())),
                closed_fraction=float(area/((b0[0]-a0[0])*(b0[1]-a0[1]))),
                unresolved=len(row['unresolved']),checked_cover_slices=len(U))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('d',type=Path);args=p.parse_args();d=args.d
    q=d/'report.json';J=json.loads(q.read_text());assert len(J['families'])==12
    Q,G=source();cols={a['bin']:a for a in J['columns']}
    lo,hi=xbox(list(G.values()))
    a,b=list(map(pt,J['rigid_physical_translation_bounds']))
    assert all(a[i]<-lo[i] and b[i]>L-hi[i] for i in range(2))
    E=[]
    for R in J['families']:
        P,g=enclosure(R,Q,G,cols);v=by_leaf(R,P)
        E.append(dict(name=R['name'],column=R['column'],motion=R['motion'],
                      containment_guard=float(g),**v))
    A=J['certified_control'];q0=v20_audit(d/'control'/A['file'],A['bound'])
    assert A['n']==84 and q0['side']==A['side'] and json.loads(json.dumps(q0['routes']))==A['routes']
    R=dict(primary_sha=hashlib.sha256(q.read_bytes()).hexdigest(),families=E,positive=q0)
    (d/'audit.json').write_text(json.dumps(R,indent=2)+'\n')
    print([(a['name'],a['column'],a['checked_closed'],a['unresolved'],max(a['audited_caps'],default=None)) for a in E],
          'full n84 control',q0['side'],flush=True)
if __name__=='__main__':main()
