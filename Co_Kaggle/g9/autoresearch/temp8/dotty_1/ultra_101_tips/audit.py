"""Independent rational strike/Hall closure audit and physical n101 control."""
from collections import Counter,deque
from decimal import Decimal as D,getcontext
from pathlib import Path
import argparse,hashlib,itertools,json,math
from ..ultra_101_chambers.audit import coverage
from ..ultra_58_crossweave.receipt import audit as physical
getcontext().prec=55
def d(x):return D(str(x))
L=D('10.530533906');H=D('.5');G=D('.0000025');g=G/2
R=D('.025');e=D('0.00000000001')
s=D('.707106781186547524400844362104849');S=s+D('1e-33')
rt=D('1.414213562373095048801688724209698');T=D('.001047197551196599')
CORN=(-2,-2),(-2,2),(2,2),(2,-2)
assert 2*s*s<1<2*S*S and rt*rt<2
# Decimal radian bound from pi < 3.141592653589794.
assert D('3.141592653589794')*D('.06')/180<T

def skeleton(mask,P,Q):
    m=[(x+y)/2 for x,y in zip(P,Q)]
    b=sum(((x-y)/2)**2 for x,y in zip(Q,P)).sqrt()+e
    out=[]
    for i,j in itertools.product(range(-2,3),repeat=2):
        if any(k and abs(i-a)+abs(j-c)<=(k==3) for k,(a,c) in zip(mask,CORN)):continue
        h=H-b-(D(i*i+j*j).sqrt()+D('1e-50')+S)*T-G
        x=L/2+m[0]+(i-j)*s;y=L/2+m[1]+(i+j)*s
        # (i±j)*s differs from the exact nominal centre by <4e-33;
        # included below by an additional rational inward pad.
        out.append((x,y,h*rt-e))
    return out

def segments(core,pts,axis):
    result=[]
    for z in pts:
        obs=[]
        for r in core:
            h=r[2]-abs(r[axis]-z)
            if h>0:obs.append((r[1-axis]-h,r[1-axis]+h))
        old=D(0)
        for a,b in sorted(obs)+[(L,L)]:
            k=math.floor(a-old)
            if k>0:result.append((z,old,a,k))
            old=max(old,b)
    return result

def blocked(P,Q,core):
    x0,y0=P;x1,y1=Q
    center=((x0+x1)/2,(y0+y1)/2)
    for u,v in itertools.product((0,1),repeat=2):
        x=(x0,center[0])[u];y=(y0,center[1])[v]
        a=(center[0],x1)[u];b=(center[1],y1)[v]
        m=(x+a)/2;n=(y+b)/2;p=(a-x)/2;q=(b-y)/2
        covered=False
        for i,j,r in core:
            dx=m-i;dy=n-j
            if (max(abs(dx)+p,abs(dy)+q)<r+H-g and
                max(abs(dx+dy),abs(dx-dy))+p+q<r+1-2*g):
                covered=True;break
        if not covered:return False
    return True

def net(A,B,core,use_boxes):
    o=len(A);p=len(B);N=o+p+2;Z=N-1
    M=[[0]*N for _ in range(N)]
    for i,(x,a,b,k) in enumerate(A):
        M[0][i+1]=k
        for j,(y,c,dd,kk) in enumerate(B):
            if not(a<=y<=b and c<=x<=dd):continue
            if use_boxes:
                lo=(max(x-H,c+H)-G,max(y-H,a+H)-G)
                hi=(min(x+H,dd-H)+G,min(y+H,b-H)+G)
                if any(v>u for v,u in zip(lo,hi)) or blocked(lo,hi,core):continue
            M[i+1][o+j+1]=1
    for j,(_,_,_,k) in enumerate(B):M[o+j+1][Z]=k
    Q=[a.copy() for a in M];f=0
    while True:
        prev=[-1]*N;prev[0]=0;todo=deque([0])
        while todo and prev[Z]<0:
            i=todo.popleft()
            for j,k in enumerate(Q[i]):
                if k>0 and prev[j]<0:prev[j]=i;todo.append(j)
        if prev[Z]<0:
            assert f==sum(M[i][j] for i in range(N) if prev[i]>=0 for j in range(N) if prev[j]<0)
            return f
        i=Z
        while i:
            j=prev[i];Q[j][i]-=1;Q[i][j]+=1;i=j
        f+=1

def main():
    p=argparse.ArgumentParser();p.add_argument('path',type=Path);a=p.parse_args()
    J=json.loads(a.path.read_text())
    assert d(J['L'])==L and d(J['radius'])==R
    h=Counter();matched=Counter();rows=[];N=0
    for k in J['patterns']:
        r=k['mask'];boxes=[];V=Counter()
        for tag in ('closed','unresolved'):
            for w in k[tag]:
                P=list(map(d,w['lo']));Q=list(map(d,w['hi']));boxes.append((P,Q))
                X,Y=[list(map(d,w[key])) for key in ('x','y')]
                for U in (X,Y):
                    aa=[D(0)]+U+[L]
                    assert max(v-u for u,v in zip(aa,aa[1:]))<1
                if tag=='unresolved':continue
                core=skeleton(r,P,Q)
                A,B=segments(core,X,0),segments(core,Y,1)
                F=net(A,B,core,False)
                if F>w['cap']:F=net(A,B,core,True)
                assert F<=w['cap'] and F<76,(r,F,w)
                h[F]+=1;V[F]+=1
        N+=coverage(boxes,-R,R)
        rows.append(dict(mask=r,independent_hist=dict(V),unresolved=len(k['unresolved'])))
        matched['fully_closed' if not k['unresolved'] else 'part_open']+=1
    f=(Path(__file__).parent.parent/'ultra_101_chambers/run/assembly_101_10.53554.csv')
    X=physical(f,10.535536)
    assert all(v['v20'][-1]=='ok' for v in X['routes'].values())
    A=dict(ledger_sha=hashlib.sha256(a.path.read_bytes()).hexdigest(),exact_side=str(L),
        audited_closed_leaves=sum(h.values()),cover_slabs=N,upper_hist=dict(sorted(h.items())),
        patterns=rows,summary=dict(matched),four_route_owned_control=X)
    (a.path.parent/'audit.json').write_text(json.dumps(A,indent=2)+'\n')
    print('independent closed leaves',sum(h.values()),dict(sorted(h.items())),dict(matched),'slabs',N,flush=True)
if __name__=='__main__':main()
