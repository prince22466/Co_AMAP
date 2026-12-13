"""Second check: exact rational clipping on each saved angle interval, not interval propagation."""
from fractions import Fraction as F
from pathlib import Path
import math,sys,json,csv,hashlib,time
from . import chain as C
E=F('0.00000001')
PI=F('3.14159265358979323846')
def basis(t):
    assert -1<=t<=1
    D=10**14
    def trig(first):
        return F(round(D*sum((-1)**k*t**(2*k+first)/math.factorial(2*k+first) for k in range(10))),D)
    c,s=trig(0),trig(1)
    return ((c,s),(-s,c))
def box(c):
    x,X,y,Y=[F(q,C.S)for q in c]
    return ((x,y),(X,y),(X,Y),(x,Y))
def dot(p,u):return p[0]*u[0]+p[1]*u[1]
def diff(p,q):return (p[0]-q[0],p[1]-q[1])
def clip(P,n,h):
    Q=[]
    for p,q in zip(P,P[1:]+P[:1]):
        a,b=dot(p,n)-h,dot(q,n)-h
        if a>=0:Q.append(p)
        if a*b<0:Q.append(tuple(x+a*(y-x)/(a-b)for x,y in zip(p,q)))
    return Q
def vertices(A,p,w):
    return [tuple(o+i*u+j*v for o,u,v in zip(p,*A))for i,j in box_unit(w)]
def box_unit(m):return [(-m,-m),(m,-m),(m,m),(-m,m)]
def target(r,obstacles):
    source=box(r['domain'])
    result=[];checked=0;last=-C.N
    for z in r['intervals']:
        lo,hi=z['lo'],z['hi']
        assert last==lo<hi
        last=hi
        B=basis(PI*(lo+hi)/(8*C.N))
        rad=F(355*(hi-lo),113*8*C.N)
        half=F(1,2)/(1+rad)
        shape=vertices(B,(0,0),half)
        P=[list(source)]
        for O,U in obstacles:
            current=[]
            for n in B+U:
                for signed in (n,(-n[0],-n[1])):
                    h=max(dot(v,signed)for v in O)-min(dot(v,signed)for v in shape)-E
                    for pl in P:
                        checked+=1
                        q=clip(pl,signed,h)
                        if q:current.append(q)
            P=current
            if not P:break
        if P:
            assert r['implied_box']
            K=box(r['implied_box'])
            for pl in P:
                assert all(abs(dot(diff(k,p),u))<half-E for p in pl for k in K for u in B)
        result.append(len(P))
    assert last==C.N
    return dict(intervals=len(result),signed_clips=checked,possible_polygons=sum(result),
                possible_intervals=sum(i>0 for i in result))
def check(d):
    rec=json.loads((d/'receipt.json').read_text())['proof']
    T={}
    for i,r in enumerate(csv.DictReader(C.SRC.open())):
        j=i+(i>=34)
        if j in (2,4,5,6):continue
        point=(F(r['x'])+C.W/2,F(r['y'])+C.W/2)
        A=basis(F(r['angle']))
        T[j]=(vertices(A,point,F(1,2)),A)
    assert len(T)==34
    def rect(b):return (box(b),basis(F(0)))
    a=target(rec['side'],[T[3],T[1]])
    b=target(rec['stop'],[T[29],T[3],rect(rec['ceiling']),rect(rec['side']['implied_box'])])
    c=target(rec['tip'],[T[q]for q in [35,32,29,30,3,33]]+[rect(rec['stop']['implied_box'])])
    assert c['possible_polygons']==0
    return dict(receipt_sha=hashlib.sha256((d/'receipt.json').read_bytes()).hexdigest(),
                side=a,stop=b,tip=c)
if __name__=='__main__':
    d=Path(sys.argv[1]);out=check(d)
    f=d/'clip.json'
    if '--verify'in sys.argv:assert json.loads(f.read_text())==out
    else:f.write_text(json.dumps(out,indent=2)+'\n')
    print(out,'cpu',time.process_time())

