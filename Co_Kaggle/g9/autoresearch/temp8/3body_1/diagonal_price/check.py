"""Static scalar audit and one rational toy; standard library, no pose files."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
import json
from math import isqrt
from pathlib import Path
import sys

PIN = "241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72"
T = 10**15
R = 10**22
M = 10**25
ETA = 10**7  # For sensitivity example, nominal side inflated by 1+1/ETA.
BUDGET = 32
TARGETS = [n for n in range(1,1001) if n != isqrt(n)**2]
SMALL = [12,17,18,19,20,26,28,29,30,31,37,38,39,40,41,42,43,50,51,52,53,54,55,56,57,58]


def fmt(a,d):
    assert d==10**(len(str(d))-1) and a>=0
    return f"{a//d}.{a%d:0{len(str(d))-1}d}"


def read(path):
    raw=Path(path).read_bytes()
    assert sha256(raw).hexdigest()==PIN
    lines=[row.split(",") for row in raw.decode().splitlines()[1:]]
    L={int(n):F(s)*T for n,s in lines}
    assert sorted(L)==list(range(1,1001)) and all(x.denominator==1 for x in L.values())
    for n,v in L.items():
        assert (v+1)**2 >= n*T*T and (isqrt(n)**2==n or isqrt(n)*T<v<=(isqrt(n)+1)*T)
    return {n:int(v) for n,v in L.items()}


def toy():
    # Coordinates are local rational arithmetic only. Not a CSV generator.
    d1,d2=F(5,7),F(13,17)
    D=max(d1,d2)
    I,J={0,1},{3,4}
    parts=[]
    def add(x,y,z,c=F(1),s=F(0)):
        assert c*c+s*s==1
        parts.append((x,y,(c,s),(-s,c),z))
    for i in range(5):
        for j in range(5):
            if (i in I and j in I) or (i in J and j in J): continue
            add(i+F(1,2)+(D if i>=j else 0),j+F(1,2)+(D if i<j else 0),
                "lower" if i>=j else "upper")
    assert len(parts)==17
    for a,h,c,s,tag in [(0,d1,F(4,5),F(3,5),"A"),(3,d2,F(12,13),F(5,13),"B")]:
        side=2+h
        assert h*(c+s)==1
        for i in (0,1):
            for j in (0,1):
                add(a+F(1,2)+i*(1+h),a+F(1,2)+j*(1+h),tag)
        add(a+side/2,a+side/2,tag,c,s)
    assert len(parts)==27 and len({p[:2]for p in parts})==27

    def dot(u,v):
        return u[0]*v[0]+u[1]*v[1]
    def support(p,u):
        return (abs(dot(p[2],u))+abs(dot(p[3],u)))/2
    def walls(p,a,side):
        return [s*(p[j]-a)+(side if s<0 else 0)-support(p,u)
                for j,u in enumerate([(1,0),(0,1)]) for s in (1,-1)]
    for p in parts:
        if p[-1]=="A": assert min(walls(p,0,2+d1))>=0
        if p[-1]=="B": assert min(walls(p,3,2+d2))>=0
    gaps=[v for p in parts for v in walls(p,0,5+D)]
    groups={}
    for p,q in combinations(parts,2):
        delta=(p[0]-q[0],p[1]-q[1])
        g=max(abs(dot(delta,u))-support(p,u)-support(q,u) for u in p[2:4]+q[2:4])
        assert isinstance(g,F) and g>=0
        groups.setdefault("/".join(sorted([p[-1],q[-1]])),[]).append(g)
    assert min(gaps)==0 and len(gaps)==108 and sum(map(len,groups.values()))==351
    return dict(count=27,wall_tests=len(gaps),touching_walls=gaps.count(0),
                side=str(5+D),pairs={k:[len(v),v.count(0),str(min(v))] for k,v in groups.items()})


def module(n,width):
    k=isqrt(n)
    h=width-T*k
    assert 0<h<T and k*k<n<(k+1)**2
    return k+1,n-k*k,h


def table(items):
    # A[c][q]: minimum max fraction with cost <=c and bonus >=q.
    # A=1 is a sentinel for infeasibility.
    A=[[0]+[T]*64 for c in range(BUDGET+1)]
    for c in range(1,BUDGET+1):
        for d,r,h in items:
            if d>c:continue
            for q in range(1,2*c+1):
                v=max(h,A[c-d][max(0,q-r)])
                if v<A[c][q]: A[c][q]=v
    return A


def lookup(A):
    return {n:isqrt(n)*T+A[isqrt(n)+1][n-isqrt(n)**2] for n in TARGETS}


def incremental(B,new):
    # Independent convolution with the old envelope. Also price ordinary lifts.
    C=table(new)
    previous=lookup(B)
    frame,chain,pure={}, {}, lookup(C)
    for n in TARGETS:
        k=isqrt(n)
        b,r=k+1,n-k*k
        simple=min([T]+[h for d,s,h in new if d<=b and s>=r])
        frame[n]=min(previous[n],k*T+simple)
        h=min(max(C[c][q],B[b-c][r-q]) for c in range(b+1) for q in range(r+1))
        chain[n]=k*T+h
        pure[n]=min(previous[n],pure[n])
        assert chain[n]<=pure[n]<=frame[n]<=previous[n]
        if len(new)==1:
            d,s,h0=new[0]
            # Closed form: all copies of the fresh primitive have one shared h0.
            p=min([T]+[B[b-m*d][max(0,r-m*s)] for m in range(1,b//d+1)])
            assert chain[n]==min(previous[n],k*T+max(h0,p))
    return frame,pure,chain


def gain(old,new,eta=False):
    winning=[]
    low=high=0
    # Chosen hypothetical guard only in this comparison.
    a,b=(ETA+1,ETA) if eta else (1,1)
    for n in TARGETS:
        z=old[n]*b-new[n]*a
        if z<=0:continue
        winning.append(n)
        x=isqrt(n*R*R)
        u=z*M*R
        low+=u//(b*T*(x+1))
        high+=-(-u//(b*T*x))
    assert 0<=high-low<500000
    return dict(counts=winning,score_interval=[fmt(low,M),fmt(high,M)])


def main():
    L=read(sys.argv[1] if len(sys.argv)>1 else "../../s13_scalar_spans_only.csv")
    old=[module(n,L[n]) for n in TARGETS if L[n]<(isqrt(n)+1)*T]
    assert len(old)==559
    B=table(old)
    baseline=lookup(B)
    assert all(0<=L[n]-baseline[n]<10**6 for n in TARGETS)
    out={"synthetic":toy(),"scalar_sha":PIN,"baseline_559":gain(L,baseline),
         "max_baseline_width_advantage":fmt(max(L[n]-baseline[n] for n in TARGETS),T)}
    tests={str(n):[n] for n in SMALL}
    tests.update({"30+31":[30,31],"31+43":[31,43],"31+42+43":[31,42,43],
                  "31_5.993":[31],"43_6.993":[43],"31+43_5.993_6.993":[31,43]})
    menu={}
    for name,ids in tests.items():
        widths={n:L[n]-(7 if "_" in name else 10)*10**12 for n in ids}
        modules=[module(n,y) for n,y in widths.items()]
        frame,pure,chain=incremental(B,modules)
        # Rebuild jointly as a second check in multi-primitive cases.
        if len(ids)>1:assert chain==lookup(table(old+modules))
        menu[name]=dict(widths={str(n):fmt(v,T) for n,v in widths.items()},
            ordinary=gain(baseline,frame),fresh_diagonal=gain(baseline,pure),
            with_helpers=gain(baseline,chain),guarded=gain(baseline,chain,True))
    assert menu["31"]["with_helpers"]==menu["30+31"]["with_helpers"]
    assert menu["31+43"]["with_helpers"]==menu["31+42+43"]["with_helpers"]
    for a,b,extra in [("31+43",["31","43"],{157}),("31+43_5.993_6.993",["31_5.993","43_6.993"],{157})]:
        joint=set(menu[a]["with_helpers"]["counts"])
        A,C=(set(menu[t]["with_helpers"]["counts"]) for t in b)
        assert A&C=={42}
        assert joint==A|C|extra
    out["prices"]=menu
    print(json.dumps(out,indent=2,sort_keys=True))


if __name__=="__main__":
    main()
