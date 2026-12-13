"""Fixed constructions only. All support tests in Q(sqrt(2))."""
import csv, hashlib, itertools, json, math, sys
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
assert __debug__
W = F('8.670')
C, S = F(24999999,25000001), F(10000,25000001)
assert C*C + S*S == 1
BITS = tuple(itertools.product((0,1),repeat=2))
# Scaled coordinates U=sqrt(2)u=x+y-W, V=sqrt(2)v=y-x.
# Each individual tile has all vertices rational or all sqrt(2)*rational.
def banks(ranks):
    a=[]
    for (sx,sy),q in zip(((1,1),(-1,-1),(1,-1),(-1,1)),ranks): # SW NE NW SE
        for i in range(q):
            for j in range(q-i):
                p=[]
                for l,m in BITS:
                    x=i+l if sx==1 else W-i-l
                    y=j+m if sy==1 else W-j-m
                    p.append((x+y-W,y-x))
                a.append(('wall',0,((1,1),(1,-1)),p))
    return a
def rail(tag,x,y,n,h,c=F(1),s=F(0)):
    return [(tag,1,((c,s),(-s,c)),[(x+c*(i+l)-s*(j+m),y+s*(i+l)+c*(j+m))
            for l,m in BITS]) for i in range(n) for j in range(h)]
def sign(a,b): # sign(a+b*sqrt(2)) for rational a,b
    if a<0:return -sign(-a,-b)
    if b<0:return (a*a>2*b*b)-(a*a<2*b*b)
    return int(a+b>0)
def cmp(x,i,y,j):
    return sign((1-i)*x-(1-j)*y,i*x-j*y)
def proj(t,n):
    z=[x*n[0]+y*n[1] for x,y in t[3]]
    return min(z),max(z)
def clear(t,v):
    for n in t[2]+v[2]:
        l,h=proj(t,n);L,H=proj(v,n)
        if cmp(l,t[1],H,v[1])>=0 or cmp(L,v[1],h,t[1])>=0:return True
    return False
def check(a):
    for n in itertools.product((-1,1),repeat=2):
        test=[cmp(proj(t,n)[1],t[1],W,0) for t in a]
        assert max(test)==0 # reaches this wall without crossing it
    for t,v in itertools.combinations(a,2):assert clear(t,v)
    return dict(roles=dict(Counter(t[0]for t in a)), count=len(a),
                exact_pairs=math.comb(len(a),2),exact_wall_tests=4*len(a))
a = banks([4,4,4,4])+rail('field',F('-2.5'),F('-2.5'),5,5)
fixed=banks([2,2,6,5])+rail('middle',-4,F('-.884'),8,2)
end=rail('terminal',F('-3.900'),F('-1.8877'),8,1,C,S)
assert [len(a),len(fixed),len(end)]==[65,58,8]
tip=max(x for t in end for x,y in t[3])
assert tip>F('4.0999') and cmp(tip,1,W-3,0)>0
assert cmp(max(x+y for t in end for x,y in t[3]),1,W-4,0)<0
assert max(y for t in end for x,y in t[3])<F('-.884')
assert cmp(min(y for t in end for x,y in t[3]),1,-(W-6),0)>0

# Exact signs in the continuous argument, using d=1/sqrt(2).
eps=F('.010'); vcut=F('-1.683'); floor=F('-.884')
assert cmp(W-3,0,4+eps,1)<0 and cmp(W-7,0,F('1.181'),1)<0
assert eps**2+(F('1.181')-F('1.116'))**2<F(1,4)
assert F(95,100)/27<F('.188')**2 and F('.4')**2*F('.2')<F('.188')**2
assert floor + eps - F('.812') < vcut
assert cmp(1-(W-6),0,vcut+F('.5'),1)>0
assert cmp(W,0,F(9,2)-vcut,1)<0
pinned='241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72'
sides={'66':'8.656854249492387','67':'8.707106781186555'}
if len(sys.argv)>1:
    p=Path(sys.argv[1])
    assert hashlib.sha256(p.read_bytes()).hexdigest()==pinned
    with p.open(newline='')as f:assert {n:v for n,v in csv.reader(f)if n in sides}==sides
print(json.dumps(dict(s13_scalar_sha256=pinned, s13=sides, side=str(W),control=check(a),
     exchange=check(fixed+end),fixed=len(fixed),additional_capacity=8,terminal_max_u=str(tip),
     result='Same-width count gain over the toy only; no score or parser run.'),indent=2,sort_keys=True))
