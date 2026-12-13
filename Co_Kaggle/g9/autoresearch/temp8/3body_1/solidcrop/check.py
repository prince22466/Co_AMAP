"""Static exact checks for the one-solid rectangular frontier. No pose inputs."""
from itertools import combinations
from hashlib import sha256
from pathlib import Path
from fractions import Fraction as F
import json,sys

# Exact (a+b sqrt(2)) / 12000000; products are never rounded.
U=12000000
def q(i,d=1):
    assert i*U%d==0
    return (i*U//d,0)
def add(a,b):return (a[0]+b[0],a[1]+b[1])
def sub(a,b):return (a[0]-b[0],a[1]-b[1])
def mul(a,n,d=1):
    assert a[0]*n%d==a[1]*n%d==0
    return (a[0]*n//d,a[1]*n//d)
def product(a,b):
    x=a[0]*b[0]+2*a[1]*b[1];y=a[1]*b[0]+a[0]*b[1]
    assert x%U==y%U==0
    return (x//U,y//U)
def sign(a):
    x,y=a
    if y==0:return (x>0)-(x<0)
    if x>=0 and y>0:return 1
    if x<=0 and y<0:return -1
    return (1 if x*x>2*y*y else -1)*(1 if x>0 else -1)
def ge(a,b):return sign(sub(a,b))>=0
def mag(a):return a if sign(a)>=0 else mul(a,-1)
def strict(a,b):return sign(sub(a,b))>0
def show(a):return (a[0]+a[1]*2**.5)/U

d=(0,U//2);R=mul(d,5);h=sub(R,q(3));half=q(1,2)
def legal(W,H,X,Y,T,goal):
    pts=[]
    if T is None:
        pts=[(add(q(i),half),add(q(j),half),0)for i in range(8)for j in range(8)]
    else:
        pts=[(add(X,mul(d,i-j)),add(Y,mul(d,i+j)),1)for i in range(-2,3)for j in range(-2,3)]
        for corner,m in zip(('SW','NW','SE','NE'),T,strict=True):
            for i in range(m):
                for j in range(m-i):
                    x,y=add(q(i),half),add(q(j),half)
                    pts.append((x if corner[1]=='W' else sub(W,x), y if corner[0]=='S' else sub(H,y),0))
    assert len(pts)==goal==len(set((x,y)for x,y,t in pts))
    for x,y,t in pts:
        assert all(ge(z,d if t else half)for z in [x,sub(W,x),y,sub(H,y)])
    for a,b in combinations(pts,2):
        X,Y=mag(sub(a[0],b[0])),mag(sub(a[1],b[1]))
        if a[2]+b[2]==0:assert ge(X,q(1)) or ge(Y,q(1))
        elif a[2]+b[2]==2:assert ge(add(X,Y),mul(d,2))
        else:assert ge(X,add(half,d)) or ge(Y,add(half,d)) or ge(add(X,Y),add(q(1),d))
    return dict(n=goal,pairs=goal*(goal-1)//2,wall_tests=4*goal,check_box=[show(W),show(H)])

def main():
    a=q(99,100);b=sub(mul(h,2),a)
    W,H=add(q(8),a),add(q(8),b)
    A=product(W,H)
    Slo,Shi=q(8523,1000),q(8524,1000)
    assert strict(A,product(Slo,Slo)) and strict(product(Shi,Shi),A)
    square=add(q(8),h)
    assert strict(square,Shi)
    out={"area":show(A),"uniform_area":show(product(square,square)),
         "equal_area_square_bracket":[show(Slo),show(Shi)]}
    out["unequal"]=legal(W,H,mul(W,1,2),mul(H,1,2),(4,4,4,4),65)
    out["uniform"]=legal(square,square,mul(square,1,2),mul(square,1,2),(4,4,4,4),65)
    out["square_uprights"]=legal(Slo,Slo,None,None,None,64)
    X,Y=q(428,100),q(426,100)
    out["square_held"]=legal(Slo,Slo,X,Y,(4,4,3,3),57)
    # Use one pitch-1 family with p in (.525,.526), every non-endpoint generic;
    # all chord-component intervals for the equal-area square are bracketed.
    charges=[]
    for i in range(8):
        if i==0:
            assert strict(sub(X,q(526,1000)),R)
            charges.append([8])
            continue
        charges.append([])
        for top in (False,True):
            bound=abs(4-i)
            for S in (Slo,Shi):
                for p in (q(525,1000),q(526,1000)):
                    x=add(p,q(i));z=mag(sub(x,X))
                    assert strict(R,z)
                    length=sub(sub(S,Y) if top else Y,sub(R,z))
                    assert strict(length,q(bound)) and strict(q(bound+1),length)
            charges[-1].append(bound)
    assert sum(map(sum,charges))==32
    out['held_upright_slots']=charges
    g=mul(h,4,3)
    W,H=add(q(7),g),add(q(8),g)
    out["crop78"]=legal(W,H,R,mul(H,1,2),(3,3,4,4),57)
    g=mul(h,3,2);W=add(q(7),g)
    out["crop77"]=legal(W,W,R,R,(2,3,3,4),50)
    # Infimum over b∈(4h-2,1) of (7+2h-b/2)(8+b) is at an endpoint.
    end0=mul(add(q(6),mul(h,4)),8);end1=mul(add(q(13,2),mul(h,2)),9)
    assert strict(end1,end0) and strict(end0,q(65137,1000))
    assert F(65137,1000)>F(53*60,49)
    out["crop78_area_infimum"]=show(end0)
    out["old_50_plus_band_area"]=str(F(53*60,49))
    if len(sys.argv)>1:
        f=Path(sys.argv[1]).read_bytes()
        assert sha256(f).hexdigest()=='241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72'
        L={int(n):s for n,s in (row.split(',') for row in f.decode().splitlines()[1:])}
        out['scalar']={n:L[n] for n in (50,57,65)}
    return out
if __name__=='__main__':print(json.dumps(main(),indent=2))
