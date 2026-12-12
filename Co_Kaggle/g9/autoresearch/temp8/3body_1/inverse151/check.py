"""Analytical n151 receipts. Exact coordinates (a+b sqrt(2))/4000; no layout input or search."""
from fractions import Fraction as F
from itertools import combinations
from hashlib import sha256
from pathlib import Path
import sys,json

u=4000
w=51128
D=(0,2000)
def add(a,b):return a[0]+b[0],a[1]+b[1]
def sub(a,b):return a[0]-b[0],a[1]-b[1]
def ge(a,b=(0,0)):
    x,y=sub(a,b)
    if x>=0 and y>=0:return True
    if x<0 and y<0:return False
    return (x*x>=2*y*y) if x>=0 else (x*x<=2*y*y)
def mag(a):return a if ge(a) else (-a[0],-a[1])
def rn(i):return (i,0)
def grid(h):
    p={}
    for tag,n in [('SW',4+h),('NE',4-h),('NW',8),('SE',7)]:
        for i in range(n):
            for j in range(n-i):
                x,y=u*i+2000,u*j+2000
                p[(tag,i,j)]=rn(w-x if tag[1]=='E' else x),rn(w-y if tag[0]=='N' else y),0
    for i in range(11):
        for j in range(6):
            q=w+u*h
            p[('D',i,j)]=((q+2000)//2,1000*(2*i-10-2*j+5)),((q-2000)//2,1000*(2*i-10+2*j-5)),1
    return p

def sep(a,b):
    x,y=mag(sub(a[0],b[0])),mag(sub(a[1],b[1]))
    if a[2]+b[2]==0:return ge(x,rn(u)) or ge(y,rn(u))
    if a[2]+b[2]==2:return ge(add(x,y),(0,4000))
    return ge(x,(2000,2000)) or ge(y,(2000,2000)) or ge(add(x,y),(4000,2000))

def inside(p,box):
    a,b,c,d=box
    x,y,t=p;r=D if t else rn(2000)
    return all(ge(z,r) for z in [sub(x,rn(a)),sub(rn(b),x),sub(y,rn(c)),sub(rn(d),y)])

def audit(p,broken=False):
    bad=[i for i in p if not inside(p[i],(0,w,0,w))]
    coll=[(i,j) for i,j in combinations(p,2) if not sep(p[i],p[j])]
    if broken:
        assert bad==[('D',10,0)] and coll==[(('SW',0,4),('NW',0,7))]
        overrun=sub(add(p[bad[0]][0],D),rn(w))
        assert ge(overrun,rn(1477)) and not ge(overrun,rn(1478))
    else: assert not bad and not coll
    n=len(p);assert len(set(d[:2]for d in p.values()))==n
    return dict(n=n,wall_tests=4*n,pair_tests=n*(n-1)//2,failed_walls_by_unit=bad,overlaps=coll)

def upper():
    # q(m) = m/1000; d = 1/sqrt(2).
    q=lambda x:F(x,1000)
    W=q(12782)
    lo,hi=F(70710678,10**8),F(70710679,10**8)
    assert 2*lo*lo<1<2*hi*hi
    for d in [lo,hi]:
        # West anchor D(0,5).
        assert q(1837)<(W+F(3,2)-15*d)/2<q(1838)
        assert q(4873)<(W+F(1,2)-5*d)/2<q(4874)
        # East D(8,0),D(9,1),D(10,2) and the two intervening peaks.
        R,Y=(W+F(3,2)+11*d)/2,(W+F(1,2)+5*d)/2
        assert q(11030)<R<q(11031) and q(8408)<Y<q(8409)
        assert Y-2*d<q(7490)<q(9330)<Y+2*d
        assert q(11737)<R+d<q(11738)
        assert q(7701)<Y-d<q(7702) and q(9115)<Y+d<q(9116)
        assert 2*d+q(670)*q(374)<q(1674)
    assert q(60)**2+q(470)**2<F(1,4)
    assert q(898)**2+q(409)**2<1
    assert q(440)**2+q(891)**2<1
    assert q(45)**2+q(497)**2<F(1,4)
    assert q(546)**2+q(837)**2<1
    assert q(9285)-2*q(837)<q(7701)
    assert q(7497)+2*q(837)>q(9116)
    assert q(7702)-q(7497)<q(210) and q(9285)-q(9115)<q(210)
    assert q(9285)-q(7497)-2*lo<q(374)
    assert q(9285)-q(837)<q(8408)+q(76) and q(7497)+q(837)>q(8409)-q(76)
    assert q(997)**2+q(76)**2<1 and q(997)>hi+q(600)*q(210)
    assert q(1360)*q(210)<q(800)*lo
    for z in [q(0),q(210)]:
        assert (q(546)-q(600)*z)**2+(q(837)+q(330)*z)**2<1
    return dict(west_capacity=2,east_capacity=2)

def run():
    base=grid(0)
    change=grid(1)
    assert (len(base),len(change))==(150,151)
    out=dict(legal_control=audit(base),arithmetic_only=audit(change,True))
    del change['SW',0,4],change['D',10,0]
    out['trimmed']=audit(change)
    W=(0,8000,12000,23128); E=(w-8000,w,27960,39320)
    live={('SW',0,3):(W,0,400),('NW',0,7):(W,0,-400),
          ('D',9,0):(E,4,0),('D',10,1):(E,4,0)}
    frozen={i:v for i,v in change.items() if i not in live}
    assert len(frozen)==145
    out['retained']=audit(frozen)
    for i,(box,dx,dy) in live.items():
        x,y,t=change[i]
        assert inside(change[i],box)
        change[i]=add(x,rn(dx)),add(y,rn(dy)),t
        assert inside(change[i],box) and (dx or dy)
    assert all(change[i]==p for i,p in frozen.items())
    out['actual_return']=audit(change)
    out['upper']=upper()
    if len(sys.argv)>1:
        f=Path(sys.argv[1]).read_bytes()
        assert sha256(f).hexdigest()=='241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72'
        L={int(n):s for n,s in (row.split(',') for row in f.decode().splitlines()[1:])}
        out['scalar']={n:L[n] for n in (149,150,151,176)}
    return out
if __name__=='__main__':print(json.dumps(run(),indent=2))
