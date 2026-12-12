"""Generate three symbolic whole-box endpoints; exact SAT on Z[1/sqrt(2)]."""
from itertools import combinations
import json
from pathlib import Path
import hashlib
import csv
import sys
from decimal import Decimal as D, localcontext

if not __debug__:
    raise RuntimeError("Enable assertions")
M = 25*901
# A pair (a,b) means a+b*d, d=1/sqrt(2), up to a known integer scale.
def add(x,y):
    return x[0]+y[0],x[1]+y[1]
def mul(k,x):
    return x[0]*k,x[1]*k
def sub(x,y):
    return x[0]-y[0],x[1]-y[1]
def sign(x):
    a,b=x
    if a<0: return -sign((-a,-b))
    if b<0: return 1 if 2*a*a>b*b else -1
    return int(bool(a or b))
def mag(x):
    return x if sign(x)>=0 else mul(-1,x)
def dot(a,b):
    # exactly 2*dot(a,b)
    (p,q),(r,s)=a
    (x,y),(z,t)=b
    return 2*p*x+q*y+2*r*z+s*t, 2*(p*y+q*x+r*t+s*z)
def basis(axis):
    x,y=axis
    return axis,(mul(-1,y),x)

# All center positions multiplied by 2, basis vectors by M.
flat=((M,0),(0,0))
diag=((0,M),(0,M))
small=((899*25,0),(60*25,0))
middle=((24*901,0),(7*901,0))
for axis in [flat,diag,small,middle]:
    assert dot(axis,axis)==(2*M*M,0)

a=(-1,2)   # 2*(d-1/2)
b=(-7,10)  # 2*(5d-7/2)
h=sub(a,mul(2,b))
assert sign(sub(mul(25,h),(6,0)))>0
assert sign(sub(mul(901,b),(58,0)))>0

def world(arm):
    w={}
    for axis in ['u','v']:
        for e in [-1,1]:
            for i in range(8):
                for j in range(8-i):
                    x=mul(e,(11,2*(8-i-j)))
                    y=(0,2*(j-i))
                    w[(axis,e,i,j)]=((x,y) if axis=='u' else (y,x),diag)
    for i in range(-5,6):
        for j in range(-5,6):
            ei=(i>0)-(i<0)
            ej=(j>0)-(j<0)
            x,y=(2*i,0),(2*j,0)
            r=flat
            if arm=='center':
                if j==0: x=add(x,mul(ei,a))
                if i==0: y=add(y,mul(ej,a))
                if i==j==0: r=diag
            if arm in ('triple','attempt'):
                if j==0:
                    shift=h if abs(i)<3 else add(h,b) if abs(i)==3 else a
                    x=add(x,mul(ei,shift))
                    if i==0: r=middle
                    if arm=='attempt' and abs(i)==3: r=small
                if i==0: y=add(y,mul(ej,h))
                if abs(i)==3: y=add(y,mul(ej,b))
            w[('p',i,j)]=((x,y),r)
    assert len(w)==265
    return w

def support(n,v):
    return add(mag(dot(n,v)),mag(dot(n,basis(v)[1])))
def axes(X,Y):
    (x,r),(y,s)=X,Y
    delta=sub(x[0],y[0]),sub(x[1],y[1])
    # Each returned signed clearance is multiplied by 4*M^2.
    for t,v in [(r,s),(s,r)]:
        for normal in basis(t):
            gap=sub(mul(M,mag(dot(normal,delta))),add((2*M*M,0),support(normal,v)))
            yield sign(gap)

def audit(w):
    bad=[]
    contacts=set()
    walls=set()
    for label,((x,y),r) in w.items():
        for e in [-1,1]:
            for f in [-1,1]:
                v=add(mul(e,x),mul(f,y))
                # max(c,s)=c for all orientations in this sample.
                gap=sub(mul(M,sub((11,18),v)),mul(2,r[0]))
                assert sign(gap)>=0
                if not sign(gap): walls.add((label,e,f))
    pairs=0
    for i,j in combinations(w,2):
        pairs+=1
        g=max(axes(w[i],w[j]))
        if g<0: bad.append((i,j))
        if g==0: contacts.add((i,j))
    assert pairs==34980
    return contacts,walls,bad

def panel(a,u,v):
    return ('p',u,v) if a=='u' else ('p',v,u)
def name(pair):
    return '/'.join('_'.join(map(str,label)) for label in pair)

def paths(w,c):
    alive=[]
    for a in ('u','v'):
        coord=int(a=='v')
        for q,j in zip([-5,-4,-2,-1,1,2,4,5],range(8)):
            line=[panel(a,u,q) for u in range(-5,6)]
            terminals=[((a,e,7-j,j),panel(a,5*e,q)) for e in [-1,1]]
            if not all(edge in c for edge in terminals): continue
            if not all((i,k) in c for i,k in zip(line,line[1:])): continue
            if not all(w[i][1]==flat and w[i][0][coord]==(2*u,0)
                       for i,u in zip(line,range(-5,6))): continue
            alive.append(f'{a}{q:+d}')
    return alive
def report():
    seeds={}
    for arm in ('held','center','triple'):
        w=world(arm)
        c,z,bad=audit(w)
        assert not bad,bad
        if arm=='held': old=c; wall=z; fixed=w
        assert wall==z
        f={p for p in c if p[0][0]!='p' and p[1][0]=='p'}
        f0={p for p in old if p[0][0]!='p' and p[1][0]=='p'}
        live=paths(w,c)
        assert len(live)==16
        seeds[arm]=dict(changed=sum(v!=fixed[k] for k,v in w.items()),
              contacts=len(c),wall_contacts=len(z),old_contacts_lost=len(old-c),
              new_contacts=len(c-old),teeth=len(f),added_teeth=sorted(map(name,f-f0)),
              lost_teeth=sorted(map(name,f0-f)),intact_paths=live)
    _,_,bad=audit(world('attempt'))
    assert bad
    seeds['rejected']=sorted(map(name,bad))
    return seeds

seeds=report()
assert seeds["rejected"]==["p_-4_-1/p_-3_0","p_3_0/p_4_1"]
assert [seeds[a]['teeth'] for a in ('held','center','triple')]==[32,40,40]
# For both rejected pairs delta=(4*d-2,1). Both rotated axes give
# projection <1. Ordinary v gives 1; true SAT maximum = -29/901.
assert sub((2,0),add(h,b))==(-4,8)
assert sign(sub(mul(899,(-2,4)),(841,0)))<0
assert sign((-2,4))>0 and sign((-3,4))<0
assert 901+899+60 == 2*930

sha="241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72"
sides={264:"16.772168302260265",265:"16.778174593052039",
       298:"17.778174593052039",333:"18.760014152984475"}
W=D("16.756001")
win=[(264,0),(265,0),(298,1),(333,2)]
if len(sys.argv)>1:
    path=Path(sys.argv[1])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    with path.open() as f:
        vals={int(r["n"]):r["L"] for r in csv.DictReader(f)}
    assert all(D(vals[n])==D(v) for n,v in sides.items())
    winners=[(n,k-16) for k in range(16,32)
               for n in range(k*k+1,min(k*k+9,1000)+1)
               if D(vals[n])>W+(k-16)]
    assert winners==win
with localcontext() as ctx:
    ctx.prec=32
    gain=sum((D(sides[n])-(W+j))/D(n).sqrt() for n,j in win)
print(json.dumps(dict(width="9+11/sqrt(2)",size=265,exact_pairs_per_arm=34980,
        wall_checks_per_arm=1060,results=seeds,failed_pair_sat="-29/901",
        scalar_sha256=sha,scalar_spans=sides,projected_width_only=str(W),
        hypothetical_guarded_gain_only=str(gain)),indent=2,sort_keys=True))
