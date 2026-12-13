"""Generated 297, chamber membership, and exact inequalities for 5 per joint."""
from itertools import product, combinations
import json
if not __debug__: raise RuntimeError("Enable assertions")

# All physical dimensions represent (a+b/sqrt(2))/2000.
def add(x,y): return x[0]+y[0],x[1]+y[1]
def sub(x,y): return x[0]-y[0],x[1]-y[1]
def sign(x):
    a,b=x
    if a<0: return -sign((-a,-b))
    if b<0: return 1 if 2*a*a>b*b else -1
    return int(a>0 or b>0)
def mag(x): return x if sign(x)>=0 else (-x[0],-x[1])
W=(35658,0)
C=(17829,0)
X=(3829,0)
Z=(17829,-22000)
one=(1000,0)
diag=(0,2000)

def flat(x,y): return x,y,one,(2000,0)
def seat(i,flip):
    q=(2000*i+1000,0)
    return sub(W,q) if flip else q

parts=[]
for i,j in product(range(-5,6),repeat=2):
    parts.append((add(C,(0,2000*(i-j))),add(C,(0,2000*(i+j))),diag,diag))
assert len(parts)==121
for fx,fy in product((False,True),repeat=2):
    for i,j in product(range(7),repeat=2):
        if i+j<9: parts.append(flat(seat(i,fx),seat(j,fy)))
assert len(parts)==277
for i,f,j in [(7,0,0),(8,0,0),(7,1,0),(7,0,1),(7,1,1)]:
    x,y=seat(i,f),seat(j,0)
    assert sign(sub(add(mag(sub(x,C)),one),X))<=0
    near=sub(mag(sub(x,C)),one)
    if sign(near)<0: near=(0,0)
    assert sign(sub(add(y,one),add(Z,near)))<=0
    for _ in range(4):
        parts.append(flat(x,y))
        x,y=sub(W,y),x
assert len(parts)==297
for x,y,a,_ in parts:
    assert all(sign(sub(q,a))>=0 for q in (x,y,sub(W,x),sub(W,y)))
pairs=touch=0
for (x,y,a,b),(xx,yy,aa,bb) in combinations(parts,2):
    p,q=add(a,aa),add(b,bb)
    u,v=sub(x,xx),sub(y,yy)
    s=max(sign(sub(mag(g),h)) for g,h in
          ((u,p),(v,p),(add(u,v),q),(sub(u,v),q)))
    assert s>=0
    pairs+=1
    touch+=s==0
assert pairs==43956
# Center height and central window. d=1/sqrt(2).
assert sign(sub(Z,(2274,0)))<0 # Z < 1.137
assert sign(sub(add(Z,X),(3274,4000)))<0 # Z+X-sqrt(2) < 1.637
assert 1414**2<2*1000**2<1415**2
assert 2*257**2<500**2 and 2*707**2<1000**2
assert 900**2+380**2<1000**2
# D=1.4645 and minimum quadratic test with lengths scaled by 10000.
assert 15000-14645==355 and 5690-5000==690
assert 14645-5000-14150//2==2570
assert 690**2 < 4*355*1285 and 2*569>1637-500
print(json.dumps(dict(width='17.829',held=277,returned=20,count=len(parts),
  walls=4*len(parts),pairs=pairs,contacts=touch,
  chamber_cap=5,restricted_cap=277+4*5),sort_keys=True,indent=2))
