"""One exact generated control and a flank-pairing check. No pose inputs."""
from itertools import product,combinations
import json
if not __debug__: raise RuntimeError('Enable assertions')

# Twice world coordinate times 1000 = a+b/sqrt(2).
def add(x,y): return x[0]+y[0],x[1]+y[1]
def sub(x,y): return x[0]-y[0],x[1]-y[1]
def sign(x):
    a,b=x
    if a<0: return -sign((-a,-b))
    if b<0: return 1 if 2*a*a>b*b else -1
    return int(a>0 or b>0)
def mag(x): return x if sign(x)>=0 else (-x[0],-x[1])
def sat(p,q):
    (x,y,(a,b)),(X,Y,(A,B))=p,q
    u,v=sub(x,X),sub(y,Y)
    l,m=add(a,A),add(b,B)
    return max(sign(sub(mag(d),s)) for d,s in
               ((u,l),(v,l),(add(u,v),m),(sub(u,v),m)))

W=(33084,0)
def place(i,e):
    return (33084*e+(1-2*e)*(2000*i+1000),0)
def flat(e,f,i,j):
    return place(i,e),place(j,f),((1000,0),(2000,0))
T=[]
for e,f,r in [(0,0,4),(1,1,3),(0,1,12),(1,0,12)]:
    T.extend(flat(e,f,i,j) for i,j in product(range(r),repeat=2) if i+j<r)
for i,j in product(range(-8,9),range(-2,3)):
    T.append(((17042,2000*(i-j)),(17042,2000*(i+j)),((0,2000),(0,2000))))
assert len(T)==257
for x,y,(a,_) in T:
    assert min(sign(sub(z,a)) for z in (x,y,sub(W,x),sub(W,y)))>=0
n=0
for p,q in combinations(T,2):
    assert sat(p,q)>=0
    n+=1
# Each excluded extreme really collides with SW T4.
assert sat(flat(0,1,0,12),flat(0,0,0,3))<0
assert sat(flat(1,0,12,0),flat(0,0,3,0))<0
pairs=[(2*j,2*j-1) for j in range(-5,7)]
assert [b for a,b in pairs]==list(range(-11,12,2))
# Exact signs below use the same pair representation, no rescaling.
assert sign((5000,-6542))>0                       # outer v cap
assert sign((5010,-7084))>0                       # H<5.010
assert sign((17031,-24084))>0                     # L<17.031
assert sign((-201,1000))>0                        # .031+17*.010<d
print(json.dumps(dict(width='16.542',count=len(T),pairs=n,walls=4*len(T),
                      pairing_in_units_d=pairs,scope_upper=257),
                 sort_keys=True,indent=2))
