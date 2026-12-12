"""Exact Z + Z/sqrt(2) sign arithmetic; no pose inputs."""
from itertools import product,combinations
import json
if not __debug__:
    raise RuntimeError("Enable assertions")
def add(x,y): return x[0]+y[0],x[1]+y[1]
def sub(x,y): return x[0]-y[0],x[1]-y[1]
def pos(x):
    a,b=x
    if a<0: return -pos((-a,-b))
    if b<0: return 1 if 2*a*a>b*b else -1
    return int(a>0 or b>0)
def mag(x): return x if pos(x)>=0 else (-x[0],-x[1])

W=(38,10)                      # doubled coordinates
upright=((1,0),(2,0))          # x support, x+y support
diamond=((0,2),(0,2))
def place(o,i,s):
    t=(2*i+1,0)
    return add((2*o,0),sub((10,10),t) if s else t)
tiles={}
for o in [0,7,14]:
    for i,j,e,f in product(range(4),range(4),range(2),range(2)):
        if i+j<4:
            tiles[('bank',o,e,f,i,j)]=(place(o,i,e),place(o,j,f),upright)
    for i,j in product(range(-2,3),repeat=2):
        tiles[('core',o,i,j)]=((2*o+5,5+2*(i-j)),(2*o+5,5+2*(i+j)),diamond)
for i in range(14):
    for j in range(14 if i<7 else 7):
        x,y=(2*i+1,0),sub(W,(2*j+1,0))
        tiles[('wing',0,i,j)]=(x,y,upright)
        tiles[('wing',1,i,j)]=(y,x,upright)
assert len(tiles)==489
for x,y,(a,_) in tiles.values():
    assert min(pos(sub(t,a)) for t in (x,y,sub(W,x),sub(W,y)))>=0

def sat(p,q):
    (x,y,(a,b)),(X,Y,(A,B))=tiles[p],tiles[q]
    u,v=sub(x,X),sub(y,Y)
    l,m=add(a,A),add(b,B)
    return max(pos(sub(mag(d),s)) for d,s in
               ((u,l),(v,l),(add(u,v),m),(sub(u,v),m)))

edges=set()
match=[]
for o in [0,7]:
    for i,j in product(range(2),repeat=2):
        a=('bank',o,1,1,i,j)
        for k,l in product(range(2),repeat=2):
            b=('bank',o+7,0,0,k,l)
            if i+k<=1 and j+l<=1: edges.add((a,b))
            if i+k==1 and j+l==1: match.append((a,b))
assert len(edges)==18 and set(match)<=edges
assert len(match)==8 and len({label for e in match for label in e})==16
drop={a for a,b in match}
bad=set()
physical=contacts=0
for a,b in combinations(tiles,2):
    g=sat(a,b)
    if g<0: bad.add((a,b))
    if a not in drop and b not in drop:
        assert g>=0
        physical+=1
        contacts+=int(g==0)
assert bad==edges and physical==481*480//2
print(json.dumps(dict(width="19+5/sqrt(2)",nominal=489,
                 rooms=3*65,wings=2*147,conflict_edges=len(edges),
                 disjoint_matching=match,drop_first_endpoint_of_each=True,
                 hard_inventory=481,pairs=physical,contacts=contacts,
                 retained_wall_checks=4*481),indent=2,sort_keys=True))
