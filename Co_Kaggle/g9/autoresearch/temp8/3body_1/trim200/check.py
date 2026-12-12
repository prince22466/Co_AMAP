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

W=(18,16)                      # doubled coordinates
upright=((1,0),(2,0))          # x support, x+y support
diamond=((0,2),(0,2))
def place(i,s):
    t=(2*i+1,0)
    return sub(W,t) if s else t
tiles={}
for corner,e,f in [('SW',0,0),('SE',1,0),('NW',0,1),('NE',1,1)]:
    for p,q in product(range(8),repeat=2):
        if p+q<8:
            tiles[corner,p,q]=(place(p,e),place(q,f),upright)
odd=range(-7,8,2)
for i,j in product(odd,repeat=2):
    tiles['C',i,j]=((9,8+i-j),(9,8+i+j),diamond)
assert len(tiles)==208
for x,y,(a,_) in tiles.values():
    assert min(pos(sub(t,a)) for t in (x,y,sub(W,x),sub(W,y)))>=0
def gap(i,j):
    (x,y,(a,b)),(X,Y,(A,B))=tiles[i],tiles[j]
    u,v=sub(x,X),sub(y,Y)
    l,m=add(a,A),add(b,B)
    return max(pos(sub(mag(d),s)) for d,s in
               ((u,l),(v,l),(add(u,v),m),(sub(u,v),m)))

g={frozenset((i,j)):gap(i,j) for i,j in combinations(tiles,2)}
all_tips={pair for pair,value in g.items()
          if value==0 and len({i[0]=='C' for i in pair})==2}
assert len(all_tips)==24
paths=[]
for q,t in enumerate([-7,-5,-1,1,5,7],1):
    p=7-q
    assert pos(sub((1,0),mag((-t,2*(q-p)))))>0
    for axis in ['U','V']:
        if axis=='U':
            line=[('SW',p,q)]+[('C',i,t) for i in odd]+[('NE',q,p)]
        else:
            line=[('SE',p,q)]+[('C',t,i) for i in odd]+[('NW',q,p)]
        assert all(g[frozenset((a,b))]==0 for a,b in zip(line,line[1:]))
        paths.append(line)
must_keep={label for path in paths for label in path}
out=set()
for trims in product(range(3),repeat=4):
    remove=set()
    for r,(a,b,h) in zip(trims,[('SW','SE',1),('NW','NE',1),
                                  ('SW','NW',0),('SE','NE',0)]):
        for corner,n in [(a,r),(b,2-r)]:
            for i in range(n):
                remove.add((corner,7-i,0) if h else (corner,0,7-i))
    keep=set(tiles)-remove
    assert len(keep)==200 and must_keep<=keep
    assert all(g[frozenset((a,b))]>=0 for a,b in combinations(keep,2))
    out.add(frozenset(keep))
assert len(out)==81 and 2*5642**2 < (8*1000)**2
print(json.dumps(dict(width='9+8/sqrt(2)',count=200,subsets=len(out),
                 pairs_per_subset=19900,all_contacts_to_panel=len(all_tips),
                 intact_paths=len(paths),paths_outside_first_two_levels=8,
                 target='14.642',retained_common_normal_pass=False),
                 indent=2,sort_keys=True))
