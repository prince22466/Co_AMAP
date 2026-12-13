"""Static exact checks for saturated repairs in the 8×8 upright-label host."""
from fractions import Fraction as F
from itertools import combinations, permutations
from collections import Counter
import json,sys
from pathlib import Path
from hashlib import sha256

h=F(77,100)
half=F(1,2)
W=8+h
# At h=4/5 the open-incircle contradiction becomes a possible tangency.
assert (F(4,5)-half)**2+(F(4,5)/2)**2==half**2
assert 1-F(4,5)**2==F(3,5)**2 and F(3,5)>F(4,5)/2
assert 2*h*h>1 and 2*(1-h)**2<1

def phases(p):
    # p maps a row pair to a column pair.
    return {(i,j):(int(i>2*p[j//2]),int(j>2*p.index(i//2)))
            for i in range(8)for j in range(8)}

def cross(v,w):return v[0]*w[1]-v[1]*w[0]

def degree(p):
    lab=phases(p)
    assert all(lab[0,t][0]==lab[t,0][1]==0 and lab[7,t][0]==lab[t,7][1]==1 for t in range(8))
    # Twice oriented area by determinant; compare local cells to the boundary.
    border=[(i,0)for i in range(7)]+[(7,j)for j in range(7)]+[(i,7)for i in range(7,0,-1)]+[(0,j)for j in range(7,0,-1)]
    assert sum(cross(lab[a],lab[b]) for a,b in zip(border,border[1:]+border[:1]))==2
    tally=Counter()
    bad=[]
    for i in range(7):
        for j in range(7):
            sw,se,ne,nw=pts=[(i,j),(i+1,j),(i+1,j+1),(i,j+1)]
            area2=sum(cross(lab[u],lab[v])for u,v in zip(pts,pts[1:]+pts[:1]))
            assert area2 in (-2,0,2)
            if i%2==0 and j%2==0:
                assert area2==2*int(p[j//2]==i//2)
            elif (i+j)%2:assert area2==0
            tally[area2//2]+=1
            if area2<0:
                assert i%2==j%2==1
                if lab[sw]==(1,1):
                    assert lab[ne]==(0,0)
                    bad.append([sw,ne])
                else:
                    assert lab[nw]==(1,0) and lab[se]==(0,1)
                    bad.append([nw,se])
    assert tally[1]-tally[-1]==1 and tally[-1]==len(bad)>=3
    return bad

def dot(a,b):return a[0]*b[0]+a[1]*b[1]
def radius(U,n):return half*sum(abs(dot(u,n)) for u in U)

def audit(lab,sites):
    tiles={}
    def put(k,x,y,c=F(1),s=F(0)):
        assert c*c+s*s==1 and k not in tiles
        tiles[k]=(x,y),((c,s),(-s,c))
    for (i,j),(a,b) in lab.items():put((i,j),i+half+a*h,j+half+b*h)
    for t,(i,j) in enumerate(sites):
        c,s=[(F(4,5),F(3,5)),(F(12,13),F(-5,13))][t%2]
        assert h*(c+abs(s))>1
        put(('insert',t),i+1+h/2,j+1+h/2,c,s)
    assert len(tiles)==len({x for x,U in tiles.values()})==64+len(sites)
    walls=[]
    for x,U in tiles.values():
        for j,n in enumerate([(1,0),(0,1)]):
            walls.extend([x[j]-radius(U,n), W-x[j]-radius(U,n)])
    assert min(walls)>=0 and len(walls)==len(tiles)*4
    bad=[]
    gaps=[]
    for a,b in combinations(tiles,2):
        x,U=tiles[a];y,V=tiles[b]
        dif=x[0]-y[0],x[1]-y[1]
        g=max(abs(dot(dif,n))-radius(U,n)-radius(V,n)for n in U+V)
        assert isinstance(g,F)
        gaps.append(g)
        if g<0:
            assert g==-h
            bad.append([a,b])
    return {"count":len(tiles),"walls":len(walls),"wall_min":str(min(walls)),
            "pairs":len(gaps),"pair_min":str(min(gaps)),"overlap_pairs":bad}

def main():
    lab={}
    for i in range(8):
        for j in range(8):
            own=[a for a in (0,3,6) if a<=min(i,j)<=max(i,j)<=a+1]
            lab[i,j]=(i-own[0],j-own[0]) if own else (int(i>=j),int(i<j))
    good=audit(lab,[(a,a)for a in (0,3,6)])
    assert not good["overlap_pairs"] and good["pairs"]==2211
    dist=Counter()
    for p in permutations(range(4)):
        conflicts=degree(p)
        dist[len(conflicts)]+=1
    p=(1,3,0,2)
    assert all(abs(p[i]-p[i+1])>1 for i in range(3))
    false=audit(phases(p),[(2*p[j],2*j)for j in range(4)])
    assert sorted(false["overlap_pairs"])==sorted(degree(p)) and false["pairs"]==2278
    out=dict(width=str(W),control=good,permutations=24,forced_conflict_histogram=dict(sorted(dist.items())),
             no_direct_neighbors_2413=false)
    if len(sys.argv)>1:
        f=Path(sys.argv[1]).read_bytes()
        assert sha256(f).hexdigest()=='241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72'
        L={int(n):s for n,s in (row.split(',') for row in f.decode().splitlines()[1:])}
        out['scalar']={n:L[n] for n in (67,68)}
    return out
if __name__=='__main__':print(json.dumps(main(),indent=2))
