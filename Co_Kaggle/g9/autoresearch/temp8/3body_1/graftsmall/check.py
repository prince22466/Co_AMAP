"""Small synthetic enumeration: unequal rectangles and their short-square controls."""
from itertools import product, combinations
from functools import lru_cache
import json

S = 8_000_000
dl, du = 707106*8,707107*8
assert 2*dl**2 < S**2 < 2*du**2


def chamber(k,h):
    W,H=k*S+86*S//100,h*S+(86 if h==k else 98)*S//100
    cells={m:[(i,j) for i in range(1,k+1) for j in range(1,h+1) if i+j<=m]
           for m in range(k+h+1)}
    # Number each corner counterclockwise from SW.
    def bounds(z,i,j):
        x=(i-1)*S if z in (0,3) else W-i*S
        y=(j-1)*S if z in (0,1) else H-j*S
        return x,x+S,y,y+S
    def conflict(A,B):
        x,X,y,Y=A
        u,U,v,V=B
        return min(X,U)>max(x,u) and min(Y,V)>max(y,v)
    @lru_cache(None)
    def exchange(q):
        wings=[[(z,i,j) for i,j in cells[q[z]]] for z in range(4)]
        left,right=wings[0]+wings[2],wings[1]+wings[3]
        box={p:bounds(*p) for p in left+right}
        links={p:[r for r in right if conflict(box[p],box[r])] for p in left}
        match={}
        def add(p,seen):
            for r in links[p]:
                if r in seen: continue
                seen.add(r)
                if r not in match or add(match[r],seen):
                    match[r]=p
                    return True
            return False
        for p in left:
            add(p,set())
        L=set(left)-set(match.values())
        R=set()
        todo=list(L)
        while todo:
            p=todo.pop()
            for r in links[p]:
                if r in R: continue
                R.add(r)
                assert r in match
                if match[r] not in L:
                    L.add(match[r])
                    todo.append(match[r])
        keep=sorted(L | (set(right)-R))
        assert len(keep)+len(match)==len(left)+len(right)
        assert all(not conflict(box[p],box[r]) for p,r in combinations(keep,2))
        return keep,len(match)
    def anchor(a,b,q,d):
        f,g,r,l=q
        t=(a+b)*d//2
        A,B=f*S+a*d,W+H-r*S-a*d
        D,E=g*S-W+b*d,H-l*S-b*d
        x=max(t,A-(H-t),t-E,(A-E)//2)
        X=min(W-t,B-t,(H-t)-D,(B-D)//2)
        if x>X or A>B or D>E:return None
        y=max(t,A-x,x+D)
        assert y<=min(H-t,B-x,x+E)
        return x,y
    def verify(plan):
        a,b,(x,y),keep=plan['a'],plan['b'],plan['xy'],plan['keep']
        # A d-upper bound on the 45-degree panel's four wall halfwidths.
        assert 2*min(x,W-x,y,H-y)>=(a+b)*du
        boxes=[bounds(*p) for p in keep]
        for X,U,Y,V in boxes:
            assert 0<=X<U<=W and 0<=Y<V<=H
            assert (U+V<=x+y-a*du or X+Y>=x+y+a*du or
                    V-X<=y-x-b*du or Y-U>=y-x+b*du)
        assert all(not conflict(p,r) for p,r in combinations(boxes,2))
        assert a*b+len(keep)==plan['count']
    labels=possible=uncertain=0
    best=dict(count=0);control=dict(count=0)
    for a in range(1,9):
        for b in range(1,10-a):
            if (a+b)*dl>H:continue
            def opp(d):
                M=(W+H-2*d*dl)//S
                return [(i,j) for i in cells for j in cells if i!=1 and j!=1 and i+j<=M]
            for (f,r),(g,l) in product(opp(a),opp(b)):
                labels+=1
                q=f,g,r,l
                if anchor(a,b,q,dl) is None:continue
                possible+=1
                xy=anchor(a,b,q,du)
                if xy is None:
                    uncertain+=1
                    continue
                keep,cost=exchange(q)
                total=a*b+len(keep)
                z=dict(a=a,b=b,q=q,xy=xy,keep=keep,cost=cost,count=total)
                if not cost and total>control['count']:control=z
                if total>best['count']:best=z
    verify(best);verify(control)
    return dict(k=k,h=h,grid=k*h,labels=labels,possible=possible,uncertain=uncertain,
                best=best,control=control)

data=[chamber(k,h) for k in range(2,8) for h in range(2,k+1)]
sq={p['k']:p['best']['count'] for p in data if p['k']==p['h']}
for p in data:
    k,h=p['k'],p['h']
    p['square_frame']=sq[h]+(k-h)*h
    p['benchmark']=max(p['grid'],p['control']['count'],p['square_frame'])
    p['difference']=p['best']['count']-p['benchmark']
print(json.dumps(data,separators=(',',':')))
