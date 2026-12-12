"""One exact finite synthetic n158 family: simultaneous ragged prefix cuts."""
from bisect import bisect_left, bisect_right
from collections import Counter, deque
from fractions import Fraction as F
import json
import time

if not __debug__:
    raise RuntimeError("Enable assertions")
start = time.process_time()
N = 200*61**2
D = 660*N
W = 1297*D//100
C,S = 60*D//61,11*D//61
G = C+S
b = (W-G)//2
vmax = b*71//61
assert 100*W == 1297*D and W%4 == 0
assert 61*C == 60*D and 61*S == 11*D and 2*b+G == W
assert 61*vmax == 71*b and vmax%660 == 0
INF = 10000

def phases():
    P = {0}
    assert D%3721 == 0
    for j in range(13):
        for sign in (-1, 1):
            t = sign*(vmax - j*660*(D//3721)) % D
            assert t%660 == 0
            P.add(t)
    return sorted(P)

def fan(t):
    A = []
    for r in range(-8,9):
        v = t+r*D
        if abs(v)>vmax:
            continue
        x = max(-b, (-60*b-61*v)//11)
        y = max(-b, (61*v-11*b)//60)
        assert 60*y-11*x == 61*v and min(x,y) == -b
        j = 0
        while x<=b and y<=b:
            A.append((x,y,r,j))
            x,y,j = x+C,y+S,j+1
        assert j == min(1+2*b//C,1+((vmax-abs(v))//(660*(D//3721))))
    assert t-9*D < -vmax and t+9*D > vmax
    for i,(x,y,_,_) in enumerate(A):
        assert max(abs(x),abs(y)) <= b
        for X,Y,_,_ in A[:i]:
            dx,dy = X-x,Y-y
            assert max(abs(60*dx+11*dy),abs(60*dy-11*dx)) >= 61*D
    return A

def control(A,B):
    L = sorted(x+G//2 for x,_,_,_ in A)
    R = sorted(x-G//2 for x,_,_,_ in B)
    # Raising the cut between consecutive A endpoints cannot help.
    return max((bisect_right(L,z)+len(R)-bisect_left(R,z),-abs(z),z)
               for z in [-W//4]+[x for x in L if -W//4<=x<=W//4])

def collisions(A,B):
    # All four physical separating axes; signed integer endpoints.
    out = []
    threshold = 4260*D//61
    assert 61*threshold == 4260*D
    for i,(x,y,_,_) in enumerate(A):
        for j,(X,Y,_,_) in enumerate(B):
            dx = abs(x-X)
            if dx >= G:
                continue
            dy = abs(y-Y)
            if 60*dx+11*dy < threshold and 60*dy+11*dx < threshold:
                out.append((i,j))
    return out

def solve(A,B,conflicts):
    n,m = len(A),len(B)
    src, dst = n+m,n+m+1
    assert src < INF
    graph = [[] for _ in range(dst+1)]
    original = []

    def add(i,j,c):
        f = [j,c,None]
        r = [i,0,f]
        f[2] = r
        graph[i].append(f)
        graph[j].append(r)
        original.append((i,j,c,f,r))

    for i,(x,y,row,index) in enumerate(A):
        add(src,i,INF if x+G//2<=-W//4 else 1)
        if index:
            add(i,i-1,INF)
    for j,(x,y,row,index) in enumerate(B):
        add(n+j,dst,INF if x-G//2>=W//4 else 1)
        if index:
            add(n+j-1,n+j,INF)
    for i,j in conflicts:
        add(i,n+j,INF)

    def push(i,cap):
        if i==dst:
            return cap
        while ptr[i] < len(graph[i]):
            e = graph[i][ptr[i]]
            if e[1] and level[e[0]] == level[i]+1:
                f = push(e[0],min(cap,e[1]))
                if f:
                    e[1] -= f
                    e[2][1] += f
                    return f
            ptr[i] += 1
        return 0

    flow = 0
    while True:
        level = [-1]*len(graph)
        level[src] = 0
        q = deque([src])
        while q:
            i = q.popleft()
            for j,c,_ in graph[i]:
                if c and level[j] == -1:
                    level[j] = level[i]+1
                    q.append(j)
        if level[dst] == -1:
            break
        ptr = [0]*len(graph)
        while True:
            f = push(src,INF)
            if not f:
                break
            flow += f
    # Certify dual flow and cut agree, not just solver-reported objective.
    net = [0]*len(graph)
    cut = 0
    for i,j,c,f,r in original:
        z = r[1]
        assert 0 <= z <= c and f[1]+z == c
        net[i] -= z
        net[j] += z
        if level[i]>=0>level[j]:
            cut += c
        f[2] = r[2] = None
    assert net == [0]*src+[-flow,flow] and cut == flow < INF
    keepA = [level[i]>=0 for i in range(n)]
    keepB = [level[n+j]<0 for j in range(m)]
    assert sum(keepA)+sum(keepB) == n+m-cut
    return keepA,keepB,cut

def verify(A,B,KA,KB,conflicts):
    for group,mask,sign in ((A,KA,1),(B,KB,-1)):
        for i,(x,y,r,j) in enumerate(group):
            assert not (sign*x+G//2<=-W//4) or mask[i]
            assert not j or not mask[i] or mask[i-1]
    assert all(not KA[i] or not KB[j] for i,j in conflicts)

def summary(A,B,KA,KB):
    retained = []
    for group,mask,sign in ((A,KA,1),(B,KB,-1)):
        retained.extend((x,y,sign) for (x,y,_,_),m in zip(group,mask) if m)
    min_gap = None
    for i,(x,y,s) in enumerate(retained):
        assert max(abs(x),abs(y)) <= b
        for X,Y,t in retained[:i]:
            u,v = X-x,Y-y
            pr = max(abs(60*u+11*h*v) for h in (s,t))
            qr = max(abs(60*v-11*h*u) for h in (s,t))
            gap = 61*max(pr,qr)-(3721 if s==t else 4260)*D
            assert gap >= 0
            min_gap = gap if min_gap is None else min(min_gap,gap)
    def row_counts(group,mask):
        return dict(sorted(Counter(r for (_,_,r,_),m in zip(group,mask) if m).items()))
    endA = max(x+G//2 for (x,_,_,_),m in zip(A,KA) if m)
    endB = min(x-G//2 for (x,_,_,_),m in zip(B,KB) if m)
    return dict(count=len(retained),counts=[sum(KA),sum(KB)],
                a=row_counts(A,KA),b=row_counts(B,KB),
                horizontal_overlap=str(F(endA-endB,D)),min_gap=str(F(min_gap,3721*D)),
                pairs_checked=len(retained)*(len(retained)-1)//2)

def run():
    P = phases()
    L = {t:fan(t) for t in P}
    R = {t:[(-x,y,r,j) for x,y,r,j in A] for t,A in L.items()}
    out,best = [],None
    for a,A in L.items():
        for b,B in R.items():
            if time.process_time()-start > 58:
                raise TimeoutError("CPU cap; no full-library claim")
            ns,_,z = control(A,B)
            C0 = [x+G//2 <= z for x,_,_,_ in A]
            C1 = [x-G//2 >= z for x,_,_,_ in B]
            E = collisions(A,B)
            verify(A,B,C0,C1,E)
            assert ns == sum(C0)+sum(C1)
            K0,K1,cut = solve(A,B,E)
            verify(A,B,K0,K1,E)
            nr = sum(K0)+sum(K1)
            assert nr >= ns
            out.append([a//660,b//660,ns,nr,len(E),cut])
            if best is None or (nr,nr-ns)>best[0]:
                best = (nr,nr-ns),dict(phase=[a//660,b//660],
                    held=summary(A,B,C0,C1),cut_x=str(F(z,D)),
                    ragged=summary(A,B,K0,K1),conflicts=len(E),cut=cut)
    return dict(width='12.970',target=158,phase_denominator=N,
                fans=[[t//660,len(L[t])] for t in P],pairs=len(out),
                held_best=max(i[2] for i in out),ragged_best=max(i[3] for i in out),
                gain_histogram=dict(sorted(Counter(i[3]-i[2] for i in out).items())),
                best=best[1],matrix=out)

print(json.dumps(run(),separators=(',',':'),sort_keys=True))
