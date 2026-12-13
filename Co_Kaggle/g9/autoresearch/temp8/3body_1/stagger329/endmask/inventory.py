"""Directed donor inventory preflight. No external poses or candidate generation."""
from fractions import Fraction as F
from collections import defaultdict
from pathlib import Path
from itertools import combinations
from math import factorial, sqrt
from subprocess import run, PIPE
import csv, io, json, hashlib, sys, resource, time, tempfile
D=2**23; G=D//256
lo=((4,3,7),(8,6,10))
hi=((257,),(258,),(260,259,290),(292,291,293))
lower=sum(lo,());upper=sum(hi,())
def cpu():
    c=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time()+c.ru_utime+c.ru_stime
def limit():
    z=max(1,int(89-cpu()))
    resource.setrlimit(resource.RLIMIT_CPU,(z,z))
resource.setrlimit(resource.RLIMIT_CPU,(88,89))
def digest(b):
    return hashlib.sha256(b).hexdigest()
raw=Path(sys.argv[1]).read_bytes()
assert digest(raw)=='ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616'
it=iter(io.BytesIO(raw))
group=next(it)+b''.join(line for line in it if line.split(b',',2)[1]==b'328')
assert digest(group)=='bae9cf5e0356fd76d78edd5d7da6d81542380d3ea747ddd7bd032c685ab4baac'
del raw,it
rows=list(csv.DictReader(io.StringIO(group.decode())))
assert [int(r['square_id']) for r in rows]==list(range(328))
centers=[(F(r['x']),F(r['y'])) for r in rows]
W=F('18.60953546485')
for drop in (lower,upper):
    for axis in (0,1):
        coords=[p[axis] for i,p in enumerate(centers) if i not in drop]
        assert max(coords)+1-W>=F('.489')
        assert min(coords)-1+W<=F('18.111')
assert 8**81*4*D<factorial(81)
def trig(x):
    assert abs(x)<=8
    # Degree 80 Taylor in common exact denominator.
    p,q=x.numerator,x.denominator
    den=q**80*factorial(80)
    C=T=0
    for i in range(81):
        a=(-1)**(i//2)*p**i*q**(80-i)*(factorial(80)//factorial(i))
        if i%2:T+=a
        else:C+=a
    return (round(F(C*D,den)),round(F(T*D,den)))
P=[tuple(round(t*D) for t in p) for p in centers]
U=[trig(F(r['angle'])) for r in rows]
payload=''.join(' '.join(map(str,(*p,*u,5 if i in lower else 3 if i in upper else 7)))+'\n'
                 for i,(p,u) in enumerate(zip(P,U)))
print('pins and wall controls passed',file=sys.stderr)
with tempfile.TemporaryDirectory() as d:
    name=d+'/cap'
    run(['g++','-std=c++17','-O3','mask.cpp','-o',name],preexec_fn=limit,check=True)
    mask=run([name],input=payload.encode(),stdout=PIPE,preexec_fn=limit,check=True).stdout
print('mask hash',digest(mask),file=sys.stderr)
def turn(p,q,r):
    return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])
def chain(arr):
    out=[]
    for p in arr:
        while len(out)>1 and turn(out[-2],out[-1],p)<=0:out.pop()
        out.append(p)
    return out
def span(arr):
    if not arr:return 0
    # Center indices are already lexicographically sorted.
    hull=chain(arr)+chain(reversed(arr))
    return max((abs(x-X)+1)**2+(abs(y-Y)+1)**2 for (x,y),(X,Y) in combinations(hull,2))
A={2:[],4:[]}
for line in mask.splitlines():
    k,i,j=map(int,line.split())
    A[k].append((i,j))
out={'donor':digest(group),'mesh':256,'mask_sha':digest(mask),'common':0}
for b,cols,base in [(2,lo,3),(4,hi,257)]:
    cells=A[b]
    assert cells==sorted(cells)
    S=set(cells)
    for i in sum(cols,()):
        assert tuple(int(t*256) for t in centers[i]) in S
    ux,uy=U[base]
    def u(p):return p[0]*ux+p[1]*uy
    def v(p):return p[1]*ux-p[0]*uy
    def mid(x,y):return (x*G+G//2,y*G+G//2)
    limits=[max(u(P[i]) for i in f)+min(u(P[i]) for i in g) for f,g in zip(cols,cols[1:])]
    rows=[]
    for j,f in enumerate(cols):
        C=[p for p in cells if sum(2*u(mid(*p))>=t for t in limits)==j]
        V=[v(mid(*p)) for p in C]
        l,r=min(V),max(V)
        chunks=[[] for i in f]
        for p,t in zip(C,V):chunks[min(len(f)-1,(t-l)*len(f)//(r-l+1))].append(p)
        spans=[span(c) for c in chunks]
        rows.append(dict(anchor_ids=f,sizes=list(map(len,chunks)),d2=spans,diameters=[sqrt(i)/256 for i in spans]))
    assert sum(sum(row['sizes']) for row in rows)==len(cells)
    failed=sum(i>=256**2 for row in rows for i in row['d2'])
    out['lower' if b==2 else 'upper']=dict(restored=len(sum(cols,())),unresolved_cells=len(cells),rows=rows,
                      large_parts=failed,upper_if_met=len(sum(cols,())) if not failed else None)
print(json.dumps(out,indent=2))
assert cpu()<90
print('CPU including compiler and parent',cpu(),file=sys.stderr)
