"""Two formula checks only. z=(a+b*sqrt(2))/6, integer coefficients throughout."""
from itertools import combinations
from hashlib import sha256
from pathlib import Path
import json,sys

def add(x,y): return (x[0]+y[0],x[1]+y[1])
def sub(x,y): return (x[0]-y[0],x[1]-y[1])
def ge(x,y=(0,0)):
    a,b=sub(x,y)
    if a>=0 and b>=0:return True
    if a<0 and b<0:return False
    return a*a>=2*b*b if a>=0 else 2*b*b>=a*a
def mag(x):return x if ge(x) else (-x[0],-x[1])

def module():
    for j in range(3):
        for i in range(2):
            yield (3+6*j,2*j),(3+6*i,4*i),0
    for j in range(2):
        yield (6+6*j,1+2*j),(6,2),1

def separated(a,b):
    x,y=mag(sub(a[0],b[0])),mag(sub(a[1],b[1]))
    match a[2]+b[2]:
        case 0: return ge(x,(6,0)) or ge(y,(6,0))
        case 1: return ge(x,(3,3)) or ge(y,(3,3)) or ge(add(x,y),(6,3))
        case 2: return ge(add(x,y),(0,6))

def contained(p,a,b,u,v):
    x,y,tag=p
    r=(0,3) if tag else (3,0)
    return all(ge(z,r) for z in [sub(x,(6*a,0)),sub(y,(6*b,0)),sub((6*u,4),x),sub((6*v,4),y)])

def test(m):
    K=3*m
    a=b=0
    blocks=[]
    pts=[]
    for j in range(m):
        k,l=(2,3) if j%2 else (3,2)
        assert a+k<=K and b+l<=K
        blocks.append((a,b,a+k,b+l))
        for x,y,t in module():
            if j%2:x,y=y,x
            p=add((6*a,0),x),add((6*b,0),y),t
            assert contained(p,*blocks[-1])
            pts.append(p)
        if j<m-1:
            a+=k+int(j%2==0)
            b+=l+int(j%2==1)
    counts=[0,0]
    for i in range(K):
        for j in range(K):
            if any(a<=i<u and b<=j<v for a,b,u,v in blocks):continue
            lower=all(j<b or i>=u for a,b,u,v in blocks)
            if not lower:assert all(i<a or j>=v for a,b,u,v in blocks)
            pts.append(((6*i+3,4*int(lower)),(6*j+3,4*int(not lower)),0))
            counts[int(not lower)]+=1
    n=len(pts)
    assert sum(counts)==K*K-6*m and n==K*K+2*m
    assert len(set((x,y) for x,y,t in pts))==n
    assert all(contained(p,0,0,K,K) for p in pts)
    assert all(separated(p,q) for p,q in combinations(pts,2))
    old=(K+1)//4
    improved=max(t for t in range(m+1) if 3*t+t//2<=K)
    assert old==improved==m-1
    return dict(blocks=blocks,lower_upper=counts,n=n,K=K,pairs=n*(n-1)//2,wall_inequalities=4*n,
                square_wrapped_count=K*K+2*old)

def main():
    report=dict(twins=test(2),triple=test(3))
    if len(sys.argv)>1:
        f=Path(sys.argv[1]).read_bytes()
        assert sha256(f).hexdigest()=='241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72'
        L={int(n):s for n,s in (r.split(',') for r in f.decode().splitlines()[1:])}
        data={}
        for m in range(1,11):
            n=9*m*m+2*m
            h=int(L[n].replace('.',''))-3*m*10**15
            assert 0<h<877084000000000 and 9*h*h < 8*10**30
            data[n]=L[n]
        report['comparison']=data
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
