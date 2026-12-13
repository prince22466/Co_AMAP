"""Direct all-bearing entrant cover for the two saved n40 states; integer nanounits."""
from fractions import Fraction as F
import functools,csv
S=10**9;H=S//2;PAD=1400
def unitangle(r):
    # Nearest rounded terms through degree 23. 0<=|r|<=1.
    assert -1<=r<=1
    t=round(r*S);a=S;c=S;s=0
    for i in range(1,24):
        a=(a*t)//(i*S)
        if i%4==0:c+=a
        if i%4==1:s+=a
        if i%4==2:c-=a
        if i%4==3:s-=a
    return c,s
def bisect(b):
    x,X,y,Y=b
    if X-x>Y-y:
        m=(x+X)//2
        return (x,m,y,Y),(m,X,y,Y)
    m=(y+Y)//2
    return (x,X,y,m),(x,X,m,Y)
def affine(a,b,x,X,y,Y):
    v=a*x if a>=0 else a*X
    V=a*X if a>=0 else a*x
    v+=b*y if b>=0 else b*Y
    V+=b*Y if b>=0 else b*y
    return v,V
def mx(a,b,x,X,y,Y):
    t,T=affine(a,b,x,X,y,Y)
    return max(-t,T)
def cutoff(B,tile):
    x,X,y,Y=B
    u,v,c,s,w,h=tile
    if not (x-13*S//10<u<X+13*S//10 and y-13*S//10<v<Y+13*S//10):return False
    r=(x-u,X-u,y-v,Y-v)
    cx=max(0,mx(c,s,*r)-S*w)
    cy=max(0,mx(-s,c,*r)-S*h)
    return cx*cx+cy*cy < (S*(H-PAD))**2
# Angle parameter t in [-N,N], actual angle (pi/4)*t/N.
N=1<<25
@functools.lru_cache(maxsize=16384)
def arc(lo,hi):
    a,b=unitangle(F('3.14159265358979323846')*(lo+hi)/(8*N))
    den=8*113*N
    m=S*den//(den+355*(hi-lo))
    return a,b,m
def clauses(T,a,b,m):
    r=[]
    for X,Y,c,s,w,h in T:
        A=abs(a*c+b*s);B=abs(b*c-a*s)
        rad=(m*(A+B))//(2*S)
        lines=[]
        for i,j,z0 in ((c,s,w*S+rad),(-s,c,h*S+rad),(a,b,m*S//2+(A*w+B*h)//S),(-b,a,m*S//2+(B*w+A*h)//S)):
            for sign in (-1,1):
                u=sign*i;v=sign*j
                lines.append((u,v,z0-PAD*S+u*X+v*Y))
        r.append(lines)
    return r
def project(B,Q):
    # All bounds on admissible real coordinates are rounded outwards.
    x,X,y,Y=B
    for _ in range(12):
        before=(x,X,y,Y)
        for lines in Q:
            highx=x-1;lowx=X+1;highy=y-1;lowy=Y+1
            for i,j,g in lines:
                ax=i*(X if i>0 else x);by=j*(Y if j>0 else y)
                if ax+by<g:continue
                lx=(g-by)//i if i>0 else x
                hx=-((by-g)//i) if i<0 else X
                ly=(g-ax)//j if j>0 else y
                hy=-((ax-g)//j) if j<0 else Y
                highx=max(highx,hx);lowx=min(lowx,lx)
                highy=max(highy,hy);lowy=min(lowy,ly)
                if highx>=X and lowx<=x and highy>=Y and lowy<=y:break
            x,X,y,Y=max(x,lowx),min(X,highx),max(y,lowy),min(Y,highy)
            if x>X or y>Y:return None
        if before==(x,X,y,Y):break
    return (x,X,y,Y)
def sweep(domain,obstacles,force=None):
    leaves=[]
    def test(lo,hi):
        a,b,m=arc(lo,hi)
        Q=clauses(obstacles,a,b,m)
        count=0;k=0
        def rec(B,d):
            nonlocal count,k
            B=project(B,Q)
            if B is None:count+=1;return True
            if force is not None:
                x,X,y,Y=B;l,L,r,R=force
                if max(mx(a,b,l-X,L-x,r-Y,R-y),mx(-b,a,l-X,L-x,r-Y,R-y))<(m//2-PAD)*S:
                    count+=1;k+=1;return True
            if d==0:
                if hi-lo==1:print('open',lo*45/N,hi*45/N,B,m)
                return False
            return all(rec(t,d-1)for t in bisect(B))
        if rec(domain,7):
            leaves.append(dict(lo=lo,hi=hi,n=count,forced=k));return
        assert hi-lo>1
        z=(lo+hi)//2
        test(lo,z);test(z,hi)
    test(-N,N)
    return dict(angle_divisor=N,domain=domain,implied_box=force,arcs=len(leaves),
        total_leaves=sum(o['n']for o in leaves),forced_leaves=sum(o['forced']for o in leaves),
        intervals=leaves)

def deny(f,width):
    # Recenter by the mean of x/y extents at upright supports.
    T=[];w=float(width)
    for r in csv.DictReader(f.open()):
        a=F(r['angle']);c,s=unitangle(a)
        u=round((F(r['x'])+F(str(width))/2)*S)
        v=round((F(r['y'])+F(str(width))/2)*S)
        T.append((u,v,c,s,H,H))
    assert len(T)==40
    U=[(x,y)for x,y,c,s,_,_ in T if (c,s)==(S,0)]
    lo,hi=H-1400000,6421693095+1400000
    for k in (0,1):
        assert min(z[k]for z in U)<H+1400000
        assert max(z[k]for z in U)>6421693095-1400000
    cnt=0
    leaves=[]
    def disks(B,d):
        nonlocal cnt
        if any(cutoff(B,q)for q in T):
            cnt+=1;return
        if d==16:leaves.append(B);return
        for b in bisect(B):disks(b,d+1)
    disks((lo,hi,lo,hi),0)
    if not leaves:return dict(disk=cnt,boxes=0)
    root=tuple(func(z[k]for z in leaves)for k,func in enumerate([min,max,min,max]))
    U=[t for t in T if root[0]-2*S<=t[0]<=root[1]+2*S and root[2]-2*S<=t[1]<=root[3]+2*S]
    return dict(disk=cnt,boxes=len(leaves),**sweep(root,U))

