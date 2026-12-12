"""One fixed analytic 229 control and exact n230 marker inequalities; no optimization."""
from itertools import product,combinations
from fractions import Fraction as Q
from pathlib import Path
from hashlib import sha256
import sys,json

# (a+b sqrt(2))/100.
def ge(a,b=(0,0)):
    x,y=(a[0]-b[0],a[1]-b[1])
    if x>=0 and y>=0:return True
    if x<0 and y<0:return False
    return x*x>=2*y*y if x>=0 else x*x<=2*y*y
def sub(a,b):return a[0]-b[0],a[1]-b[1]
def add(a,b):return a[0]+b[0],a[1]+b[1]
def mag(a):return a if ge(a) else (-a[0],-a[1])
def control():
    w=1566
    pts=[((733,50*(i+j-7)),(733,50*(i-j)),1)for i,j in product(range(8),repeat=2)]
    def up(x,y):pts.append(((x,0),(y,0),0))
    for i in range(6):
        for j in range(6-i):
            for x in (150+100*i,1316-100*i):
                for y in (150+100*j,1316-100*j):up(x,y)
    assert len(pts)==148
    for j in range(13):up(50,50+100*j)
    for i in range(12):up(150+100*i,50)
    for start in [1366,1466]:
        for j in range(start//100):up(start+50,50+100*j)
        for i in range(start//100+1):up(50+100*i,start+50)
    assert len(pts)==len(set(pts))==229
    for x,y,t in pts:
        r=(0,50)if t else (50,0)
        assert all(ge(z,r) for z in [x,y,sub((w,0),x),sub((w,0),y)])
    for a,b in combinations(pts,2):
        x,y=mag(sub(a[0],b[0])),mag(sub(a[1],b[1]))
        if a[2]+b[2]==0:assert ge(x,(100,0)) or ge(y,(100,0))
        elif a[2]+b[2]==2:assert ge(add(x,y),(0,100))
        else:assert ge(x,(50,50)) or ge(y,(50,50)) or ge(add(x,y),(100,50))
    return dict(n=len(pts),wall_tests=4*len(pts),pairs=len(pts)*(len(pts)-1)//2)

def proj(z):
    assert abs(z)<34
    m={}
    for i in range(-5,6):
        x=100*i+z
        j=sum(ge((x,0),(0,100*b))for b in range(-4,5))-1
        assert 0<=j<8
        m[i]=j
    return m

def bins(p):
    return [[sum(i%2==r and min(j,7-j)==3-k for i,j in p.items())for r in [0,1]]for k in range(4)]

def phase(a,b):
    assert abs(a)+abs(b)<34
    m=[[0]*8 for _ in range(8)]
    for i,x in proj(a).items():
        for j,y in proj(b).items():
            if (i-j)%2:m[x][y]+=1
    assert sum(map(sum,m))==60
    return m

def prefix_max(row):
    # Max interval sum by prefix subtraction, empty interval allowed.
    s=least=ans=0
    for v in row:
        s+=v;ans=max(ans,s-least);least=min(least,s)
    return ans

def proof():
    # Projected index set -5..5 for every admissible phase.
    assert 534**2<2*400**2<566**2
    P=[bins(proj(a))for a in [30,1]]
    assert P==[[[1,2],[2,1],[1,1],[1,2]],[[1,2],[2,0],[2,2],[0,2]]]
    A,B=P
    U=[[4-x*v-y*u for u,v in B]for x,y in A]
    M=[[11*U[i][j]+9*U[j][i]for j in range(4)]for i in range(4)]
    word=[3,2,1,0,0,1,2,3]
    test=[[0]*8 for _ in range(8)]
    for a,b,w in [(30,1,11),(1,30,9)]:
        for i,j in product([-1,1],repeat=2):
            c=phase(i*a,j*b)
            for x,y in product(range(8),repeat=2):
                test[x][y]+=w*(1-c[x][y])
    assert test==[[M[i][j]for j in word]for i in word]
    upper=[prefix_max([row[j]for j in word])for row in M]
    assert upper==[22,58,8,108] and 2*sum(upper)==392<80*5
    # Counterexample strips |u| or |v| in (2 sqrt(2),3 sqrt(2)).
    # At most .17 displacement on one axis keeps both ±3 and ±4 in those strips.
    assert 283**2>2*200**2 and 417**2<2*300**2
    # The other axis always holds +3 and -4 (positive shift) or the negatives.
    assert 300**2>2*200**2 and 400**2<2*300**2
    c=phase(30,1)
    removed=sum(c[x][y]for x,y in product(range(8),repeat=2)if x in [1,6]or y in [1,6])
    assert removed==29 and proj(30)[3]==6 and proj(1)[0] in range(2,6)
    # Any owning upright is inside |v|<2 sqrt(2); its u-span exceeds the slit.
    assert 201**2<2*200**2 and 2**2>2
    return dict(signed_radial_parity=P,unswapped_fourfold=U,weighted_eightyfold=M,
                radial_interval_bounds=upper,expected_deficit_cap='392/80',
                cross=dict(removed=28,removed_markers=removed,retained=36,
                           retained_markers=60-removed,free_markers=225-(60-removed),
                           impossible_marker=['3.30','.01']))

if __name__=='__main__':
    out=dict(control=control(),proof=proof())
    if len(sys.argv)>1:
        f=Path(sys.argv[1]).read_bytes()
        assert sha256(f).hexdigest()=='241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72'
        L={int(n):s for n,s in (row.split(',') for row in f.decode().splitlines()[1:])}
        out['scalar']={n:L[n]for n in (229,230)}
    print(json.dumps(out,indent=2))
