"""Pure-stdlib checker. No optimizer, trigonometric floating point or replay files needed."""
from fractions import Fraction as F
import math, json, gzip, sys
def data(side,lo,hi,q,px4,py4):
    lo,hi=F(lo),F(hi); t=(lo+hi)/2
    # t=tan(theta/2); every bearing in [lo,hi] rotates at most (hi-lo) radians to midpoint.
    # After rigidly rotating everything the bounding sides are <= L*(1+hi-lo).
    L=F(side)*(1+hi-lo); c=(1-t*t)/(1+t*t);s=2*t/(1+t*t)
    H=(L-c-s)/2
    # Chosen centers in grid of pitch 1/q; reject a cell using two signed pairs of
    # exact separating-axis tests. Include touching cells on both sides.
    M=4*q*(H+(c+s)/(2*q))
    K=4*q*(H*(c+s)+F(1,2*q))
    D=math.lcm(c.denominator,s.denominator,M.denominator,K.denominator)
    C,S,B,K=[int(a*D) for a in (c,s,M,K)]
    n=math.ceil(F(K,D)/4)+2
    out=[]
    for i in range(-n,n+1):
        x=4*i+px4
        if abs(x)*D>K:continue
        for j in range(-n,n+1):
            y=4*j+py4
            if (abs(y)*D<=K and abs(C*x+S*y)<=B and abs(-S*x+C*y)<=B):out.append((i,j))
    return out
def require(ok, message):
    if not ok:
        raise ValueError(message)
def exact_scalar(value):
    # JSON integers or rational/decimal strings, never approximate binary floats or booleans.
    require(type(value) in (str,int),"expected exact rational value")
    return F(value)
def replay(r):
    require(type(r) is dict,"invalid certificate")
    for field in ('q','L','lo','hi','px','py','z','bound'):
        require(field in r,"missing field "+field)
    q=r['q']; require(type(q) is int and 1<=q<=512,"invalid grid denominator")
    for phase in ('px','py'):
        require(type(r[phase]) is int and 0<=r[phase]<=3,"phase quarters must be 0..3")
    lo,hi,L=map(exact_scalar,(r['lo'],r['hi'],r['L']))
    # [0,1/2] is a rational superset of the physical symmetry chamber [0,tan(pi/8)].
    # An interval can extend past tan(pi/8); an exclusion is never extrapolated to other bearings.
    require(0<=lo<=hi<=F(1,2),"invalid tan(theta/2) interval")
    require(L>0,"invalid side")
    require(type(r['bound']) is int and r['bound']>=0,"invalid declared bound")
    require(type(r['z']) is list and r['z'],"empty or invalid block data")
    z={}
    for row in r['z']:
        require(type(row) is list and len(row)==3 and all(type(u) is int for u in row),"noninteger block or weight")
        i,j,v=row;require(v>=0,"negative block weight");require((i,j) not in z,"duplicate block")
        z[i,j]=v
    S=data(L,lo,hi,q,r['px'],r['py'])
    require(bool(S),"empty feasible-cell data")
    D=min(sum(z.get((i+a,j+b),0) for a in range(q) for b in range(q)) for i,j in S)
    require(D>0,"uncovered feasible cell")
    return sum(z.values())//D
def verify(fn):
    with gzip.open(fn,'rt') as f:v=json.load(f)
    require(type(v) is list and v,"empty or invalid certificate list")
    for r in v:
        bound=replay(r)
        require(bound==r['bound'],"declared bound mismatch")
    return v
if __name__=='__main__':
    try:
        v=verify(sys.argv[1])
    except (ValueError,TypeError,KeyError,IndexError,OSError,ZeroDivisionError) as e:
        sys.exit("invalid certificate: "+str(e))
    print("checked",len(v),"certificates; bounds:",",".join(str(r['bound']) for r in v))
