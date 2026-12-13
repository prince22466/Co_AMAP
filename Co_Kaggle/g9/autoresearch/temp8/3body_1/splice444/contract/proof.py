"""Outward fixed-angle lower bounds, independent of LP implementation.
The certificate needs only the actual center and angle strings, signed
selectors and the nonnegative integer row weights; even a suboptimal
LP multiplier remains valid. No linear optimizer here.
"""
from fractions import Fraction as Q
from mpmath import iv

iv.dps = 50
D = iv.mpf
tau = D('.005')
scale = 10**12


def endpoints(x):
    def exact(z):
        sign, mantissa, exp, bits = z
        if bits < 0:
            raise ArithmeticError('nonfinite interval')
        return (-1 if sign else 1) * Q(int(mantissa))*Q(2)**int(exp)
    return tuple(map(exact,x._mpi_))


def interval(a,b):
    # Outward rounding of a rational bracket to multiples of 1e-12.
    if b<a or b-a>Q(1,10**10):
        raise ArithmeticError('wide interval')
    def decimal(i):
        j=abs(i)
        return ('-' if i<0 else '')+str(j//scale)+'.'+str(j%scale).zfill(12)
    return [decimal(a*scale//1),decimal(-(-b*scale//1))]


def dot(a,b):
    return a[0]*b[0]+a[1]*b[1]


def width(tile,s):
    return (abs(dot(tile[1][0],s))+abs(dot(tile[1][1],s)))/2


def tile(row):
    x,y,a = map(D,row)
    c,s = iv.cos(a), iv.sin(a)
    return ((x,y), ((c,s),(-s,c),(-c,-s),(s,-c)))


def bound_pair(t1,t2,k):
    axes=t1[1]+t2[1]
    if not 0<=k<8:
        raise ValueError('bad normal')
    s=axes[k]
    r=(t2[0][0]-t1[0][0],t2[0][1]-t1[0][1])
    terms=[]
    for m in axes:
        g=dot(m,r)-width(t1,m)-width(t2,m)
        terms.append(endpoints(g+2*tau*(abs(m[0]-s[0])+abs(m[1]-s[1]))))
    return (-max(x[1] for x in terms),-max(x[0] for x in terms)),s


def certificate(rows,weights):
    # W/2 - sign*dx >= h + sign*x on a vertical wall; similarly for y.
    # No trust-bound multipliers needed: residual cost bounded directly.
    tiles=list(map(tile,rows))
    grad=[[D(0),D(0)] for _ in tiles]
    mass=0
    lo=hi=Q(0)
    for i,j,k,w in weights:
        if not (isinstance(w,int) and w>0 and 0<=i<len(rows)):
            raise ValueError('weights')
        if j==-1:
            if k not in range(4):
                raise ValueError('wall')
            axis,sgn=k//2, (1 if k%2==0 else -1)
            normal=(1,0) if axis==0 else (0,1)
            l,h=endpoints(sgn*tiles[i][0][axis]+width(tiles[i],normal))
            grad[i][axis]-=w*sgn
            mass+=w
        else:
            if not (i<j<len(rows)):
                raise ValueError('pair')
            (l,h),s=bound_pair(tiles[i],tiles[j],k)
            for axis in (0,1):
                grad[i][axis]-=w*s[axis]
                grad[j][axis]+=w*s[axis]
        lo+=l*w
        hi+=h*w
    if mass==0:
        raise ArithmeticError('zero wall mass')
    a,b=endpoints(tau*sum(abs(d) for body in grad for d in body))
    return dict(bound=interval((lo-b)*2/mass,(hi-a)*2/mass),
                residual_cost=interval(a*2/mass,b*2/mass),wall_mass=mass)


def synthetic():
    u=['-.5','0','0']
    v=['.5','0','0']
    z=['.5','.99','0']
    f0,_=bound_pair(tile(u),tile(v),0)
    f1,_=bound_pair(tile(u),tile(z),0)
    c=certificate([u,v],[[0,-1,1,1],[1,-1,0,1],[0,1,0,1]])
    if not (f0[0]<=0<=f0[1] and f1[0]<=Q(-1,100)<=f1[1]
            and f0[1]-f0[0]<=Q(1,10**12) and f1[1]-f1[0]<=Q(1,10**12)
            and Q(c['bound'][0])<=2<=Q(c['bound'][1]) and
            Q(c['bound'][1])-Q(c['bound'][0])<=Q(1,10**12)):
        raise ArithmeticError('analytic control failed')
    # Signed-axis switch: relative displacement (−.01,.01) respects
    # both per-tile tubes and changes the legal axis from x to y.
    assert 1-Q(1,100)<1 and Q(99,100)+Q(1,100)==1
    # Guard example: centers move out by 1e−8, side=2+4e−8.
    e=Q(1,10**8)
    assert (2+4*e)/2 - (Q(1,2)+e) - Q(1,2)==e and 2*(Q(1,2)+e)-1==2*e
    return dict(tangent=interval(*f0),switch=interval(*f1),walls=c,guard='2.00000004')


def true_pairs(rows,z):
    # Use candidate axes only as witnesses. For all far pairs (both
    # labels absent below), a separate scalar bound proves clearance.
    from itertools import combinations
    from math import cos,sin,lcm
    tiles=list(map(tile,rows))
    low=Q(1)
    near=far=0
    p=[(Q(r[0]),Q(r[1])) for r in rows]
    scale=lcm(25,*(v.denominator for pair in p for v in pair))
    p=[(int(x*scale),int(y*scale)) for x,y in p]
    fence=(36*scale//25)**2
    for i,j in combinations(range(len(rows)),2):
        a,b=tiles[i],tiles[j]
        dx,dy=z[j,0]-z[i,0],z[j,1]-z[i,1]
        if (p[i][0]-p[j][0])**2+(p[i][1]-p[j][1])**2 > fence:
            far+=1
            continue
        r=(b[0][0]-a[0][0],b[0][1]-a[0][1])
        # Numerically choose the best signed axis, certify it on literal data.
        s_best=None
        top=-1e100
        for t in (i,j):
            c,s=cos(z[t,2]),sin(z[t,2])
            for q,v in enumerate(((c,s),(-s,c),(-c,-s),(s,-c))):
                projection=v[0]*dx+v[1]*dy
                if projection>top:
                    top=projection
                    s_best=tiles[t][1][q]
        lower=endpoints(dot(s_best,r)-width(a,s_best)-width(b,s_best))[0]
        if lower<Q(1,10**8):
            raise ArithmeticError('true SAT gap')
        low=min(low,lower)
        near+=1
    return dict(near=near,far=far,near_min_gap_floor=interval(low,low)[0])
