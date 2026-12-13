"""Exact local caps. Standard Python; no donor or optimized poses read."""
from fractions import Fraction as F
from collections import Counter
from math import isqrt, prod
from functools import lru_cache

assert __debug__
S=(0,0,1,1,2,2,2,2,3,3,3,3,3,2,2,2)  # twice the transverse shift
Z=F(0)
epsilons=(Z,F(1,32))
rlo,rhi=F('9.05538'),F('9.05539')
assert rlo**2<82<rhi**2

def rotate(R,k):
    l,r,b,t=R
    for _ in range(k):
        l,r,b,t=-t,-b,l,r
    return (l,r,b,t)

def anchor(j,outer):
    x=F(j)-F('7.5')
    y=F('-8.5')+F(S[j],2)
    if outer:
        h=F('.515')
        return x-h-F(1,32),x+h,y-h,y+h
    h=F('.48')
    return x-h,x+h-F(1,32),y-h,y+h

def wedge_check(w,ids):
    # Wedge l <= U <= r, (U - 81.49)/9 <= V <= t.
    l,r,t=map(F,w)
    b=(l-F('81.49'))/9
    assert (r-F('81.49'))/9<t
    assert 9*l+b>=-9*rlo and 9*r+t<=9*rlo
    assert F('81.49')<9*rlo and 9*t-l<=9*rlo
    assert -t>max(abs(l),abs(r))
    for j in ids:
        for k in range(4):
            a,c,d,e=rotate(anchor(j,True),k)
            assert max(a,l)>=min(c,r) or max(d,b)>=min(e,t)
    # Any other square containing the point would have center inside Q.
    rho=F('.708')
    assert rho*rho>F(1,2) and F('8.5')*rhi<77
    ql,qr,qt=l-rho,r+rho,t+rho
    ql=max(ql,(-77-qt)/9)
    qb=max(b-rho,(ql-77)/9)
    # Split the possible center rectangle horizontally. At each slice a
    # single protected anchor patch is at distance strictly below 1/2.
    patches=[rotate(anchor(j,False),k)for j in ids for k in range(4)]
    n=0;worst=Z
    while ql<qr:
        qh=min(qr,ql+F('.001'))
        y0=max(qb,(ql-77)/9)
        dist=min(max(a-ql,qh-c,Z)**2+max(d-y0,qt-e,Z)**2 for a,c,d,e in patches)
        assert dist<F(1,4),(w,ql,dist)
        worst=max(worst,dist);n+=1
        ql=qh
    area=(r-l)*(t-((l+r)/2-F('81.49'))/9)
    return dict(shape=w,area=str(area),slices=n,max_squared_distance=str(worst))

def anchors(wide):
    assert (F('.48')+F('.01'))*F('1.01')<F('.5')
    assert F('.01')+F('.5')*F('1.01')<=F('.515')
    ids=[0,1,13]+([14,15]if wide else [])
    checks=[wedge_check(w,ids)for w in [
        ('-7.93','-6.35','-9.02'),
        ('5.35','7.90','-8.02')if wide else('5.24','5.73','-8.02')]]
    loss=4*sum(F(c['area'])for c in checks)
    cap=int(324-loss)
    assert cap==(315 if wide else 317)
    return dict(anchors_per_arm=ids,wedges=checks,empty_area=str(loss),
                empty_area_decimal=float(loss),full_cap=cap)

# Fixed cycle / signed half-step enlargement.
def down(z,n=10**6):
    return F(isqrt(z.numerator*n*n//z.denominator),n)

def pitch_check():
    # Normal closest to horizontal. Other normal is less favorable.
    c=9/rhi
    worst=Z
    for i in range(1024):
        # t=tan(phi) where phi in [0,pi/4].
        a,b=F(i,1024),F(i+1,1024)
        l=down(1+b*b); h=down(1+a*a)
        uhi=1/h; vhi=b/l
        den=down(1+b*b)+F(1,10**6)
        height=((1+a)/den-1)/2
        turned=((9+a+max(Z,1-9*b,9*a-1))/den/rhi-1)/2
        room=F('.553')-max(Z,height)-c*max(Z,turned)
        upper=F('.925')*uhi+max(Z,room)*vhi
        worst=max(worst,upper)
    assert worst<1
    assert F('.925')**2+F('.222')**2<1
    assert F('.925')*rlo>F('8.375')
    return dict(subintervals=1024,upper=str(worst),upper_decimal=float(worst))

def check_corners():
    # Crossbar's protected section at V=-7.5.
    assert F('.708')/8+F(1,16)<F('.5')-F(1,32)
    assert F(1,32)<F(1,8)
    # At u>=6.5 in the bottom-right corner a center has v> -7.84.
    assert (F('6.5')-77)/9>F('-7.84')
    assert F('9.5')*9-F('7.84')>77
    # Local arm range test, all nominal schedules bounded by S.
    for e in epsilons:
        for j,r in enumerate(S):
            ul=F(j-8)-e
            hi=F(r,2)-F('9.5')
            # Upper edge of the disk-center envelope above the lowest
            # horizontal center level Y=-8.5. Numerator is negative.
            z=9*hi-ul
            assert z<0
            h=F('8.5')+z/rhi
            if j<2 or j>12:assert h<0
            elif j in (2,3,7):assert h<F('.222')
            else:assert h<F('.553')

def legal(j,r,e):
    # At W=18, bottom arm (other walls automatic, but also check).
    ul=F(j-8)-e
    vl=F(r,2)-9
    bounds=(9*ul+vl,9*(ul+1)+vl+1,9*vl-ul-1,9*(vl+1)-ul)
    return max(abs(d)for d in bounds)**2 <= 9*9*82

@lru_cache(None)
def candidate(e,j,left,own,right):
    # Center interval on Z = sqrt(82) X = 9U+V, relaxed outward.
    l=F(j-8)-e;r=l+1
    lo=(l-77)/9;hi=F(own,2)-F('9.5')
    if hi<lo:return None
    def guard(nb):
        bottom=F(nb,2)-9
        vertical=max(Z,bottom-lo,hi-bottom-1)
        return down(max(Z,F(1,4)-vertical**2))
    l+=guard(left);r=min(r-guard(right),9*hi+77)
    if r<l:return None
    return (9*l+(l-77)/9,9*r+hi)

def arm(e):
    allowed=[]
    for j,top in enumerate(S):
        domain=[top]if j<2 or j>=13 else range(-1,top+1)
        allowed.append([r for r in domain if legal(j,r,e)])
    # More negative shifts violate the bottom wall.
    assert all(not legal(j,-2,e)for j in range(16))
    def schedules(q=()):
        j=len(q)
        if j==16:
            yield q
        else:
            for r in allowed[j]:
                if not q or abs(q[-1]-r)<=1:yield from schedules(q+(r,))
    def value(q):
        intervals=[]
        for j in range(2,13):
            p=candidate(e,j,*q[j-1:j+2])
            if p is not None:intervals.append(p)
        n=0;z=F(-100)
        for l,r in sorted(intervals):
            z=max(z,l)
            while z<=r:
                n+=1;z+=F('8.375')
        return sum(q)-2*n,n
    hist=Counter();worst=None
    for q in schedules():
        cost,n=value(q)
        hist[cost]+=1
        item=(cost,q,n)
        if worst is None or item<worst:worst=item
    assert all(S[j] in allowed[j] for j in range(16))
    fixed,n=value(S)
    area=256-2*e-2*sum(S)
    return dict(word_count=sum(hist.values()),twice_charge_histogram=dict(sorted(hist.items())),
                minimizer_twice_shifts=worst[1],min_charge=worst[0]/2,
                extremal_exterior_arm_cap=worst[2],
                full_family_cap=int(320-2*e-2*worst[0]),
                prescribed=dict(interior_area=str(area),exterior_arm_cap=n,
                                full_cap=int(64+area+4*n)))

def check():
    check_corners()
    return dict(minimal=anchors(False),extended=anchors(True),
                pitch=pitch_check(),closed=arm(Z),broken=arm(F(1,32)))

if __name__=='__main__':print(check())
