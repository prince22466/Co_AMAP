"""One exact 636 and a scalar certificate for a continuous shear family."""
from fractions import Fraction as F
from itertools import product,combinations
import json

# Geometry in u,v: integer (a,b) represents a+b/sqrt(2), in doubled units.
def sg(a,b):
    if b<0:return -sg(-a,-b)
    if a>=0:return int(a>0 or b>0)
    return 1 if b*b>2*a*a else -1
def ab(a,b):
    return (-a,-b) if sg(a,b)<0 else (a,b)
def turn(p):
    (a,b),v=p
    return (v,(-a,-b))

def control():
    # W0=13+18d, B0=9+13d; multiply all transformed coordinates by two.
    tiles=[];tips=set()
    for i in range(12):
        for j in range(12-i):
            z=((-18,-26+2*(i+j+1)),(0,2*(i-j)))
            t=((-18,-26+2*(i+j+2)),(0,2*(i-j)))
            for side in range(4):
                tiles.append((*z,1))
                if i+j==11 and side==2:tips.add(t)
                z,t=turn(z),turn(t)
    assert len(tiles)==312
    assert tips=={((18,0),(0,2*k)) for k in range(-11,12,2)}
    for i,j in product(range(-17,18,2),repeat=2):
        tiles.append(((i,0),(j,0),0))
    assert len(tiles)==len(set(tiles))==636
    for (x,y),(z,w),kind in tiles:
        for i,j in product((-1,1),repeat=2):
            assert sg(18+i*x+j*z-2*(1-kind),26+i*y+j*w-2*kind)>=0
    for ((x,y),(z,w),t),((X,Y),(Z,T),q) in combinations(tiles,2):
        l,m=ab(x-X,y-Y); n,o=ab(z-Z,w-T)
        if t==q==0:assert max(sg(l-2,m),sg(n-2,o))>=0
        elif t==q==1:assert sg(l+n,m+o-4)>=0
        else:assert max(sg(l-1,m-1),sg(n-1,o-1),sg(l+n-2,m+o-2))>=0
    return dict(count=636,pairs=636*635//2,walls=636*4,bank_count=312)

def proof():
    # Strict inequalities cover all angles at once. No angle/phase samples.
    W=25+F(12,17); m=W-13
    # d^2=1/2, A=m*d
    dh=F(707107,10**6)
    assert 2*dh**2>1 and 11<m and m*dh<9
    assert ((m+1)*dh-F(1,2))**2-F(17,2)**2<4**2
    # 0 <= s <= d, |ct-r|<9 for both central tips after F<4.
    assert max(4,m/2)+dh<9
    # If t<=9d, the next-tip sum is strictly below 17 (it would need >18).
    sum2=((m+11)**2+(m-9)**2)/2
    assert sum2<17**2
    # Thus -11d is covered and bounds r.
    far2=(m**2+(m-11)**2)/2
    assert 9**2<far2<F('9.07')**2
    assert F(1,2)-F('.07')>0 and dh+F('.07')<1
    assert (W//1)**2==625<636
    return dict(width=str(W),norm_squared_next=str(sum2),
                norm_squared_far=str(far2),r_upper_strict='.07',
                endpoint_axial_upper=625)
print(json.dumps(dict(wide=control(),target=proof()),indent=2,sort_keys=True))
