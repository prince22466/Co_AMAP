"""Arithmetic replay only; no poses, random samples or solver."""
from fractions import Fraction as F
from math import comb,isqrt
from hashlib import sha256
from pathlib import Path
import json,sys

PIN="241c13e7242f3802b40b32a01a2266ae8e3160dc1aec385e48273438cef95b72"
W=F('22.607')
d0=F('.707106781');d1=F('.707106782')
assert 2*d0*d0<1<2*d1*d1
L0,L1=2*d0*(W-12),2*d1*(W-12)
assert 15<L0<L1<F('15.00057')

def control():
    # The four disjoint T11's and the 15 x 15 lattice in its own axes.
    t=sum(12-i for i in range(1,12))
    assert t==66 and W>2*11
    # Inward coordinate sums <=12 for each bank, >=12 in the field.
    assert W-15*d1>12
    # Minimum projected host-wall margin of field (four axes/signs).
    assert W/2-15*d1>0
    # Central three rows of the field occupy |v|<=3/2, cf. README.
    r=3*15;fixed=4*t+(15-3)*15
    pairs={'within_banks':4*comb(t,2),'bank_to_bank':comb(4,2)*t*t,
           'field':comb(225,2),'field_to_bank':225*4*t}
    assert r==45 and fixed==444 and sum(pairs.values())==comb(fixed+r,2)
    return dict(control=fixed+r,fixed=fixed,restored=r,pair_classes=pairs,
                bank_outer_walls_touched=4,field_wall_lower=str(W/2-15*d1),
                field_min_corner_sum_lower=str(W-15*d1))

def bound():
    half=F(1,2);top=3*half
    # Width and coverage of the three step tips in v.
    assert 2*d1<top<3*d0 and top-2*d0<1
    # At most one intruder per trough: available width, D-D bound
    # 2d-2 min(e1,e2)<2d, and mixed support inequalities.
    assert 2*d1<2 and 2*d1-half<1
    assert half<half+d0 and 1<half+d0 and half+1<1+d0
    assert d1-half<F('.248')
    # v>=e>.49; b=1.5-d-v in [0,.303). For the possible wall filler
    # 1-d<y<=1 so |v-y|<.51; exact endpoint other way is (1.5-d)-(1-d).
    cut=F('.49');hi=F('.70');eps=F('.011');limit=F('.248')
    assert cut<hi<d0
    assert top-d0-cut<F('.303')<d0
    assert 1-cut==F('.51') and top-1==half
    assert 1-cut<half+d0 and (half-eps)+(1-cut)<1
    # Gap integrates to d^2/2+b(d-b) up to d; truncate by eps*d.
    loss0=F('.25')-eps*d1
    assert top-3*d1+hi>F('.078') and d0-F('.303')>F('.404')
    net=[d1-half,cut*cut,hi*hi-loss0,half-loss0-F('.078')*F('.404')]
    assert max(net)<limit
    # At most four losses; each pocket has its own wall wedge.
    assert L0>4*d1 and 2*d1<3
    area=3*L1+4*limit
    assert 45<area<46
    return dict(net_area_upper_by_regime=list(map(str,net)),core_length_upper=str(L1),
                total_ribbon_area_charged_upper=str(area),capacity=area//1,full_cap=444+area//1)

def price(path):
    raw=Path(path).read_bytes()
    assert sha256(raw).hexdigest()==PIN
    rec=[line.split(',') for line in raw.decode().splitlines()[1:]]
    L={int(n):F(s) for n,s in rec}
    assert len(L)==1000 and L[489]<W<L[490]
    # One hypothetical n490 in a k+r frame gives up to k²+6 units.
    # Unlike a new module, a 489 control is already beaten at its own n.
    def table(eta):
        lo=hi=0;targets=[]
        for k in range(22,32):
            for r in range(1,7):
                n=k*k+r
                saving=L[n]-(W+k-22)*(1+eta)
                if saving<=0:continue
                targets.append(n)
                R=10**22;D=10**25;a=isqrt(n*R*R)
                lo+=saving*R*D//(a+1)
                hi+=-(-saving*R*D//a)
        assert targets==[490,535,582,631,682] and F(lo,10**25)>F('.0035')
        return dict(targets=targets,low_1e25=lo,high_1e25=hi)
    return dict(scalar_sha256=PIN,nominal=table(0),with_guard=table(F(1,10**7)))

if __name__=='__main__':
    filename=sys.argv[1] if len(sys.argv)>1 else '../../s13_scalar_spans_only.csv'
    print(json.dumps(dict(control=control(),bound=bound(),hypothetical_only=price(filename)),
                     indent=2,sort_keys=True))
