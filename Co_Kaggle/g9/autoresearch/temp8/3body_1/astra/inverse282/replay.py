"""Rebuild sufficient guaranteed-occupied cores, verify every one, and prove exterior count bounds.
No new tile poses, full-packing solve, n282 row, proposal search, or upstream witness evaluation.
"""
import csv
import hashlib
import json
import sys
from decimal import Decimal
from fractions import Fraction as F
from pathlib import Path
import mpmath as mp

iv=mp.iv;iv.dps=55
I=iv.mpf
S=10**10
EDGE=1698*S//100
W=I('16.980')
half=I('.5')
source_hash='8363c907025b3871f43af2b1226952de93c3c2a35b28a91f702edba7ee7c45e4'
PHASES={'H':['.990','.98890625','.9945'],'V':['.990','.98515625','.9909']}
def require(v,label):
    if not v:raise ValueError(label)
def lowmax(v):return I([max(x.a for x in v),max(x.b for x in v)])
def lowmin(v):return I([min(x.a for x in v),min(x.b for x in v)])
def source(src):
    require(hashlib.sha256(src.read_bytes()).hexdigest()==source_hash,'source hash')
    rows=[]
    with src.open() as f:
        for r in csv.DictReader(f):
            if r['n']=='273':rows.append(r)
            if len(rows)==273:break
    require([int(r['square_id']) for r in rows]==list(range(273)),'donor IDs')
    upright=[Decimal(r['angle'])==0 for r in rows]
    require(sum(upright)==152,'known upright inventory')
    z=[]
    for r in rows:
        t=I(r['angle']);z.append([I(r['x']),I(r['y']),iv.cos(t),iv.sin(t)])
    b=[half*(abs(c)+abs(s)) for x,y,c,s in z]
    left=[lowmin([q[k]-h for q,h in zip(z,b)]) for k in (0,1)]
    right=[lowmax([q[k]+h for q,h in zip(z,b)]) for k in (0,1)]
    require(all((r-l)<I('16.978122') for r,l in zip(right,left)),'original box')
    off=[(W-l-r)*half for r,l in zip(right,left)]
    G=[(i,x+off[0],y+off[1],c,s) for i,(x,y,c,s) in enumerate(z) if not upright[i]]
    require(len(G)==121,'grain')
    return G
def occupied(z,t,cross):
    lab,x,y,c,s=z
    v=(x,y);k=1-cross;dt=t-v[cross]
    lo=[I(0)];hi=[W]
    for n in ((c,s),(-s,c)):
        a=n[k];require(abs(a)>.1,'non-axis grain')
        off=n[cross]*dt
        p=(-half-off)/a+v[k]
        q=(half-off)/a+v[k]
        lo.append(lowmin([p,q]));hi.append(lowmax([p,q]))
    a=lowmax(lo);b=lowmin(hi)
    if a.b>=b.a:return None
    # Inward strict integer grid endpoints. Positive after clipping.
    left=int((a.b*S).b)+1;right=int((b.a*S).a)-1
    if left>=right:return None
    require(0<=left<right<=EDGE,'core outside box')
    # An independent *sufficient* verification: the entire Cartesian rectangle
    # [left,right] x [phase-eps,phase+eps] lies strictly in this square by testing
    # both physical strips at its four extrema (convex affine interpolation).
    for q in (I(left)/S,I(right)/S):
        for r in (t.a,t.b):
            dx,dy=(q-x,r-y) if cross==1 else (r-x,q-y)
            require(abs(dx*c+dy*s)<half and abs(-dx*s+dy*c)<half,'uncertified core')
    return (left,right,lab)
def onephase(G,axis,pr):
    p=I(pr);eps=I('0.00000001');band=I([p.a-eps,p.b+eps]);cross=int(axis=='H')
    require(band.a>W-16 and band.b<1,'sixteen lines')
    # Entire range of possible unit centers lies within .5 of an enumerated line.
    require(band.b-half<half and W-half-(band.a+15)<half,'edge reach')
    gaps=[];raw_cores=[];caps=[]
    for j in range(16):
        occ=sorted(z for g in G if (z:=occupied(g,band+j,cross)) is not None)
        raw_cores.append(occ)
        end=0;free=[]
        for a,b,i in occ:
            if a>end:free.append(a-end)
            end=max(b,end)
        if end<EDGE:free.append(EDGE-end)
        caps.append(sum(v//S for v in free))
        gaps+=free
    f=sorted((g%S for g in gaps),reverse=True)
    require(sum(caps)==152,'grain did not saturate 152')
    return dict(axis=axis,phase=pr,neighborhood_halfwidth='0.00000001',floor_per_line=caps,
            number_free_components=len(f),integer_slots=sum(caps),
            maximum_remainder=f[0],largest_18_sum=sum(f[:18]),all_remainders_sum=sum(f),
            verified_occupied_core_count=sum(map(len,raw_cores)),
            all_labeled_integer_cores_sha256=hashlib.sha256(json.dumps(raw_cores,separators=(',',':')).encode()).hexdigest())
def ceil(q):return -((-q.numerator)//q.denominator)
def certify(G):
    checks=[onephase(G,a,p) for a,pp in PHASES.items() for p in pp]
    r=checks[0];require((r['maximum_remainder'],r['largest_18_sum'],r['all_remainders_sum'])==(2972750816,20329292591,26315039001),'primary scan')
    q=F(414213562,10**9)
    require((1+q)**2<2,'sqrt(2) lower bound')
    nearest_loss=ceil(q-F(r['maximum_remainder'],S))
    nine_loss=ceil(18*q-F(r['largest_18_sum'],S))
    total_9=121+9+152-nine_loss
    kmin=ceil((F(9)-F(r['all_remainders_sum'],S))/(1-2*q))
    require((nearest_loss,nine_loss,total_9,kmin)==(1,6,276,38),'integer consequences')
    required=F(9)-F(r['all_remainders_sum'],S)
    angle_cases=[]
    for deg in (10,18,30):
        a=I(deg)*iv.pi/180;w=iv.cos(a)+iv.sin(a);delta=(w-1)/(w+1)
        # δ(θ) is increasing on folded [0°,45°]; round its upper endpoint up.
        d=F(int((delta.b*S).b)+1,S);dmax=1-2*q
        angle_cases.append(dict(max_folded_degrees=deg,discount_upper_1e10=int(d*S),
            minimum_tilted_exteriors_if_all_at_most_this_angle=ceil(required/d),
            maximum_at_or_below_angle_if_exactly_38_tilted=(38*dmax-required)//(dmax-d)))
    require([a['minimum_tilted_exteriors_if_all_at_most_this_angle'] for a in angle_cases]==[87,56,42],'bearing scenarios')
    return dict(source_sha256=source_hash,box='16.980',grain_centering='full S6 n273 bounding midpoint at box midpoint; 121 nonzero-angle units frozen',
        arithmetic_units_per_length=S,chord_one_strict_rational_lower=str(q),chord_sum_strict_rational_lower=str(2*q),
        original_152_upright_inventory=True,sections=checks,proof_uses_first_section_only=True,
        one_entrant_min_loss=nearest_loss,nine_entrants_min_loss=nine_loss,nine_entrants_upright_max=152-nine_loss,
        unchanged_grain_and_exactly_nine_nonaxis_exteriors_total_max=total_9,
        necessary_nonaxis_exterior_count_for_282=kmin,whole_packing_minimum_nonaxis_for_this_grain=121+kmin,
        k37_total_upper_numerator_at_units_1e10=(273*S+r['all_remainders_sum']+37*(1-2*q)*S).numerator,
        k38_total_upper_numerator_at_units_1e10=(273*S+r['all_remainders_sum']+38*(1-2*q)*S).numerator,
        necessary_sum_of_exterior_angle_discounts=str(required),bearing_inventory_corollaries=angle_cases,
        no_exterior_coordinates_searched=True,no_joint_refill_solved=True)
if __name__=='__main__':
    print(json.dumps(certify(source(Path(sys.argv[1]))),indent=2))
