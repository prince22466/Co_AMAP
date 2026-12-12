"""Recheck all rational motif poses and independent capacities via direct SAT."""
from fractions import Fraction as F
from pathlib import Path
import argparse,hashlib,itertools,json,math
from ..ultra_58_crossweave.receipt import audit as v20_audit
H=F(1,2)
AX=(F(1),F(0));A=(F(4,5),F(3,5));B=(F(21,29),F(20,29))
G=(A,B)
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def perp(a):return (-a[1],a[0])
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def support(n,angle):return (abs(dot(n,angle))+abs(dot(n,perp(angle))))/2
def legal(a,P,b,Q):
    return any(abs(dot(n,sub(P,Q)))>=support(n,a)+support(n,b)
               for n in (a,perp(a),b,perp(b)))
def capacity(ang,P,x):
    bot=-F(100);top=F(100)
    for n in (ang,perp(ang),AX,perp(AX)):
        r=support(n,ang)+support(n,AX)
        c=n[0]*(x-P[0])
        if n[1]==0:
            if abs(c)>=r:return 4
        else:
            a,b=sorted((P[1]+(-r-c)/n[1],P[1]+(r-c)/n[1]))
            bot=max(bot,a);top=min(top,b)
    # Units whose center lies below/above the open collision interval.
    # Replay earliest-fit by min centers for fixed unit count.
    y=H;count=0
    for _ in range(4):
        if bot<y<top:y=top
        if y>F(7,2):break
        count+=1;y+=1
    return count
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('d',type=Path);args=p.parse_args();d=args.d
    q=d/'receipt.json';R=json.loads(q.read_text());M=R['stagger']
    ri=list(map(F,M['midpoint_half_radii']));D=F(M['common_strike_max_dy'])/2+F(1,50)
    for angle,r in zip(G,ri):
        for x,y in itertools.product((-r,r),(-D,D)):
            assert abs(dot(angle,(x,y)))<=H and abs(dot(perp(angle),(x,y)))<=H
    C=(F(29,20)-ri[0],F(38,25)-sum(ri),4-F(21,20)-F(37,25)-ri[1])
    assert list(map(str,C))==M['midpoint_gaps'] and max(C)<1
    r=(1-A[0])/2+min((1-B[0])/2,(1-B[1])/2)
    assert r==F(M['peak_inscribed_radii_sum']) and r*r>F(1,50)**2+F(1,5)**2
    poses=0;caps=[];sat=0
    for P in R['cases']:
        for name,a in P.items():
            U=[tuple(map(F,g)) for g in a['axis']];V=[tuple(map(F,g)) for g in a['centers']]
            poses+=len(U)+len(V)
            Z=list(zip(G,V))+[(AX,u) for u in U]
            for angle,s in Z:
                r=support(AX,angle);assert all(r<=x<=4-r for x in s)
            for (p,u),(q,v) in itertools.combinations(Z,2):assert legal(p,u,q,v);sat+=1
            if name=='split':
                m=2+sum(capacity(q,g,x) for q,g,t in zip(G,V,(0,2)) for x in (t+H,t+3*H))
                assert m==a['inner_count'];caps.append(m)
    exact={}
    for k,item in R['controls'].items():
        a=v20_audit(d/'controls'/k/item['file'],6.000004)
        assert a['side']==item['side'] and json.loads(json.dumps(a['routes']))==item['routes']
        exact[k]=a['n']
    out=dict(ledger_sha=hashlib.sha256((d/'receipt.json').read_bytes()).hexdigest(),
             exact_pose_count=poses,exact_pair_tests=sat,independent_optimum=caps,verified_four_routes=exact,
             midpoint_gap_upper=list(map(str,C)),stagger_cover_verified=True)
    (d/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out,flush=True)
if __name__=='__main__':main()
