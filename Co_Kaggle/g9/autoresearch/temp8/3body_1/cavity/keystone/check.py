"""Recheck all CSVs and separate every pair of squares using integer lower bounds."""
import csv, io, json, gzip, hashlib, sys, itertools
from decimal import Decimal as D
from fractions import Fraction as F
from pathlib import Path
import pandas as pd
from transfer_patch import verify,group
Q=10**36
AX=[(1,0),(0,1),(1,1),(1,-1)]
def iv(a,cos):
    # For |a|<=1 the sin and cos alternating series decrease in magnitude.
    # Enclose by adjacent exact partial sums; angle is a Decimal input, not pi/4.
    assert 0<=a<=1
    k=0 if cos else 1
    t=F(1) if cos else a;s=t
    for _ in range(24):
        t=-t*a*a/((k+1)*(k+2));k+=2;s+=t
    b=s-t*a*a/((k+1)*(k+2))
    return min(s,b),max(s,b)
def radii(a):
    s,c=iv(a,False),iv(a,True)
    result=[]
    for x,y in AX:
        r=max((abs(x*co+y*si)+abs(-x*si+y*co))/2 for co,si in itertools.product(c,s))
        n=r*Q;result.append(-(-n.numerator//n.denominator))
    return result
def prove(rows):
    cache={};pts=[];n=len(rows)
    for row in rows:
        a=F(row['angle']); xy=[F(row[k])*Q for k in ('x','y')]
        assert all(t.denominator==1 for t in xy)
        if a not in cache:cache[a]=radii(a)
        pts.append((int(xy[0]),int(xy[1]),cache[a]))
    mingap=None;count=0
    for i,(x,y,r) in enumerate(pts):
        for u,v,t in pts[i+1:]:
            sep=max(abs((x-u)*a+(y-v)*b)-r[k]-t[k] for k,(a,b) in enumerate(AX))
            assert sep>0,(i,sep)
            mingap=sep if mingap is None else min(mingap,sep);count+=1
    return dict(pairs=count,min_unnormalized_axis_gap_bound=str(D(mingap)/D(Q)),scale=Q)
def run(src,out):
    summary=json.loads((out/'summary.json').read_text())
    al=json.loads((out/'algebra.json').read_text())
    source=verify(group(src,290),290);assert source==al['source']==summary['source']
    bb=(out/al['saved']).read_bytes(); assert hashlib.sha256(bb).hexdigest()==al['sha256']
    v=verify(bb,290);assert v==al['best']['v20']
    proofs={}
    for route in ['decimal','round_trip','default']:
        rows=list(csv.DictReader(io.StringIO(bb.decode()))) if route=='decimal' else pd.read_csv(io.BytesIO(bb),float_precision=None if route=='default' else 'round_trip').astype(str).to_dict('records')
        proofs[route]=prove(rows)
    assert all(D(x['side'])<D(source['decimal']['side']) for x in v.values())
    angle_rows=json.loads(gzip.decompress((out/'angles.json.gz').read_bytes()))
    assert sum(len(a['all_deletion_sides']) for a in angle_rows)==summary['solves']
    for k,r in summary['best'].items():
        raw=(out/f'n290_{k}.csv').read_bytes();assert verify(raw,290)==r['v20']
    for r in angle_rows:
        assert r['valid_linear']==sum(v is not None for v in r['all_deletion_sides'])
    # Align one retained center exactly; then compare all corresponding input
    # centers and bearings (not labels from an unrelated fitted LP).
    raw=list(csv.DictReader(io.StringIO(group(src,291).decode())))
    old=[v for i,v in enumerate(raw) if i!=al['removed']]
    new=list(csv.DictReader(io.StringIO(bb.decode())))
    shift={k:D(new[0][k])-D(old[0][k]) for k in ('x','y')}
    coord_delta=max(abs(D(q[k])-D(p[k])-shift[k]) for q,p in zip(new,old) for k in ('x','y'))
    angle_delta=max(abs(D(q['angle'])-D(p['angle'])) for q,p in zip(new,old))
    result=dict(integer_separation=proofs,all_three_route_strictly_shorter_than_original_exact=True,angle_configurations=len(angle_rows),
                successful_lp=summary['successful_lp'],n290_panel_angle_winners=sum(y['strict_gain'] for x in angle_rows for y in x['metric_replays']),
                best_nonzero_angle_numeric=min(x['best_linear'] for x in angle_rows if x['degrees']!=[0,0] and x['best_linear'] is not None),
                max_center_coordinate_change_after_reference_translation=str(coord_delta),max_decimal_bearing_change_rad=str(angle_delta),aggregate='not_recomputed_here')
    (out/'checks.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':run(*map(Path,sys.argv[1:3]))
