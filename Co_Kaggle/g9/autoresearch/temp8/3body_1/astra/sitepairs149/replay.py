"""Static geometric certificate only. No target poses or layout optimizer."""
import csv, io, json, hashlib, sys, math
from pathlib import Path
import pandas as pd
import mpmath as mp
from autoresearch.common.metric_v20 import evaluate_single_puzzle
iv=mp.iv;iv.dps=65;Q=iv.mpf
def run(src):
    # The reader never interprets n149 coordinates and terminates at the last source pose.
    with open(src,'rb') as f:
        head=f.readline(); rec=[]
        for line in f:
            if line.split(b',',2)[1]==b'148': rec.append(line)
            if len(rec)==148: break
    blob=head+b''.join(rec);rows=list(csv.DictReader(io.StringIO(blob.decode())))
    assert [int(r['square_id']) for r in rows]==list(range(148))
    routes={}
    for route in ['literal','round_trip','default']:
        rr=rows if route=='literal' else pd.read_csv(io.BytesIO(blob),float_precision=None if route=='default' else route).astype(str).to_dict('records')
        _,_,side,why=evaluate_single_puzzle(148,rr);assert why=='ok'
        routes[route]={'side':side,'reason':why}
    d=1/iv.sqrt(Q(2));W=Q('12.695');b=W/2-Q('5.5')
    D=[(k,l) for l in range(-8,9) for k in range(-8,9) if (k+l)%2]
    A=[(s*(b+i),t*(b+j)) for i in range(6) for j in range(6) for s in (-1,1) for t in (-1,1)]
    assert len(D)==len(A)==144
    E=[(k*d,l*d) for k,l in D]
    m=json.loads(Path(__file__).with_name('matchings.json').read_text())
    # All checks against input decimals and exact sqrt(2) are interval-enclosed.
    rr={}
    for method,match in m.items():
        pairs=[(i,j) for i,j in enumerate(match) if j>=0]
        assert len(match)==144 and len(pairs)==140 and all(-1<=j<144 for j in match) and len({j for i,j in pairs})==140
        margin=[]
        for i,j in pairs:
            dx=abs(E[i][0]-A[j][0]);dy=abs(E[i][1]-A[j][1])
            p=(1-iv.sqrt(dx**2+dy**2) if method=='disk' else min(Q('.5')+d-dx,Q('.5')+d-dy,d*(1+d-dx-dy)))
            margin.append(p)
        if method=='disk':
            assert all(p>Q('.0549118') for p in margin)
            assert any(p<Q('.0549119') for p in margin)
            assert Q('.0549118')>2*Q('.0274')
            bounds=['0.0549118','0.0549119']
        else:
            assert all(p>Q('.2659200') for p in margin)
            assert any(p<Q('.2659202') for p in margin)
            erosion=2*Q('.10')+4*d*iv.sin(iv.pi/180) # rotation up to two degrees
            assert erosion<Q('.249363')<Q('.2659200')
            bounds=['0.2659200','0.2659202']
        rr[method]={'disjoint_conflicts':len(pairs),'minimum_positive_margin_in':bounds,'count_upper':len(A)+len(D)-len(pairs)}
    assert 'disk' in rr and 'sat' in rr
    # Finite complete ±45° lattice in this box. The next layer is outside even under our motion tolerances and arbitrary bearings.
    assert 8*d+d-W/2>Q('.0164610') and 8*d+d-W/2<Q('.0164611')
    assert 9*d+Q('.5')-W/2>Q('.5164610')
    assert sum(max(abs(k),abs(l))==8 for k,l in D)==32
    # Identify original S13 poses as a legal lower witness in both continuous tubes.
    # Label by nearest nominal site using floats only to select; all enclosure tests below are interval.
    seen=set();counts={'A':0,'D':0}
    for r in rows:
        x=Q(r['x'])-Q('.5');y=Q(r['y'])-Q('.5');ang=Q(r['angle'])
        kind='A' if r['angle']=='0.0' else 'D'; db=A if kind=='A' else E
        if kind=='D': assert abs(ang-iv.pi/4)<Q('1e-14')
        # Fast label proposal, then certify literal center with intervals.
        k=min(range(len(db)),key=lambda i:(float(x.mid)-float(db[i][0].mid))**2+(float(y.mid)-float(db[i][1].mid))**2)
        assert iv.sqrt((x-db[k][0])**2+(y-db[k][1])**2)<(Q('.026974') if kind=='A' else Q('1e-13'))
        assert (kind,k) not in seen;seen.add((kind,k));counts[kind]+=1
    assert counts=={'A':84,'D':64}
    return {'source_group_sha256':hashlib.sha256(blob).hexdigest(),'source_n148_routes':routes,
            'target_width':'12.695','target_n149_comparator_scalar_only':'12.707106781186559',
            'sites':{'upright_quadrant_cells':len(A),'central_diamond_odd_parity_sites':len(D),'nominal_45deg_fit':112,'nominal_45deg_fail_wall_but_deliberately_included':32},
            'all_next_diamond_centers_arbitrary_bearing_min_wall_overrun':'>0.5164610','outer_ring_nominal_45deg_wall_overrun':'(0.0164610,0.0164611)',
            'source_registration':{'nominal_family_counts':counts,'maximum_center_error_upright':'<0.026974','maximum_center_error_diamond':'<1e-13'},
            'certificates':rr,'status':'exact cap 148 within each stated independent motion tube, not unrestricted n149; no fitting or target pose reads'}
if __name__=='__main__':print(json.dumps(run(sys.argv[1]),indent=2))
