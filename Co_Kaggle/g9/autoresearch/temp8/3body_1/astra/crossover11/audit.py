"""Static post-solve audit. Reads the frozen outputs; no optimization calls."""
import csv, io
from mpmath import mp
import pandas as pd
from tokens11 import *
mp.dps=65

def route_rows(bb):
    yield 'decimal',list(csv.DictReader(io.StringIO(bb.decode())))
    for tag in ('round_trip','default'):
        df=pd.read_csv(io.BytesIO(bb),float_precision=None if tag=='default' else tag)
        yield tag,df.astype(str).to_dict('records')

def check_rows(rows,parents,arm):
    q=[tuple(mp.mpf(r[k]) for k in ('x','y','angle')) for r in rows]
    assert len(q)==N and [int(r['square_id']) for r in rows]==list(range(N))
    basis=[]
    for i,(x,y,a) in enumerate(q):
        c,s=mp.cos(a),mp.sin(a)
        assert abs(a-mp.mpf(str(parents[arm['orientation_bits'][i]]['bearings'][i])))<mp.mpf('1e-13')
        basis.append(((c,s),(-s,c)))
    required=[[],[]];minimum=mp.inf
    for k,(i,j) in enumerate(PAIRS):
        gaps=[]
        for p in parents:
            own,ax,sgn=p['edge_codes'][k]
            assert own in (i,j)
            u,v=basis[own][ax]
            d=sgn*((q[i][0]-q[j][0])*u+(q[i][1]-q[j][1])*v)
            # Verify projection against both independently oriented squares.
            cap=sum(abs(u*cx+v*cy) for tile in (i,j) for cx,cy in basis[tile])/2
            gaps.append(d-cap)
        z=arm['parent_bits'][k];minimum=min(minimum,gaps[z])
        if gaps[1-z]<mp.mpf('-.0001'):required[z].append([i,j])
    assert minimum>0 and required==[[u['pair'] for u in vals] for vals in arm['necessary']]
    return dict(pairs=len(PAIRS),minimum_signed_clearance=str(minimum),necessary=required)

def main(o):
    a=json.loads((o/'admission.json').read_text());r=json.loads((o/'result.json').read_text())
    b=(o/'codes.json').read_bytes()
    assert a['gate'] and sha(b)==a['codes_sha']==r['codes_sha']
    parents=json.loads(b)['parents']
    out={};side={}
    for name in ('global','hybrid'):
        arm=r[name];raw=(o/(name+'.csv')).read_bytes()
        assert sha(raw)==arm['file_sha'] and arm['legal']
        v=verify(raw,N)
        assert all(t['reason']=='ok' and t['side']==arm['v20'][k]['side'] for k,t in v.items())
        side[name]=max(DD(t['side']) for t in v.values())
        out[name]={k:check_rows(rows,parents,arm) for k,rows in route_rows(raw)}
    parent=min(max(DD(t['side']) for t in p['v20'].values()) for p in a['source'])
    gain=parent-side['hybrid'];delta=side['global']-side['hybrid']
    both=all(len(s)>0 for s in r['hybrid']['necessary'])
    out.update(better_parent=str(parent),gain_vs_parent=str(gain),gain_vs_control=str(delta),
               calibration_goal='.003',uses_both=both,meets_gate=bool(both and min(gain,delta)>=DD('.003')),
               difference_vs_scalar=str(side['hybrid']-DD('3.877083590')))
    print('gains',gain,delta,'uses both',both,'gate',out['meets_gate'])
    (o/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main(Path(sys.argv[1]))
