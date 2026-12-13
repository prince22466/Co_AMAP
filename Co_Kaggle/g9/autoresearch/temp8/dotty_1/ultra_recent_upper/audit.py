"""Independent scalar/simple placement-reconstruction audit, no network."""
import argparse, itertools, json, math
from decimal import Decimal as D,getcontext
from pathlib import Path
import numpy as np
from autoresearch.common.geometry import groups,grid_side
from autoresearch.common.score_official import load_sides
from ..ultra_clarke.diagnostic import routes_csv,sha,points
from .score import SIDES
from .mirror import oriented

def run(root,sides):
    getcontext().prec=180
    assert sha(sides)==SIDES
    base=load_sides(sides)
    raw=json.loads((root/'mirror_run/mirror_receipt.json').read_text())
    scalar=json.loads((root/'score_receipt.json').read_text())
    out=dict(physical=[],scalar={},outside_coords_used=False)
    direct=scalar['hypothetical']['direct']
    vals=[]
    for r in direct['details']:
        n=r['n']
        g=(D(base[n])-D(r['width']))/D(n).sqrt()
        assert abs(float(g)-r['gain'])<5e-16
        vals.append(g)
    out['scalar']=dict(independent_formula_gain=str(sum(vals)),official_binary64_gain=direct['optimistic_gain'],
                      checked_records=scalar['source_records'],distinct=scalar['unique_counts'])
    assert all(v['changed_destinations']==len(vals) for v in scalar['hypothetical'].values())
    assert all(v['optimal_worst_one_grid_gain']==0. for v in scalar['hypothetical'].values())
    d=root/'mirror_run';p=d/raw['source']['file']
    [(n,rows)]=list(groups(p));assert n==299
    source=np.asarray(rows,float)
    records=[raw['source']]+[r['witness'] for r in raw['controls']]
    for r in raw['tests']:
        info=r['best_verified'];records.append(info)
        f=d/info['file'];[(n,X)]=list(groups(f))
        Z=np.asarray(X,float)
        B=oriented(source,r['mode'])
        A=source[r['labels'][0]].copy();B=B[r['labels'][1]].copy()
        A[:,:2]+=r['shifts'][0];B[:,:2]+=r['shifts'][1]
        Q=np.r_[A,B]
        err=float(np.max(abs(Q-Z)))
        assert err<1e-14 and n==r['best_guarded']<=r['optimistic_upper_max']
        assert np.max(abs(points(Z)))<r['width']/2
        W=D(base[n]) if base[n] is not None else D(grid_side(n))
        assert D(str(info['verified_width']))>W  # no same-count improvement
        out['physical'].append(dict(n=n,width=info['verified_width'],comparator=str(W),role=r['mode'],
                               maximum_reconstruction_error=err,receipt=info['file']))
    for r in records:
        f=d/r['file'];assert sha(f)==r['sha']
        assert routes_csv(f)=={k:tuple(v) for k,v in r['routes'].items()}
    out['four_route_CSVs']=len(records)
    (root/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['scalar'], 'four route controls and layouts',len(records))
if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("archive",type=Path);a.add_argument("sides",type=Path)
    p=a.parse_args();run(p.archive,p.sides)
