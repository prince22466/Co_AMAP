"""Recheck archive counts and all four parsers for strongest physical witnesses."""
import gzip, argparse,collections,hashlib,io,json
from pathlib import Path
import numpy as np
import pandas as pd
from ..ultra_318.strike import V20,verts,intra
from autoresearch.common.geometry import groups
from autoresearch.common.score_official import verify

def audit(path,L):
    [(n,d)]=list(groups(path));D={'decimal':d,'python':[[repr(float(x)) for x in r] for r in d]}
    for k,m in [('pandas_default',None),('pandas_round_trip','round_trip')]:
        raw=pd.read_csv(path,float_precision=m).to_csv(index=False)
        D[k]=list(map(tuple,pd.read_csv(io.StringIO(raw),dtype=str)[['x','y','angle']].to_numpy()))
    Z={}
    for k,p in D.items():
        P=np.asarray(p,float);U=verts(P);r=verify((n,p))
        assert U.min()>=0 and U.max()<=L+1e-10 and intra(P)>2e-8 and r[2] is not None
        Z[k]=dict(v20=r,wall_min=float(U.min()),wall_max=float(U.max()),sat=intra(P))
    return dict(n=n,side=max(float(e['v20'][2]) for e in Z.values()),routes=Z)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('run',type=Path);args=a.parse_args();R=args.run
    p=R/'joint/report.json'
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    raw=p.read_bytes() if p.exists() else gzip.decompress(p.with_suffix('.json.gz').read_bytes())
    b=json.loads(raw);z=dict(report_sha=hashlib.sha256(raw).hexdigest(),v20=V20,cross=[])
    w=b['preflight_control'];z['preflight_control']=audit(R/'joint'/w['file'],7+np.sqrt(.5)+1e-5)
    for r in b['preflight']:
        rows=r['records'];q=r['finalists'];w=r['strongest_physical']
        assert len(rows)==112 and len(q)==24 and max(m['bound'] for m in rows)==r['strongest_cap']==54
        assert all(m['provenance']['solver_status']==0 for m in rows)
        assert max(m['stitched'] for m in q)==w['n']
        for m in rows:
            A=np.array(m['body_poses']);B=np.array(m['poses']);V=verts(B)
            assert m['body']>=8 and intra(A)>2e-8 and intra(B)>2e-8
            assert V.min()>=0 and V.max()<=r['width']
        z['cross'].append(dict(target_width=r['width'],tested=len(rows),max_cap=r['strongest_cap'],
                              count_hist=dict(sorted(collections.Counter(m['bound'] for m in rows).items())),
                              n42_or_n41=audit(R/'joint'/w['file'],r['width']),
                              unstitched=max(m['unstitched'] for m in q),
                              stitched_wins=sum(m['stitched']>m['unstitched'] for m in q)))
    alt=R/'shoulders/assembly_52_7.99995.csv'
    if alt.exists():z['strict_secondary_control']=audit(alt,7.99995)
    (R/'receipt.json').write_text(json.dumps(z,indent=2)+'\n')

if __name__=='__main__':main()
