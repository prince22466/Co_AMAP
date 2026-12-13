"""Exact controls and independent elbow cut check by max flow."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import maximum_flow
from autoresearch.common.geometry import groups
from .elbow import V20,L,core,leg,transpose,cross_edges
from ..ultra_318.strike import verts
from ..ultra_58_crossweave.receipt import audit

def flow(A,B):
    i,j=cross_edges(A,B);n=len(A);m=len(B);z=n+m+2
    matrix=np.zeros((z,z),np.int32)
    matrix[0,1:n+1]=1;matrix[n+1:n+m+1,-1]=1
    matrix[1+i,1+n+j]=n+m+1
    return int(maximum_flow(csr_array(matrix),0,z-1).flow_value)

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('root',type=Path);args=a.parse_args();R=args.root
    assert hashlib.sha256(Path('autoresearch/common/official_v20.ipynb').read_bytes()).hexdigest()==V20
    A=json.loads((R/'run/report.json').read_text());J=json.loads((R/'joint/report.json').read_text())
    E=json.loads((R/'ends_final/report.json').read_text())
    w=[q for q in A['all'] if max(x[1] for x in q['clips'])>=242]
    tags=len(A['all']);assert tags==A['tags']==1008
    f=[]
    for r in A['all'][::21]+w:
        x,y=r['bands'];u,v=r['phase'];h,k=r['hand']
        C,p,q=core(L,x,y);Y,_=leg(L,x,p,u,h);Z,_=leg(L,y,q,v,k)
        z=flow(Y,transpose(Z));assert r['corner_deletions']==z
        assert all(len(C)+len(Y)+len(Z)-z==s[0] for s in r['clips'])
        f.append(z)
    b={}
    for m,k in A['bests'].items():
        r=audit(R/'run'/k['path'],L);assert r['n']==k['n'];b[m]=r
    for m,o in [('joint',J),('ends_final',E)]:
        k=o['best'];p=R/m/k.get('path',k['file']);r=audit(p,L);b[m]=r
    assert max(r['n'] for r in b.values())<242
    sha={m:hashlib.sha256((R/m/'report.json').read_bytes()).hexdigest() for m in ('run','joint','ends_final')}
    own={n:float(np.ptp(verts(np.array(p,float)).reshape(-1,2),axis=0).max())
        for n,p in groups((Path('submissions/submission_13.csv') if Path('submissions/submission_13.csv').exists() else Path('submission_13.csv'))) if n in (237,238,241)}
    wtl=[sum(np.sign(r['actual']['shared_elbow']-r['actual']['matched_split'])==j for r in A['matches'])
          for j in (1,0,-1)]
    result=dict(report_sha=sha,wholly_verified=b,own_references=own,
                independent_cut_replays=len(f),tags=A['tags'],matched_candidates=A['prototype_count'],
                paired_win_tie_loss=list(map(int,wtl)),initial_fixed_upper=max(h[1] for q in A['all'] for h in q['clips']),
                initial_fixed_caps=collections.Counter(max(h[1] for h in q['clips']) for q in A['all']),
                joint_optimal=sum(r['status']==0 for r in J['records']),
                joint_bounds=[min(r['cap'] for r in J['records']),max(r['cap'] for r in J['records'])],
                ends=[dict(mode=r['mode'],cap=r['cap'],physical=r['physical']) for r in E['records']])
    (R/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(dict(pairs=wtl,initial_fixed_upper=result['initial_fixed_upper'],count=len(E['records']),end_cap=max(x['cap'] for x in E['records'])),flush=True)

if __name__=='__main__':main()
