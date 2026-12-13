"""Audit physical controls, including arbitrary-angle center motion in the full W=8 box."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from .certificate import check
from .refill import axis,STEPS,check_pose,disk_bound,V20
from ..ultra_58_crossweave.receipt import audit
from autoresearch.common.geometry import groups

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def run(root):
    assert sha(Path('autoresearch/common/official_v20.ipynb'))==V20
    receipt=root/'physical/receipt.json'
    A=json.loads(receipt.read_bytes())
    proof=check()
    assert json.loads(json.dumps(proof))==json.loads((root/'bound.json').read_bytes())==A['proof']
    out={'v20':V20,'bound_sha':sha(root/'bound.json'),'refill_sha':sha(receipt),
         'polynomial_count':proof['polynomials'],'controls':[]}
    assert len(A['physical'])==4
    for v in A['physical']:
        assert [tuple(x['profile']) for x in v['rows']]==list(STEPS)
        assert v['best_count']==max(r['n'] for r in v['rows'])<55
    out['offers']=sum(r['offers'] for v in A['physical'] for r in v['rows'])
    for p in sorted((root/'physical').glob('*/*/*.csv')):
        W=float(p.parent.parent.name.split('_')[0])
        [(n,raw)]=list(groups(p))
        P=np.asarray(raw,float);R=audit(p,W);x=check_pose(P,W)
        assert n==x['n']==R['n'] and R['side']<W
        [(a,j)]=[(a,j) for j,a in enumerate(STEPS) if np.array_equal(P[:42],axis(a,W))]
        rec={'file':str(p.relative_to(root)),'sha':sha(p),'profile':a,'n':n,'side':R['side'],
             'min_sat':min(q['sat'] for q in R['routes'].values()),'all_four':len(R['routes'])==4}
        assert rec['all_four']
        if n==54:rec['any_rotation_box_8']=disk_bound(p,8.)
        out['controls'].append(rec)
    assert len(out['controls'])==8
    assert sum(r['n']==54 for r in out['controls'])==3
    return out
if __name__=='__main__':
    root=Path(sys.argv[1])
    out=run(root)
    (root/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['offers'],len(out['controls']),sha(root/'audit.json'))

