"""Read-only rejection-stage instrumentation of the exact allocation candidate."""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--parent',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(a.parent)=='5f526b2cd4a62656aeba90d5dd1ccc04eb5cb73ebc5049b1209b4a7d99e0232b'
nb=json.loads(a.parent.read_bytes());c=[x for x in nb['cells'] if x['cell_type']=='code' and 'class V72TrajectoryBackend' in ''.join(x['source'])];assert len(c)==1
s=''.join(c[0]['source'])
needle="""            g=np.isfinite(scores)&np.isfinite(resources).all(axis=1)
            g&=np.all(resources<=resources[0]+1e-12,axis=1)
            g&=np.all(cold<=cold[0]+1e-10,axis=(1,2,3))
            g&=np.all(hot<=hot[0]+1e-10,axis=(1,2,3))
            g&=scores<scores[0]*(1.-self.min_gain_frac)-1e-8
            g[0]=False"""
replacement="""            # Read-only independent and sequential rejection counts.
            checks=(('finite',np.isfinite(scores)&np.isfinite(resources).all(axis=1)),
                    ('resources',np.all(resources<=resources[0]+1e-12,axis=1)),
                    ('cold',np.all(cold<=cold[0]+1e-10,axis=(1,2,3))),
                    ('hot',np.all(hot<=hot[0]+1e-10,axis=(1,2,3))),
                    ('gain',scores<scores[0]*(1.-self.min_gain_frac)-1e-8))
            g=np.ones(len(scores),bool);g[0]=False
            for name,check in checks:
                self._v73_note('allocation_independent_fail_'+name,np.count_nonzero(~check[1:]))
                self._v73_note('allocation_sequential_fail_'+name,np.count_nonzero(g&~check))
                g&=check
            g[0]=False"""
assert s.count(needle)==1
new=s.replace(needle,replacement)
compile(new,'<audit-only>','exec');c[0]['source']=new.splitlines(keepends=True)
a.out.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n')
a.out.with_suffix('.build.json').write_text(json.dumps(dict(parent=sha(a.parent),notebook_sha256=sha(a.out),scope='read-only stage counters, verify action/reward parity'),indent=2)+'\n')
