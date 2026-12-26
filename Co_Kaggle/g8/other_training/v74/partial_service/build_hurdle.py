"""Diagnostic positive-only gain ablation, exact allocation candidate."""
import argparse,hashlib,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(a.parent)=='5f526b2cd4a62656aeba90d5dd1ccc04eb5cb73ebc5049b1209b4a7d99e0232b'
nb=json.loads(a.parent.read_bytes());c=[x for x in nb['cells'] if x['cell_type']=='code' and 'class V72TrajectoryBackend' in ''.join(x['source'])];assert len(c)==1
s=''.join(c[0]['source'])
needle='            g&=scores<scores[0]*(1.-self.min_gain_frac)-1e-8\n            g[0]=False'
replacement="""            positive=scores<scores[0]-1e-8
            old_hurdle=scores<scores[0]*(1.-self.min_gain_frac)-1e-8
            self._v73_note('allocation_positive_gain',np.count_nonzero(g[1:]&positive[1:]))
            self._v73_note('allocation_positive_below_hurdle',np.count_nonzero(g[1:]&positive[1:]&~old_hurdle[1:]))
            g&=positive
            g[0]=False"""
assert s.count(needle)==1
n=s.replace(needle,replacement)
compile(n,'<hurdle ablation>','exec');c[0]['source']=n.splitlines(keepends=True)
nb['cells'][0]['source']=['# V74 direct partial-service fixed-gain ablation\n','Not performance-qualified.\n']
a.out.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n')
a.out.with_suffix('.build.json').write_text(json.dumps(dict(parent=sha(a.parent),mode='hurdle',notebook_sha256=sha(a.out),protocol_sha256=sha(Path(__file__).with_name('hurdle_protocol.json'))),indent=2)+'\n')
