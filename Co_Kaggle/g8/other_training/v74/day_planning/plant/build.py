"""Build the pinned whole-day SAT policy or its single-charge diagnostic."""
import argparse,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('parent',type=Path);p.add_argument('out',type=Path);p.add_argument('--single',action='store_true');a=p.parse_args()
assert hashlib.sha256(a.parent.read_bytes()).hexdigest()=='fc9c3764d29e400d46b7c1b93d84b92e0323c19497baf16eab2b4bd9efb90fe9'
n=json.loads(a.parent.read_bytes());c=[x for x in n['cells'] if 'class V72TrajectoryBackend' in ''.join(x['source'])];assert len(c)==1
s=Path(__file__).with_name('overlay.py').read_text()
if a.single:
    s=s.replace("if value.max()<=0:self._v73_note('plant_no_dominating_slot');return native", "if value.max()<=0:self._v73_note('plant_no_dominating_slot');return native\n            if getattr(self,'_plant_once_used',False):return native").replace('continuous[unit[\'supply\']]=encoded;b.reserved', 'self._plant_once_used=True\n            continuous[unit[\'supply\']]=encoded;b.reserved')
source=''.join(c[0]['source'])+'\n'+s;compile(source,'<plant scheduler>','exec');c[0]['source']=source.splitlines(keepends=True)
a.out.write_text(json.dumps(n,indent=1,ensure_ascii=False)+'\n');print(hashlib.sha256(a.out.read_bytes()).hexdigest())
