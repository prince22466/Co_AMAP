from pathlib import Path
import json
D=Path(__file__).parent;(D/'post').mkdir(exist_ok=True)
o=(D/'overlay.py').read_text();i=o.index('    def _pre_recovery_targets');j=o.index('    def _v73_plan_targets',i);post=o[:i]+o[j:]
for f in (D/'both').glob('*.ipynb'):
 d=json.loads(f.read_text());s=''.join(d['cells'][1]['source']);assert s.count(o)==1;s=s.replace(o,post);compile(s,'candidate','exec');d['cells'][1]['source']=s.splitlines(keepends=True);(D/'post'/f.name).write_text(json.dumps(d)+'\n')
