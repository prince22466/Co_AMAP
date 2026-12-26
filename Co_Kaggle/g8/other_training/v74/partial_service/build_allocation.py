import argparse,hashlib,json
from pathlib import Path
HERE=Path(__file__).parent
PARENT='9ec676c9821a48e0c33fcf4c4333aa22180df972fad208c897e09c9a7b2ed8ee'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=argparse.ArgumentParser();p.add_argument('--parent',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
assert sha(a.parent)==PARENT
nb=json.loads(a.parent.read_bytes());c=[x for x in nb['cells'] if x['cell_type']=='code' and 'class V72TrajectoryBackend' in ''.join(x['source'])];assert len(c)==1
old=''.join(c[0]['source'])
new=old+'\n\n'+(HERE/'allocation_probability.py').read_text()+'\n'+(HERE/'allocation_overlay.py').read_text()
compile(new,'<allocation>','exec');c[0]['source']=new.splitlines(keepends=True)
nb['cells'][0]['source']=['# V74 partial-air allocation development experiment\n','Not performance-qualified.\n']
a.out.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n')
a.out.with_suffix('.build.json').write_text(json.dumps(dict(parent=PARENT,mode='allocation',notebook_sha256=sha(a.out),source_sha256={k:sha(HERE/k) for k in ('allocation_probability.py','allocation_overlay.py','allocation_protocol.json')}),indent=2)+'\n')
