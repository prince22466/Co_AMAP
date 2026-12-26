"""Append exact frozen room opening planner to exact cross-fit recovery notebook."""
import argparse,hashlib,json
from pathlib import Path
H=Path(__file__).parent
sha=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--recovery',type=Path,required=True);p.add_argument('--room-overlay',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
r=json.loads((H/'interval_deadline_protocol.json').read_text())
assert sha(a.recovery) in r['recovery_models'].values() and sha(a.room_overlay)==r['room_overlay_sha256']
nb=json.loads(a.recovery.read_bytes());c=[x for x in nb['cells'] if x['cell_type']=='code' and 'class V72TrajectoryBackend' in ''.join(x['source'])];assert len(c)==1
source=''.join(c[0]['source'])
assert 'DAYRX_POST=True' in source and 'event_aligned_role' not in source
new=source+'\n\n'+a.room_overlay.read_text()
compile(new,'<fusion>','exec');c[0]['source']=new.splitlines(keepends=True)
nb['cells'][0]['source']=['# V74 causal recovery × V72 first-room planner diagnostic\n','Cross-fit development research, not a qualified controller.\n']
a.out.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n')
a.out.with_suffix('.build.json').write_text(json.dumps(dict(recovery_sha256=sha(a.recovery),room_overlay_sha256=sha(a.room_overlay),notebook_sha256=sha(a.out),protocol_sha256=sha(H/'interval_deadline_protocol.json')),indent=2)+'\n')
