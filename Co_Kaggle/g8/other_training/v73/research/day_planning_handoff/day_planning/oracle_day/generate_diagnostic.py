"""Generate passive local temperature telemetry from exact original pilot."""
from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent
src=HERE/'pilot.py';original=src.read_bytes()
registered=json.loads((HERE/'aggregate.json').read_text())['source_hashes']['pilot.py']
if hashlib.sha256(original).hexdigest()!=registered:raise ValueError('original pilot source changed')
s=original.decode()
old='    step_receipts=[];buffer=[];prefix=hashlib.sha256();obsh=hashlib.sha256()'
new='    step_receipts=[];room_rows=[];buffer=[];prefix=hashlib.sha256();obsh=hashlib.sha256()'
if s.count(old)!=1:raise ValueError('receipt site changed')
s=s.replace(old,new)
old="                actual=np.array([zones[z][0] for z in names])"
new="                actual=np.array([zones[z][0] for z in names])\n                room_rows.append(np.array([zones[z] for z in names],dtype=float))"
if s.count(old)!=1:raise ValueError('actual room site changed')
s=s.replace(old,new)
old='    lens={'
new="    np.savez_compressed(args.out.with_suffix('.private-npz'),rooms=np.stack(room_rows),room_names=np.asarray(names))\n    lens={"
if s.count(old)!=1:raise ValueError('final site changed')
s=s.replace(old,new)
(HERE/'diagnostic_replay.py').write_text(s)
