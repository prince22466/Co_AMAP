"""Replay-only parity of old and cleaned compact controllers.

Run each in a separate process with no shared dynamic module aliases. Each
uses the same archived public observations, never score or hidden labels.
Outputs hashes of action vectors; no raw observations are published.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
p=Path(__file__).resolve().parent
r=p.parent;root=r.parent.parent
sys.path.insert(0,str(root/'repo'))
from Co_Kaggle.g8.rl.common.simulator import load_controller,validate_action
parser=argparse.ArgumentParser()
parser.add_argument('notebook',type=Path);parser.add_argument('receipt',type=Path)
parser.add_argument('--steps',type=int,default=4109)
args=parser.parse_args()
meta=json.loads((root/'delayed/meta.json').read_text())
spec={k:SimpleNamespace(shape=(meta['n_'+k],))for k in ('continuous_action','discrete_action')}
controller=load_controller(81,path=args.notebook);actor=controller(meta,spec)
digest=hashlib.sha256();ticks=0;t=time.monotonic()
with (r/'round4/lp_open_risk_4109/trace.jsonl').open() as f:
    for i,line in enumerate(f):
        if i>=args.steps:break
        row=json.loads(line)
        action=validate_action(actor.get_action(np.asarray(row['public_obs'],np.float32)),spec)
        digest.update(action['continuous_action'].tobytes());digest.update(action['discrete_action'].tobytes());ticks+=1
        if ticks%576==0:print('step',ticks,flush=True)
assert ticks==args.steps
receipt={'steps':ticks,'action_sha256':digest.hexdigest(),'wall_seconds':time.monotonic()-t,'notebook_sha256':hashlib.sha256(args.notebook.read_bytes()).hexdigest(),'scope':'public observation replay, not closed-loop simulation'}
args.receipt.write_text(json.dumps(receipt,indent=2)+'\n')
print(receipt,flush=True)
