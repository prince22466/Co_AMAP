"""Verify clean+review V73 actual replays against existing exact canonical receipts.
No private room or individual-step traces are exported; only aggregate hashes and parity facts.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
ORIGINAL='fad90ee364ac35ef9a73a31cf62d03eea8a44a9da67902b1cb5e83ee34640ae2'
CASES=tuple('tr-count%02d'%j for j in range(1,10))
FIELDS=('active_target_steps','actual_label_timeline_verified','first_intent_step','intent_positive_room_steps','intent_supported_steps','issued_tank_checks','local_step_receipts','maximum_complete_history_days','meters','metrics','native_archive_action_checks','observation_sha256','own_history_action_checks','own_history_previous_checks','planner_diagnostics','prereg_sha256','source_pins','steps','steps_with_outstanding','steps_with_storage_fault','terminal','v72_diagnostics')
def digest(p):
 return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main(original,reviewed,notebook):
  pin=digest(notebook);rows={}
  for c in CASES:
    b=original/f'result-{c}-v73.json';a=reviewed/f'{c}.json'
    if not b.exists():b=original/f'{c}.json'
    x,y=json.loads(b.read_bytes()),json.loads(a.read_bytes())
    assert x['notebook_sha256']==ORIGINAL and y['notebook_sha256']==pin and x['case']==y['case']==c and x['steps']==y['steps']==2592
    checks={k:x[k]==y[k] for k in FIELDS}
    with np.load(b.with_suffix('.private-npz.npz'),allow_pickle=False) as n,np.load(a.with_suffix('.private-npz.npz'),allow_pickle=False) as m:
      checks['all_room_outcome_arrays_identical']=set(n.files)==set(m.files) and all(np.array_equal(n[k],m[k]) for k in n.files)
    assert all(checks.values()),(c,[k for k,v in checks.items() if not v])
    rows[c]=dict(steps=y['steps'],checks=checks,action_sha256=y['metrics']['action_sha256'],reward_sha256=y['metrics']['reward_sha256'],observation_sha256=y['observation_sha256'],occupancy_and_time_sha256=y['metrics']['occupancy_and_time_sha256'],source_capture_sha256=y['source_pins']['capture_sha256'],selected_history_checks=y['own_history_action_checks'],issued_tank_checks=y['issued_tank_checks'],target_steps=y['active_target_steps'],loss=y['metrics']['loss'])
  return dict(scope='Nine known FIT actual physical simulations only. Valid metadata, exact original and reviewed controller paired. No held-out performance claim.',original_sha256=ORIGINAL,reviewed_sha256=pin,steps=sum(v['steps'] for v in rows.values()),target_steps=sum(v['target_steps'] for v in rows.values()),all_exact=True,cases=rows)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--original',required=True,type=Path);p.add_argument('--reviewed',required=True,type=Path);p.add_argument('--notebook',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 r=main(a.original,a.reviewed,a.notebook);a.out.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n');print({k:v for k,v in r.items() if k!='cases'})
