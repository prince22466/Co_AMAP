"""Compare four locally rerun review-hardening arms to original V73 receipts.

Inputs include private local simulator traces. Output contains only aggregate
counts, digests and parity booleans; never publish the input traces.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

CASES=('tr-count01','tr-count04','tr-count05','tr-count07')
BEFORE='41093e61a6dc723dc0411dc8e23f5ef6dbe6904d361aa27de71f34a40773140b'

def main(original, reviewed, notebook):
    after=hashlib.sha256(notebook.read_bytes()).hexdigest()
    checks={}
    for case in CASES:
        old=original/f'result-{case}-v73.json'
        # Accept the standard benchmark output name and the shorter case name.
        new=reviewed/f'result-{case}-v73.json'
        if not new.exists():new=reviewed/f'{case}.json'
        a,b=(json.loads(p.read_bytes()) for p in (old,new))
        if a['notebook_sha256']!=BEFORE or b['notebook_sha256']!=after or a['case']!=b['case'] or b['case']!=case:
            raise ValueError(f'{case}: notebook or case identity mismatch')
        if a['steps']!=2592 or a['steps']!=b['steps']:raise ValueError(f'{case}: length mismatch')
        excepts={'notebook_sha256','elapsed_s'}
        keys=(set(a)|set(b))-excepts
        diffs=[k for k in sorted(keys) if k not in a or k not in b or a[k]!=b[k]]
        room_ok=False
        with np.load(old.with_suffix('.private-npz.npz'),allow_pickle=False) as x,np.load(new.with_suffix('.private-npz.npz'),allow_pickle=False) as y:
            room_ok=set(x.files)==set(y.files) and all(np.array_equal(x[k],y[k]) for k in x)
        checks[case]=dict(steps=b['steps'],target_steps=b['active_target_steps'],
            action_sha256=b['metrics']['action_sha256'],reward_sha256=b['metrics']['reward_sha256'],
            observation_sha256=b['observation_sha256'],all_room_and_occupancy_trace_values_identical=bool(room_ok),
            identical_actions_and_rewards=all(a['metrics'][k]==b['metrics'][k] for k in ('action_sha256','reward_sha256')),
            differing_receipt_fields=diffs,all_observations_metrics_diagnostics_step_receipts_identical=not diffs,
            reviewed_capture_sha256=b['source_pins']['capture_sha256'])
    ok=all(not r['differing_receipt_fields'] and r['all_room_and_occupancy_trace_values_identical'] for r in checks.values())
    return dict(historical_notebook_sha256=BEFORE,reviewed_notebook_sha256=after,cases=checks,
        steps=sum(r['steps'] for r in checks.values()),target_steps=sum(r['target_steps'] for r in checks.values()),
        all_identical=ok,scope='Four previously used 9-day FIT cases. Physical simulator rerun; no new/held-out evidence. Source SHA and wall time intentionally differ.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('original','reviewed','notebook'):p.add_argument('--'+k,type=Path,required=True)
    r=main(**vars(p.parse_args()));print(json.dumps(r,sort_keys=True,indent=2))
    raise SystemExit(0 if r['all_identical'] else 1)
