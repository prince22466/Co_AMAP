"""Deterministically append causal V73 to exact canonical merged V72."""
from pathlib import Path
import argparse
import hashlib
import json
HERE=Path(__file__).resolve().parent
PARENT='0c0436e791a7d23452d10090f223e0c682b53b0923854032c5e9419dbbd69df5'
PROTO='e5382204dc64450a56b93bfe015286189b962ba8c11b2a6b62392d8b8c31687b'
JOINT='08d07291cd31c61a0436fc5d521244e1e2817db628e7fca884cc98adbeea4986'
SOFT='4fcb00bdb3277d3efac42848b49a3fd27f2d34ca32125049903348a416db6d5b'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def req(ok,msg):
    if not ok:raise ValueError(msg)
def render(parent,enabled=True):
    req(sha(parent)==PARENT,'wrong canonical merged V72')
    req(sha(HERE/'protocol.json')==PROTO and sha(HERE/'joint_protocol.json')==JOINT
        and sha(HERE/'soft_protocol.json')==SOFT,'registration changed')
    cal=json.loads((HERE/'calibration.json').read_text());jcal=json.loads((HERE/'joint_calibration.json').read_text())
    req(cal['protocol_sha256']==PROTO and jcal['protocol_sha256']==JOINT
        and cal['selected_threshold'] is None and jcal['selected_threshold'] is None,
        'soft branch is only registered when both hard gates fail')
    req(cal['profile_source_sha256']==jcal['profile_source_sha256']==sha(HERE/'causal_profile.py'),'profile source differs')
    nb=json.loads(parent.read_bytes());code=[c for c in nb['cells'] if c['cell_type']=='code' and 'class V72TrajectoryBackend' in ''.join(c['source'])]
    req(len(code)==1,'wrong notebook controller cell')
    old=''.join(code[0]['source'])
    anchor='''        low, high = self.targets(baseline, now, soon, readings[2])

        continuous, discrete = baseline._make_idle_actions()'''
    new='''        low, high = self.targets(baseline, now, soon, readings[2])
        if hasattr(self, "_v73_plan_targets"):
            low, high = self._v73_plan_targets(baseline, now, soon, readings[2], low, high, current, idle)

        continuous, discrete = baseline._make_idle_actions()'''
    req(old.count(anchor)==1,'native post-target hook changed')
    overlay=(HERE/'planner_overlay.py').read_text()
    req(overlay.count('V73_PLANNER_ENABLED=True')==1,'wrong planner activation flag')
    overlay=overlay.replace('V73_PLANNER_ENABLED=True',f'V73_PLANNER_ENABLED={enabled!r}')
    src=old.replace(anchor,new)+'\n\n'+(HERE/'causal_profile.py').read_text()+'\n\n'+overlay
    compile(src,'<v73-causal-planner>','exec')
    code[0]['source']=src.splitlines(keepends=True)
    md='''# Version 73 · Causal forecast-conditioned readiness (research only)

Standalone candidate on exact merged V72 and corrected V71 storage transaction.
Prior-only and strengthened +60-minute positive hard arrival thresholds failed FIT precision.
Default is the distinct prospectively registered bounded soft in-service readiness layer.
Uses only prior completed V72 posterior days and same-step causal V72 forecast,
never true future occupancy, weather, reward, action labels or a hidden oracle.
No expanded vacancy admission or new early-start/service switch. No learned RL residual,
no claimed global 288-step optimized day plan or inherited oracle score.
See other_training/v73 research records and actual paired simulator receipt before use.
'''
    nb['cells'][0]['source']=md.splitlines(keepends=True)
    for c in nb['cells']:
        if c['cell_type']=='code':
            c['outputs']=[];c['execution_count']=None
    output=json.dumps(nb).encode()
    pins={k:sha(HERE/k) for k in ('protocol.json','joint_protocol.json','soft_protocol.json','calibration.json','joint_calibration.json','causal_profile.py','planner_overlay.py','build_notebook.py')}
    return output,dict(parent_v72_sha256=PARENT,enabled=bool(enabled),planner_mode='soft_existing_service',
        hard_arrival_threshold=None,source_hashes=pins,notebook_sha256=hashlib.sha256(output).hexdigest(),
        source_scope='One native post-target hook plus pure causal profile and subclass. No training data/oracle tape embedded.')
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('--parent',required=True,type=Path);q.add_argument('--out',required=True,type=Path);q.add_argument('--disabled',action='store_true');a=q.parse_args()
    raw,meta=render(a.parent,not a.disabled);a.out.write_bytes(raw);a.out.with_suffix('.build.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
    print(json.dumps(meta,indent=2))
if __name__=='__main__':main()
