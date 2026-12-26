"""Aggregate-only comparison of V74 actual nine-day FIT arms."""
import argparse, json
from pathlib import Path
import numpy as np
from tail_detail import detail, verify_tail_metric
import v73_metrics as M
CASES=('tr-count01','tr-count04','tr-count05','tr-count07')
TERMS=('loss','energy','carbon','comfort')
def pair(base,cand):
    a,b=M.read(base),M.read(cand)
    assert a['case']==b['case'] and a['steps']==b['steps']==2592
    assert a['source_pins']==b['source_pins']
    assert a['actual_label_timeline_verified'] and b['actual_label_timeline_verified']
    assert a['metrics']['occupancy_and_time_sha256']==b['metrics']['occupancy_and_time_sha256']
    with np.load(Path(base).with_suffix('.private-npz.npz'),allow_pickle=False) as x,np.load(Path(cand).with_suffix('.private-npz.npz'),allow_pickle=False) as y:
        assert np.array_equal(x['room_names'],y['room_names'])
        B,O=x['rooms'],y['rooms']
        assert np.array_equal(B[:,:,[0,2,3]],O[:,:,[0,2,3]])
        assert np.isfinite(B).all() and np.isfinite(O).all()
        d={k:detail(B,O,slice(None),k) for k in ('cold','hot','absolute')}
        verify_tail_metric(d,b['metrics']['room_tail'])
    rows=list(zip(a['local_step_receipts'],b['local_step_receipts']))
    assert len(rows)==2592
    changed=sum(x['action']!=y['action'] for x,y in rows)
    faults=all(not(y['storage_fault'] and not x['storage_fault']) and not(y['outstanding'] and not x['outstanding']) for x,y in rows)
    at,bt=({k:z['metrics'][k] for k in TERMS} for z in (a,b))
    tail_fail=M.tails_no_worse(b['metrics'],a['metrics'])
    gate=(changed>0 and faults and not tail_fail and bt['loss']<at['loss'] and all(bt[k]<=at[k] for k in TERMS[1:]))
    return dict(case=a['case'],baseline=at,candidate=bt,relative_pct={k:100*(bt[k]/at[k]-1) if at[k] else None for k in TERMS},baseline_meters=a['meters'],candidate_meters=b['meters'],changed=changed,no_added_faults=faults,tail_failures=len(tail_fail),material_tails=d,passes_joint=gate,candidate_sha256=b['notebook_sha256'],baseline_sha256=a['notebook_sha256'],action_sha256=b['metrics']['action_sha256'],reward_sha256=b['metrics']['reward_sha256'])
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--v73',required=True,type=Path);p.add_argument('--v72',required=True,type=Path);p.add_argument('--candidate-dir',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--candidate-format',default='{case}.json');args=p.parse_args()
    pairs={}
    for arm,base,fmt in [('v73',args.v73,'{case}.json'),('v72',args.v72,'result-{case}-v72.json')]:
        allp=[pair(base/fmt.format(case=c),args.candidate_dir/args.candidate_format.format(case=c)) for c in CASES]
        vals={k:float(np.mean([r['baseline'][k] for r in allp])) for k in TERMS};new={k:float(np.mean([r['candidate'][k] for r in allp])) for k in TERMS}
        pairs[arm]=dict(baseline=vals,candidate=new,relative_pct={k:100*(new[k]/vals[k]-1) if vals[k] else None for k in TERMS},qualifying_cases=sum(r['passes_joint'] for r in allp),tail_failures=sum(r['tail_failures'] for r in allp),changed_actions=sum(r['changed'] for r in allp),maximum_pair_deterioration_K=max(r['material_tails']['absolute']['maximum_increase_K'] for r in allp),new_severe_crossings=sum(r['material_tails']['absolute']['new_crossing_gt_2_K'] for r in allp),pairs=allp)
    M.write(args.out,pairs)
    print(json.dumps({arm:{k:v for k,v in o.items() if k!='pairs'} for arm,o in pairs.items()},indent=2))
if __name__=='__main__':main()
