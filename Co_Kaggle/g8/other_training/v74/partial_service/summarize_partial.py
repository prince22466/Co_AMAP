"""Aggregate-only paired partial-service actual FIT comparisons."""
from pathlib import Path
import argparse, json, numpy as np
from compare import pair, CASES, TERMS
from tail_detail import detail
import v73_metrics as M

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--joint',required=True,type=Path);p.add_argument('--v73',required=True,type=Path);p.add_argument('--v72',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 h=Path(__file__).parent; result=dict(scope="Known FIT development only; no independent qualification",protocol_sha256=M.sha(h/'partial_protocol.json'),allocation_protocol_sha256=M.sha(h/'allocation_protocol.json'),hurdle_protocol_sha256=M.sha(h/'hurdle_protocol.json'),variants={})
 for mode in ('one_step','two_step','allocation','hurdle'):
    comparisons={};diag={}
    for c in CASES:
      q=M.read(h/mode/f'{c}.json');diag[c]={k:v for k,v in q['planner_diagnostics'].items() if k.startswith(('partial_','allocation_')) or k=='v74_service_changes'}
    for baseline,base,fmt in [('joint_r3',a.joint,'{case}.json'),('v73',a.v73,'{case}.json'),('v72',a.v72,'result-{case}-v72.json')]:
      rows=[pair(base/fmt.format(case=c),h/mode/f'{c}.json') for c in CASES]
      m0={k:float(np.mean([r['baseline'][k] for r in rows])) for k in TERMS};m1={k:float(np.mean([r['candidate'][k] for r in rows])) for k in TERMS}
      # Isolate diagnosed two specific actual occupied-room readings using
      # matched exogenous count and room ordering; evaluator-only diagnostic.
      with np.load(base/fmt.format(case='tr-count04').replace('.json','.private-npz.npz'),allow_pickle=False) as b,np.load(h/mode/'tr-count04.private-npz.npz',allow_pickle=False) as f:
        assert np.array_equal(b['room_names'],f['room_names']) and np.array_equal(b['rooms'][:,:,[0,2,3]],f['rooms'][:,:,[0,2,3]])
        checkpoints=[dict(decision=t,room_index=6,actual_occupancy=float(f['rooms'][t,6,0]),baseline_K=float(b['rooms'][t,6,1]),candidate_K=float(f['rooms'][t,6,1])) for t in (2328,2329)]
      comparisons[baseline]=dict(baseline=m0,candidate=m1,relative_pct={k:100*(m1[k]/m0[k]-1) for k in TERMS},qualified_cases=sum(r['passes_joint'] for r in rows),changed_actions=sum(r['changed'] for r in rows),strict_tail_failures=sum(r['tail_failures'] for r in rows),new_gt2=sum(r['material_tails']['absolute']['new_crossing_gt_2_K'] for r in rows),max_pair_increase_K=max(r['material_tails']['absolute']['maximum_increase_K'] for r in rows),diagnosed_phoenix_checkpoints=checkpoints,pairs=(rows if baseline=='joint_r3' else [{k:r[k] for k in ('case','baseline','candidate','relative_pct','changed','no_added_faults','tail_failures','passes_joint')} for r in rows]))
    result['variants'][mode]=dict(build=M.read(h/mode/'partial.build.json'),diagnostics=diag,comparisons=comparisons)
 M.write(a.out,result)
 print(json.dumps({arm:dict(diag=v['diagnostics'],comparisons={b:{k:s for k,s in z.items() if k!='pairs'} for b,z in v['comparisons'].items()}) for arm,v in result['variants'].items()},indent=2))
if __name__=='__main__':main()
