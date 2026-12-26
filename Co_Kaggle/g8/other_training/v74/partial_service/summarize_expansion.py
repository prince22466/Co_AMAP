"""Aggregate frozen extension panel (no raw step-level export)."""
import argparse,json
from pathlib import Path
import numpy as np
from compare import pair,TERMS
import v73_metrics as M
CASES=('tr-count02','tr-count03','tr-count06','tr-count08','tr-count09')
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 rows=[];diag={}
 for c in CASES:
  b=a.root/'joint'/f'{c}.json';d=a.root/'hurdle'/f'{c}.json'
  r=pair(b,d);rows.append(r)
  z=M.read(d);diag[c]={k:v for k,v in z['planner_diagnostics'].items() if k.startswith('allocation_')}
 m0={k:float(np.mean([r['baseline'][k] for r in rows])) for k in TERMS};m1={k:float(np.mean([r['candidate'][k] for r in rows])) for k in TERMS}
 results=dict(scope="Frozen five-case known FIT expansion; previously exposed to prior research, not a heldout test",protocol_sha256=M.sha(Path(__file__).with_name('expansion_protocol.json')),baseline=m0,candidate=m1,relative_pct={k:100*(m1[k]/m0[k]-1) for k in TERMS},strict_better_cases=sum(r['passes_joint'] for r in rows),exact_no_op_cases=sum(r['changed']==0 and r['baseline']==r['candidate'] for r in rows),changed_actions=sum(r['changed'] for r in rows),strict_tail_failures=sum(r['tail_failures'] for r in rows),new_gt2=sum(r['material_tails']['absolute']['new_crossing_gt_2_K'] for r in rows),max_pair_increase_K=max(r['material_tails']['absolute']['maximum_increase_K'] for r in rows),diagnostics=diag,pairs=rows)
 M.write(a.out,results);print(json.dumps({k:v for k,v in results.items() if k!='pairs'},indent=2))
if __name__=='__main__':main()
