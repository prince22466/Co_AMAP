"""Upper limit on a comfort-only mechanism after its first actual intervention.
No optimization or deployment; all data read by post-action scorer only."""
from pathlib import Path
import numpy as np,json,argparse
cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--parent-dir',type=Path,required=True);cli.add_argument('--candidate-dir',type=Path,required=True);cli.add_argument('--output',type=Path,required=True);args=cli.parse_args()
rows=[]
for p in sorted(args.candidate_dir.glob('tr-count0*.json')):
 b=args.parent_dir/p.name
 a=json.loads(b.read_bytes());c=json.loads(p.read_bytes())
 x=np.load(b.with_suffix('.private-npz.npz'))['rooms']
 n,T,lo,hi=x.transpose(2,0,1);dev=np.maximum.reduce([lo-T,T-hi,np.zeros_like(T)])/5.
 score=(.6*n/np.maximum(n.sum(1,keepdims=True),1e-12)*np.where(dev<=1.,dev,1.+(dev-1.)**2)).sum(1)
 assert np.isclose(score.mean(),a['metrics']['comfort'],atol=1.e-9,rtol=1e-6)
 diff=[j for j,(b,u) in enumerate(zip(a['local_step_receipts'],c['local_step_receipts'])) if b['action']!=u['action']]
 first=int(diff[0]) if diff else len(x)
 ready=c['first_intent_step']
 rows.append(dict(case=p.stem,first_changed_action=first,first_valid_history=ready,baseline_L=a['metrics']['loss'],baseline_D=score.mean(),
     D_after_first_changed_action=score[first:].sum()/len(score),D_after_first_valid_history=score[ready:].sum()/len(score)))
print(rows)
d={k:float(np.mean([r[k] for r in rows])) for k in ('baseline_L','baseline_D','D_after_first_changed_action','D_after_first_valid_history')}
d['maximum_pct_L_saved_by_D_alone_after_first_history']=100*d['D_after_first_valid_history']/d['baseline_L']
d['maximum_pct_L_saved_by_D_alone_after_first_changed_action']=100*d['D_after_first_changed_action']/d['baseline_L']
print(d)
args.output.write_text(json.dumps(dict(equal_case=d,by_case=rows),indent=2)+'\n')
