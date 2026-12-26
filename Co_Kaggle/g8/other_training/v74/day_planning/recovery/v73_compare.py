import os,sys,json
from pathlib import Path
import numpy as np
D=Path(__file__).parent
sys.path.insert(0,os.environ['RECOVERY_HARNESS'])
from compare import pair,TERMS
base=Path(os.environ['RECOVERY_V73_RESULTS'])
def get(arm):
 cases={}
 for p in (D/arm).glob('tr-count??.json'):
  r=pair(base/f'result-{p.stem}-v73.json',p);assert r['baseline_sha256']=='fad90ee364ac35ef9a73a31cf62d03eea8a44a9da67902b1cb5e83ee34640ae2'
  cases[p.stem]={k:r[k] for k in ('case','baseline','candidate','relative_pct','changed','tail_failures','no_added_faults','passes_joint','baseline_sha256','candidate_sha256','reward_sha256','action_sha256')}
  cases[p.stem]['new_gt2']=r['material_tails']['absolute']['new_crossing_gt_2_K'];cases[p.stem]['new_gt5']=r['material_tails']['absolute']['new_crossing_gt_5_K']
 def panel(cs):
  old={k:float(np.mean([r['baseline'][k] for r in cs])) for k in TERMS};new={k:float(np.mean([r['candidate'][k] for r in cs])) for k in TERMS}
  return dict(n=len(cs),baseline=old,candidate=new,relative_pct={k:100.*(new[k]/old[k]-1.) for k in TERMS},strict_failures=sum(z['tail_failures'] for z in cs),passes_joint=sum(z['passes_joint'] for z in cs),new_gt2=sum(z['new_gt2'] for z in cs),new_gt5=sum(z['new_gt5'] for z in cs))
 pri=[r for c,r in cases.items() if c in ['tr-count01','tr-count04','tr-count05','tr-count07']]
 return dict(primary=panel(pri) if pri else {},all=panel(list(cases.values())) if cases else {},cases=cases)
if __name__=='__main__':
 out={a:get(a) for a in ('interval','wait','post')};(D/'v73-comparison.json').write_text(json.dumps(out,indent=2,sort_keys=True));print(out['interval']['primary'])
