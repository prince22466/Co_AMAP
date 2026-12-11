from pathlib import Path
import numpy as np,sys,json,hashlib
from decimal import Decimal as DD
from transfer_patch import group,verify
def main(base,o):
 load=lambda p:json.loads((o/p).read_text());A=load('audit.json');B=load('embargo.json');J=load('eval.json');wj=[load(f'model_{m}.json') for m in [0,1]];assert wj[0]['train']==wj[1]['train'] and wj[0]['heldout_lower']==wj[1]['heldout_lower'];assert not set(wj[0]['train'])&set(wj[0]['heldout_lower'])
 assert sorted(np.load(o/'training_only.npz').files)==sorted(k.replace(':','_') for k in B['representatives']);assert all(int(k.split('_')[-1])<48 for k in wj[0]['train'])
 exact={}; 
 for k in B['representatives']:
  s,n=k.split(':');b=group(base/(s+'.csv'),int(n));v=verify(b,int(n));assert v==B['lower_source_v20'][k] and all(x['reason']=='ok' for x in v.values());exact[k]=hashlib.sha256(b).hexdigest()
 for n in [50,53]:
  b=group(base/'s13.csv',n);assert verify(b,n)==J['reference_v20'][str(n)]
  rr=[x for x in J['rows'] if x['group']==str(n)];assert len(rr)==24 and len({r['k'] for r in rr})==24
  ag=J['metrics'][str(n)];means=ag['mean']
  for arm,mm in means.items():
   for name,g in mm.items():assert abs(np.mean([r['measure'][arm][name] for r in rr])-g)<1e-12
  verdict=all(means['coupled'][m]<means['shuffled'][m] for m in ['angle_rmse','center_rmse','true_violation_loss']) and all(means['coupled']['true_violation_loss']<means[k]['true_violation_loss'] for k in ['identity','geometry'])
  assert verdict==ag['strict_restoration_admission']
 assert J['controls']['positive_nested_reflection_rotation_translation_padded'][0]
 v=dict(raw_lower_groups=A['raw_count'],unique_lower_groups=A['unique_count'],nested_D4_families=A['distinct_families'],surviving_templates=B['surviving_distinct_templates'],surviving_families=B['surviving_family_reps'],train_unique=len(wj[0]['train']),lower_validation_unique=len(wj[0]['heldout_lower']),larger_heldout_clean_geometries=2,lower_v20_source_hashes=exact,restoration_gate=J['gate'],all_scored_n50_n53_restorations_legal=J['restored_legal_by_direct_geometry_count'],metric_coupled_better_than_untrained_projection={n:J['metrics'][n]['paired_coupled_better']['geometry'] for n in ['50','53']})
 (o/'checks.json').write_text(json.dumps(v,indent=2));print(v['restoration_gate'],v['surviving_families'])
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
