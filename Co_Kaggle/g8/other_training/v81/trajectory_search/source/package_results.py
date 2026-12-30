import json,csv,zipfile,hashlib,os
from pathlib import Path
r=Path(__file__).parent.resolve();root=r.parent
branch_rows=[]
for family in ('branch_score','branch_score_v2'):
 for p in sorted((r/family/'branches').glob('*/*.json')):
  if p.name=='candidates.json':continue
  q=json.load(p.open());s=q.get('summary',{});branch_rows.append({'family':family,'block_start':int(p.parent.name),'candidate':p.stem,**{k:v for k,v in s.items() if isinstance(v,(int,float,str,bool))}})
fields=sorted(set(k for q in branch_rows for k in q),key=lambda k:(k not in ['family','block_start','candidate'],k))
with (r/'local_branch_comparisons.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(branch_rows)
# Code package: full generator settings and plans, traces for local branches,
# compact measured receipts for global runs; no simulator's hidden room labels.
main_files=['RESULTS.md','distribution.json','all_trajectories.csv','all_trajectories.npz','best_readings.npz','best_score_inferred_readings.npz','reference_readings.npz','command_analysis.json','daily_best.csv','hourly_best.csv','tail_comparison.json','trajectory_distribution_16x9.png','local_branch_comparisons.csv','matched_controller_comparison.csv','best_step_commands.csv']
for p in main_files:assert (r/p).exists(),p
archives=[root/'Singapore7_72h_trajectory_results.zip',root/'Singapore7_72h_reproducibility.zip']
source=['public building contract supplies normalization metadata, room mapping and field order.', 'For each row of all_trajectories.csv, `batch/id` matches the NPZ `ids` array, sorted by actual mean loss.', 'Continuous action values are float32 normalized to [-1,1]; binary actions are 0/1. This is not a new submission notebook.', 'The public readings archive, if provided, uses the same batch/id key with slashes replaced by --.', 'Scripts rely on original simulator files and existing repo checkout; external simulator data and raw hidden evaluation occupancy are not included.']
with zipfile.ZipFile(archives[0],'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3)as z:
 for p in main_files:z.write(r/p,p,compress_type=zipfile.ZIP_STORED if p.endswith(('.npz','.png'))else zipfile.ZIP_DEFLATED)
 z.write(root/'delayed/meta.json','public_building_contract.json');z.writestr('README.txt','\n'.join(source)+'\n')
with zipfile.ZipFile(archives[1],'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3)as z:
 z.writestr('README.txt','\n'.join(source)+'\n')
 for p in sorted(r.glob('*.py')):z.write(p,'source/'+p.name)
 for p in sorted(r.glob('*.json')):
  if p.name in ['compute.json','distribution.json','command_analysis.json','tail_comparison.json']:continue
  z.write(p,'plans/'+p.name)
 for name in ['impulse_fit.npz','score_inferred_weights.npz']:
  z.write(r/name,'models/'+name)
 for p in sorted(r.glob('*/*/summary.json'))+sorted(r.glob('branch*/summary.json')):
  s=json.load(p.open());s.pop('params',None);s.pop('config',None);z.writestr('receipts/'+str(p.relative_to(r)),json.dumps(s,indent=2))
 for family in ['branch_score','branch_score_v2']:
  for p in sorted((r/family/'branches').glob('*/*.json')):z.write(p,'local_branches/'+str(p.relative_to(r)))
 for family in ['tail_trials','adaptive_tail_trials']:
  for p in sorted((r/family).glob('*/trace.jsonl')):z.write(p,'tail_traces/'+str(p.relative_to(r)))
 z.write(r/'local_branch_comparisons.csv','local_branch_comparisons.csv')
 for p in sorted(r.glob('*.log')):
  if p.name in ['report_interim.log','finish_report.log','pack_readings.log']:continue
  z.write(p,'logs/'+p.name)
for p in archives:
 with zipfile.ZipFile(p)as z:assert z.testzip() is None
 print(p.name,p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
print('Local branches with measured receipts',len(branch_rows),flush=True)
