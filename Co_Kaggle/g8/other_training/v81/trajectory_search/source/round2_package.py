"""Package measured round2 outcomes, exact public readings, code and receipts.
All files private in user's Library. No hidden occupancy or private state logs
in the readings/command archives; explicit hypothetical proxy tests separated."""
import argparse,json,zipfile,hashlib,os,csv
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--cache-only',action='store_true');a=p.parse_args();r=Path(__file__).parent.resolve();root=r.parent;out=root/'round2_deliverables';out.mkdir(exist_ok=True);cache=out/'reading_cache';cache.mkdir(exist_ok=True)
required=None if a.cache_only else set(x['path']for x in csv.DictReader(open(out/'round2_trajectories.csv')))
paths=[]
for p in sorted(r.glob('round2*/*/summary.json')):
 try:s=json.load(p.open())
 except:continue
 if s.get('status')=='complete' and s.get('steps')==864:
  id=str(p.parent.relative_to(r))
  if required is None or id in required:paths.append((id,p.parent/'trace.jsonl'))
for id,p in paths:
 f=cache/(id.replace('/','--')+'.npz')
 if f.exists():continue
 rows=[json.loads(l)for l in p.open()];assert len(rows)==864;ob=np.asarray([q['public_obs']for q in rows],np.float32);T=np.asarray([q['room_temp']for q in rows],np.float32);assert ob.shape==(864,283)and T.shape==(864,30);np.savez_compressed(f,public_obs=ob,room_temp=T)
 if len(list(cache.glob('*.npz')))%50==0:print('cached',len(list(cache.glob('*.npz'))),flush=True)
if a.cache_only:raise SystemExit(0)
# Exact set matching main result CSV.
rows=list(csv.DictReader(open(out/'round2_trajectories.csv')));required=set(x['path']for x in rows);assert required==set(x[0]for x in paths),(len(required),len(paths));m=json.load(open(root/'delayed/meta.json')); B=[json.loads(l)for l in open(root/'delayed/results/baseline.jsonl')][:864]
index=dict(count=len(paths),files={id:id.replace('/','--')+'.npz'for id,_ in paths},observation_field_names=m['observation_field_names'],room_order=sorted('room_'+str(i+1)for i in range(30)),timestamps=[q['timestamp']for q in B],timing='public_obs: delayed competition-visible readings before corresponding command; room_temp: measured end of scored interval, not extra controller information. Round 1 already archived separately.')
read_zip=root/'Singapore7_round2_public_readings.zip'
with zipfile.ZipFile(read_zip,'w',compression=zipfile.ZIP_STORED)as z:z.writestr('index.json',json.dumps(index,indent=2));z.write(root/'delayed/meta.json','public_building_contract.json');[z.write(cache/(id.replace('/','--')+'.npz'),id.replace('/','--')+'.npz')for id,_ in paths]
# Results zip includes exact normalized commands, measured losses, named curves.
main_zip=root/'Singapore7_round2_measured_trajectories.zip'
with zipfile.ZipFile(main_zip,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3)as z:
 for f in sorted(out.iterdir()):
  if f.is_file():z.write(f,f.name,compress_type=zipfile.ZIP_STORED if f.suffix in ('.npz','.png')else zipfile.ZIP_DEFLATED)
 z.write(root/'delayed/meta.json','public_building_contract.json')
# Full exact reproducibility inputs. Large raw plan arrays compress well; all
# measured summaries stripped of duplicated params. No git repo modification.
code_zip=root/'Singapore7_round2_reproducibility.zip'
with zipfile.ZipFile(code_zip,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3)as z:
 for f in sorted(r.glob('round2*.py')):z.write(f,'source/'+f.name)
 for f in sorted(r.glob('round2*.json')):
  if not f.name.endswith(('_canonical.json','_selected.json')):z.write(f,'plans/'+f.name)
 for f in sorted(r.glob('round2*.npz')):z.write(f,'models/'+f.name,compress_type=zipfile.ZIP_STORED)
 for f in sorted(r.glob('round2*.log')):z.write(f,'logs/'+f.name)
 for fam in ['thermal_fit.json','impulse_fit.npz','score_inferred_weights.npz','impulse_fit_receipt.json','score_inferred_receipt.json','search_v9.py','search_adaptive_tail.py']:
  z.write(r/fam,'prior/'+fam)
 for p in sorted(r.glob('round2*/*/summary.json')):
  s=json.load(p.open());s.pop('params',None);s.pop('config',None);z.writestr('receipts/'+str(p.relative_to(r)),json.dumps(s,indent=2))
 for folder in sorted(set([r/'round2_tail_trials',*r.glob('round2_tail*_trials'),*r.glob('round2_fourday*_trials')])):
  if folder.is_dir():
   for f in sorted(folder.glob('*/trace.jsonl')):z.write(f,'tail_traces/'+str(f.relative_to(r)))
 if (r/'round2_anchor1152'/'trace.jsonl').exists():z.write(r/'round2_anchor1152'/'trace.jsonl','anchor/round2_anchor1152_public_evaluator_trace.jsonl')
 z.writestr('README.txt','All proposed commands and actual scores are retrospective offline research on Singapore7 seed184271. Original competition simulator data and repo checkout required. Public-readings zip does not contain hidden room occupancy. The exact model is built from scenario simulator matrices; not a deployable live policy. Diagnostic floors and fractional run schedules are not legal actuator commands. Actual replay is required. No repository changes.\n')
for f in (main_zip,read_zip,code_zip):
 with zipfile.ZipFile(f)as z:assert z.testzip() is None
 print(f.name,f.stat().st_size,hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
