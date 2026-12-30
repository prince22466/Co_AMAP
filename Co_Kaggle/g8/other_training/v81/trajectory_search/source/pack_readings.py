"""Compact decision-time public observations for every complete measured run.
No per-room true occupancy labels, private evaluator state or model summaries."""
import sys,json,hashlib,zipfile,os
from pathlib import Path
import numpy as np
r=Path(__file__).parent.resolve();root=r.parent;cache=r/'reading_cache';cache.mkdir(exist_ok=True)
paths=[]
for p in sorted(r.glob('*/*/summary.json'))+sorted(r.glob('branch*/summary.json')):
 try:s=json.load(p.open())
 except:continue
 if s.get('status')!='complete' or s.get('steps')!=864:continue
 paths.append((str(p.parent.relative_to(r)),p.parent/'trace.jsonl'))
paths.append(('V81_reference',root/'delayed/results/baseline.jsonl'))
for id,p in paths:
 f=cache/(id.replace('/','--')+'.npz')
 if f.exists():continue
 rows=[]
 with p.open() as fp:
  for line in fp:
   rows.append(json.loads(line))
   if len(rows)>=864:break
 assert len(rows)==864,(id,len(rows)); obs=np.asarray([q['public_obs']for q in rows],np.float32); temp=np.asarray([q['room_temp']for q in rows],np.float32);assert obs.shape==(864,283) and temp.shape==(864,30),(id,obs.shape,temp.shape)
 np.savez_compressed(f,public_obs=obs,room_temp=temp)
 if len(list(cache.glob('*.npz')))%50==0:print('cached',len(list(cache.glob('*.npz'))),flush=True)
if '--pack' in sys.argv:
 m=json.load(open(root/'delayed/meta.json')); ref=[json.loads(l)for l in open(root/'delayed/results/baseline.jsonl')][:864]
 receipt={'count':len(paths),'readings_timing':'Each row public_obs is the delayed competition observation read before applying the corresponding command. room_temp is the measured end-of-interval physical temperature, not additional information given to the controller. Timestamp denotes interval end.','room_order':sorted('room_'+str(i+1)for i in range(30)),'observation_field_names':m['observation_field_names'],'timestamps':[q['timestamp']for q in ref],'files':{id:id.replace('/','--')+'.npz' for id,_ in paths}}
 out=root/'Singapore7_72h_all_public_readings.zip'
 with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_STORED)as z:
  z.writestr('index.json',json.dumps(receipt,indent=2));z.write(root/'delayed/meta.json','public_building_contract.json')
  for id,p in paths:z.write(cache/(id.replace('/','--')+'.npz'),id.replace('/','--')+'.npz')
 with zipfile.ZipFile(out)as z:assert z.testzip() is None
 print(out,out.stat().st_size,flush=True)
