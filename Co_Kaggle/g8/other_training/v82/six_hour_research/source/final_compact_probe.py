"""Last bounded physical tests: run directly packaged standalone variants."""
import json,os,sys,subprocess,fcntl,socket,time,hashlib
from datetime import datetime
from pathlib import Path
R=Path(__file__).parent.resolve();root=R.parent;py=root/'.venv/bin/python';repo=root/'repo';os.chdir(R)
inv=json.load(open(root/'attempt_5/compute.json'));assert inv['date']=='2027-01-01' and inv['authorized_minutes']==360 and inv['resources'][0]['hostname']==socket.gethostname() and inv['max_parallel']==4
end=datetime.fromisoformat(inv['absolute_deadline_utc']).timestamp();cap=end-65
assert cap-time.time()>420
manager=(R/'portfolio.lock').open('a');fcntl.flock(manager,fcntl.LOCK_EX|fcntl.LOCK_NB);lock=(R/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
dest=R/'runs/final_compact_probe';dest.mkdir(exist_ok=False);assets=R/'final_compact_probe';assets.mkdir(exist_ok=False)
env=os.environ.copy();env.pop('V82_A3_MODEL_PATH',None);env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MPLCONFIGDIR='/tmp/hvac_mpl')
jobs=[];receipts={}
for alpha,amp in ((.91,.5),(.92,.35),(.90,.35),(.91,.65)):
 n=f'compact_disagreement_{alpha}_{amp}';c=dict(v83=dict(pulse_blend_close=alpha),fusion=dict(mode='disagreement',amplitude=amp,phases=['open','core','close']))
 t=assets/(n+'.json');t.write_text(json.dumps(c,indent=2));nb=assets/(n+'.ipynb')
 with (assets/(n+'.build.log')).open('w')as f:rc=subprocess.run([str(py),str(R/'build_raw_candidate.py'),'--base',str(root/'attempt_3/built/V82_A3_raw_heat.ipynb'),'--model',str(root/'attempt_3/fitted/models.npz'),'--tuning',str(t),'--out',str(nb)],env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 if rc:receipts[n]=dict(status='build_failed');continue
 f=(dest/(n+'.log')).open('w');argv=[str(py),str(R/'run_tune.py'),'--steps','4109','--deadline',str(cap),'--notebook',str(nb),'--reference',str(root/'attempt_5/SG7_base_stock/trace.jsonl'),'--out',str(dest/n),'--physics','stock','--controller-mode',n,'--thin']
 jobs.append((n,c,nb,t,subprocess.Popen(argv,cwd=repo,env=env,stdout=f,stderr=subprocess.STDOUT),f))
while jobs:
 for x in jobs[:]:
  n,c,nb,t,proc,f=x
  if proc.poll() is None:continue
  jobs.remove(x);f.close();p=dest/n/'summary.json';q=json.load(open(p))if p.is_file()else{}
  receipts[n]=dict(status=q.get('status','error'),steps=q.get('steps'),mean_loss=q.get('mean_losses',{}).get('total'),peak_K=q.get('peak_excursion_K'),notebook_bytes=nb.stat().st_size,notebook_sha256=hashlib.sha256(nb.read_bytes()).hexdigest(),embedded_tuning=c)
  if p.is_file():
   q['tuning']=c;q['tuning_sha']=hashlib.sha256(t.read_bytes()).hexdigest();q['tuning_embedded_in_notebook']=True;p.write_text(json.dumps(q))
 if time.time()>cap:
  for x in jobs:x[4].terminate()
 (assets/'receipt.json').write_text(json.dumps(receipts,indent=2))
 if jobs:time.sleep(2)
print(json.dumps(receipts,indent=2));lock.close();manager.close()
