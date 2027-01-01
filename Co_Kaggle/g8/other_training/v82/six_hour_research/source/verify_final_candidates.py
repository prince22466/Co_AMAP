"""Rebuild two physically tested leaders and verify complete command parity.
Run only after authorized research queue releases; no new model fitting.
"""
import json,os,sys,subprocess,fcntl,socket,time,hashlib
from datetime import datetime
from pathlib import Path
R=Path(__file__).parent.resolve();root=R.parent;os.chdir(R);py=root/'.venv/bin/python';repo=root/'repo'
inv=json.loads((root/'attempt_5/compute.json').read_text());assert inv['date']=='2027-01-01' and inv['authorized_minutes']==360 and inv['resources'][0]['hostname']==socket.gethostname() and inv['max_parallel']==4
end=datetime.fromisoformat(inv['absolute_deadline_utc']).timestamp()
cap=min(end-75,datetime.fromisoformat(sys.argv[1]).timestamp())
manager=(R/'portfolio.lock').open('a')
while time.time()<cap-480:
 try:fcntl.flock(manager,fcntl.LOCK_EX|fcntl.LOCK_NB);break
 except BlockingIOError:time.sleep(5)
else:raise SystemExit('no time remaining for full parity')
lock=(R/'queue.lock').open('a')
try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError:raise SystemExit('queue still active; do not duplicate')
out=R/'final_parity';out.mkdir(exist_ok=True)
rawnb=root/'attempt_3/built/V82_A3_raw_heat.ipynb';rawsha=hashlib.sha256(rawnb.read_bytes()).hexdigest();streaksha=hashlib.sha256((R/'streak_raw_heat.ipynb').read_bytes()).hexdigest() if (R/'streak_raw_heat.ipynb').exists() else None
rawmodel=root/'attempt_3/fitted/models.npz';base=repo/'Co_Kaggle/g8/submissions/submission-nb - Version 81.ipynb'
env=os.environ.copy();env.pop('V82_A3_MODEL_PATH',None);env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MPLCONFIGDIR='/tmp/hvac_mpl')
# If two full stages fit in the remaining approval, evaluate the
# projection-safe ablation first. A neutral room's probability is preserved;
# no runtime loss feedback or evaluator labels. Existing queue is released.
if time.time()<cap-850:
    gdir=R/'runs/fusion_projection_guard';gdir.mkdir(exist_ok=True)
    jobs=[];gcap=min(cap-450,time.time()+410)
    for alpha in (.90,.92,.98):
        name='projection_disagreement_'+str(alpha);dest=gdir/name
        if dest.exists():continue
        cfg=dict(v83=dict(pulse_blend_close=alpha),fusion=dict(mode='disagreement',amplitude=.5,phases=['open','core','close'],projection_guard=True))
        t=gdir/(name+'.json');t.write_text(json.dumps(cfg,indent=2));f=(gdir/(name+'.log')).open('w')
        ee=dict(env,V82_A3_MODEL_PATH=str(rawmodel))
        args=[str(py),str(R/'run_tune.py'),'--steps','4109','--deadline',str(gcap),'--notebook',str(rawnb),'--reference',str(root/'attempt_5/SG7_base_stock/trace.jsonl'),'--out',str(dest),'--physics','stock','--controller-mode',name,'--thin','--tuning',str(t)]
        jobs.append((subprocess.Popen(args,cwd=repo,env=ee,stdout=f,stderr=subprocess.STDOUT),f))
    while jobs:
        for x in jobs[:]:
            if x[0].poll() is not None:x[1].close();jobs.remove(x)
        if time.time()>gcap:
            for proc,_ in jobs:proc.terminate()
        if jobs:time.sleep(2)
rows=[]
for f in (R/'runs').glob('*/*/summary.json'):
 q=json.loads(f.read_text());c=q.get('tuning',{})
 if q.get('status')=='complete' and q.get('steps')==4109 and q.get('physics')=='stock' and q.get('notebook_sha') in (rawsha,streaksha) and set(c)<= {'v83','actor','fusion','streak'}:
  rows.append((q,f.parent))
if not rows:raise RuntimeError('no measured raw-heat candidates')
rows.sort(key=lambda t:t[0]['mean_losses']['total'])
best=rows[0];safe=[v for v in rows if v[0]['peak_excursion_K']<=.219482421875 and v[0]['mean_losses']['comfort']<=2.215791910637484e-5*1.25]
choices=[('best_raw',best)]
if safe and safe[0][1]!=best[1]:choices.append(('low_excursion_raw',safe[0]))
# Also verify the strongest simple non-raw arm if it is competitive.
normal=[]
for f in (R/'runs').glob('*/*/summary.json'):
 q=json.loads(f.read_text());c=q.get('tuning',{})
 if q.get('status')=='complete' and q.get('steps')==4109 and q.get('physics')=='stock' and q.get('notebook_sha')==hashlib.sha256(base.read_bytes()).hexdigest() and set(c)<= {'v83','actor'}:normal.append((q,f.parent))
if normal:choices.append(('best_simple',min(normal,key=lambda t:t[0]['mean_losses']['total'])))
active=[];receipts={}
for label,(q,path) in choices:
 if time.time()>cap-420:break
 d=out/label;d.mkdir(exist_ok=False);t=d/'config.json';t.write_text(json.dumps(q.get('tuning',{}),indent=2));nb=d/'candidate.ipynb'
 if q['notebook_sha'] in (rawsha,streaksha):
  cmd=[str(py),str(R/'build_raw_candidate.py'),'--base',str(rawnb),'--model',str(rawmodel),'--tuning',str(t),'--out',str(nb)]
 else:cmd=[str(py),str(R/'build_candidate.py'),'--base',str(base),'--tuning',str(t),'--out',str(nb)]
 with (d/'build.log').open('w')as f:rc=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 if rc:receipts[label]=dict(status='build_failed');continue
 ref=path/'trace.jsonl';log=(d/'run.log').open('w')
 argv=[str(py),str(R/'run_tune.py'),'--steps','4109','--deadline',str(cap),'--notebook',str(nb),'--reference',str(ref),'--out',str(d/'run'),'--physics','stock','--controller-mode',label,'--thin']
 proc=subprocess.Popen(argv,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT);active.append((label,q,path,d,proc,log))
while active:
 for x in active[:]:
  label,q,path,d,proc,log=x
  if proc.poll() is None:continue
  active.remove(x);log.close();j=d/'run/summary.json';s=json.loads(j.read_text())if j.is_file()else {}
  valid=(s.get('status')=='complete' and s.get('steps')==4109 and s.get('same_baseline_action')==4109 and abs(s['mean_losses']['total']-q['mean_losses']['total'])<1e-11)
  receipts[label]=dict(status='exact_matched'if valid else s.get('status','error'),source_stage=path.parent.name,source_arm=path.name,source_loss=q['mean_losses']['total'],replay_loss=s.get('mean_losses',{}).get('total'),matches=s.get('same_baseline_action'),steps=s.get('steps'),max_occupied_excursion_K=s.get('peak_excursion_K'),notebook_bytes=(d/'candidate.ipynb').stat().st_size,notebook_sha256=hashlib.sha256((d/'candidate.ipynb').read_bytes()).hexdigest(),tuning=q.get('tuning',{}))
 if time.time()>cap:
  for x in active:x[4].terminate()
 (out/'receipt.json').write_text(json.dumps(receipts,indent=2));time.sleep(3)
lock.close();manager.close()
print(json.dumps(receipts,indent=2))
