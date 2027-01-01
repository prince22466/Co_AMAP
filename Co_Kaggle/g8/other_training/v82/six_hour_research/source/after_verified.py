"""Bounded continuation: empirical lag-identified model + actual new menus."""
import fcntl,sys,time,json,subprocess,os,socket
from pathlib import Path
from datetime import datetime
R=Path(__file__).parent.resolve();root=R.parent;py=root/'.venv/bin/python';os.chdir(R)
inv=json.loads((root/'attempt_5/compute.json').read_text());assert inv['date']=='2027-01-01' and inv['authorized_minutes']==360 and inv['resources'][0]['hostname']==socket.gethostname() and inv['max_parallel']==4
end=datetime.fromisoformat(inv['absolute_deadline_utc']).timestamp()-450
cap=min(end,datetime.fromisoformat(sys.argv[1]).timestamp())
manager=(R/'portfolio.lock').open('a')
while time.time()<cap-120:
 try:fcntl.flock(manager,fcntl.LOCK_EX|fcntl.LOCK_NB);break
 except BlockingIOError:time.sleep(5)
else:raise SystemExit('verified bank did not release in time')
with (R/'queue.lock').open('a')as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MPLCONFIGDIR='/tmp/hvac_mpl')
def run(cmd,name):
 print(name,'start',datetime.now().astimezone().isoformat(),flush=True)
 with (R/(name+'.log')).open('a')as f:rc=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 print(name,'end',rc,flush=True);return rc
if not (R/'empirical_models/receipt.json').is_file():
 rc=run([str(py),str(R/'empirical_fit.py')],'empirical_fit')
 if rc:raise SystemExit(rc)
report=json.loads((R/'empirical_models/receipt.json').read_text());best=min((x for x in report['metrics']if x['holdout']),key=lambda x:x['MAE']);md='empirical_models/'+best['name']+'.json'
print('empirical prior',best,flush=True)
cfg={}
for mix,maxcut,relax,close,op,sw,rw in [(.5,.4,.35,False,True,.65,.2),(.85,.65,.6,False,True,.8,.15),(.8,.65,.85,True,False,.65,.1),(.9,.65,.6,False,False,.5,.1),(.55,.45,.45,False,True,1.0,.3),(.9,.8,1.0,True,False,.45,.05)]:
 name=f'emp_m{mix}_c{maxcut}_K{relax}_close{int(close)}_op{int(op)}_s{sw}'
 cfg[name]=dict(empirical=dict(model=md,mix=mix,maxcut=maxcut,relax_K=relax,close_only=close,opening=op,sig_mult=sw,recovery_weight=rw,opening_relax=.12,maxextra=.25,pmax=.35))
for m in ('closing_direct','opening_direct85','opening_direct65','opening_delay'):
 cfg['fixed_'+m]=dict(branch=dict(fixed=m))
# First led by novel empirical model, but include direct closing in first four.
items=list(cfg.items());items.insert(1,items.pop(6));cfg=dict(items)
if (R/'branch_verified_model/receipt.json').is_file():
 v=json.loads((R/'branch_verified_model/receipt.json').read_text());print('verified bank', {k:v.get(k)for k in ('rows','failed_shams','excluded_suspect','test_results')},flush=True)
 # Only test trained selector if it actually selects in held-out data.
 for mode,name in [('fit_week1','test_results'),('fit_week1_tree','tree_ranker')]:
  m=R/'branch_verified_model'/(mode+'.json')
  q=v.get(name) or {};q=q.get('holdout') or {} if name=='tree_ranker' else q
  if m.is_file()and q.get('selected',0)>0:cfg['verified_'+mode]=dict(branch=dict(model='branch_verified_model/'+mode+'.json',min_gain=.00005,cooldown=24))
cd=R/'portfolio_configs'/'empirical_direct';cd.mkdir(exist_ok=True,parents=True)
namep=cd.parent/'empirical_direct.json';namep.write_text(json.dumps(list(cfg)))
for n,c in cfg.items():(cd/(n+'.json')).write_text(json.dumps(c,indent=2))
if time.time()<cap-120:run([str(py),str(R/'queue_stage.py'),'--stage','empirical_direct','--steps','4109','--names',str(namep),'--config-dir',str(cd),'--workers','4','--deadline',str(cap)],'empirical_direct')
manager.close()
