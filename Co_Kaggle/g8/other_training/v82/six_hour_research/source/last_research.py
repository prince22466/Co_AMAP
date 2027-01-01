"""Finish bounded remaining research and final parity, no duplicate jobs."""
import time,os,json,subprocess,fcntl,socket
from pathlib import Path
from datetime import datetime
R=Path(__file__).parent.resolve();root=R.parent;py=root/'.venv/bin/python';os.chdir(R)
inv=json.load(open(root/'attempt_5/compute.json'));assert inv['date']=='2027-01-01' and inv['authorized_minutes']==360 and inv['resources'][0]['hostname']==socket.gethostname() and inv['max_parallel']==4
end=datetime.fromisoformat(inv['absolute_deadline_utc']).timestamp()
manager=(R/'portfolio.lock').open('a');fcntl.flock(manager,fcntl.LOCK_EX|fcntl.LOCK_NB)
with (R/'queue.lock').open('a')as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MPLCONFIGDIR='/tmp/hvac_mpl')
def stage(n,conf,nb,cap,external=False):
 if time.time()>cap-240:return
 ee=dict(env);ee.pop('V82_A3_MODEL_PATH',None)
 if external:ee['V82_A3_MODEL_PATH']=str(root/'attempt_3/fitted/models.npz')
 print(n,'start',datetime.now().astimezone().isoformat(),flush=True)
 with (R/(n+'.log')).open('a')as f:
  rc=subprocess.run([str(py),str(R/'queue_stage.py'),'--stage',n,'--steps','4109','--names',str(R/conf/'names.json'),'--config-dir',str(R/conf),'--workers','4','--notebook',str(nb),'--deadline',str(cap)],env=ee,stdout=f,stderr=subprocess.STDOUT).returncode
 print(n,'end',rc,datetime.now().astimezone().isoformat(),flush=True)
stage('streak_actual','streak_configs',R/'streak_raw_heat.ipynb',min(end-2100,time.time()+19*60))
stage('fusion_safe','final_configs',root/'attempt_3/built/V82_A3_raw_heat.ipynb',end-950,True)
manager.close()
if time.time()<end-550:
 with (R/'final_parity.log').open('a')as f:
  rc=subprocess.run([str(py),str(R/'verify_final_candidates.py'),datetime.fromtimestamp(end-90).astimezone().isoformat()],env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 print('parity ended',rc,flush=True)
