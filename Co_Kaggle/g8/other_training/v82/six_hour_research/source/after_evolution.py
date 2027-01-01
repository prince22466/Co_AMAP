"""One serial continuation; waits for current four-lane queue, no overlap."""
import os,time,sys,subprocess,fcntl,json,socket
from pathlib import Path
from datetime import datetime
R=Path(__file__).parent.resolve();os.chdir(R);root=R.parent;py=root/'.venv/bin/python';inv=json.load(open(root/'attempt_5/compute.json'))
assert inv['date']=='2027-01-01' and inv['authorized_minutes']==360 and inv['resources'][0]['hostname']==socket.gethostname() and inv['max_parallel']==4
end=datetime.fromisoformat(inv['absolute_deadline_utc']).timestamp()
cap=min(end-900,datetime.fromisoformat(sys.argv[1]).timestamp())
manager=(R/'portfolio.lock').open('a');fcntl.flock(manager,fcntl.LOCK_EX|fcntl.LOCK_NB)
while time.time()<cap-480:
 with (R/'queue.lock').open('a')as f:
  try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);break
  except BlockingIOError:pass
 time.sleep(5)
else:
 manager.close();raise SystemExit('insufficient remaining time for new research')
env=os.environ.copy();env.pop('V82_A3_MODEL_PATH',None)
env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MPLCONFIGDIR='/tmp/hvac_mpl')
print('streak queue',datetime.now().astimezone().isoformat(),flush=True)
with (R/'streak_actual.log').open('a')as f:
 rc=subprocess.run([str(py),str(R/'queue_stage.py'),'--stage','streak_actual','--steps','4109','--names',str(R/'streak_configs/names.json'),'--config-dir',str(R/'streak_configs'),'--workers','4','--notebook',str(R/'streak_raw_heat.ipynb'),'--deadline',str(cap)],env=env,stdout=f,stderr=subprocess.STDOUT).returncode
print('streak ended',rc,datetime.now().astimezone().isoformat(),flush=True)
manager.close()
if time.time()<end-550:
 with (R/'final_parity.log').open('a')as f:
  rc=subprocess.run([str(py),str(R/'verify_final_candidates.py'),datetime.fromtimestamp(end-90).astimezone().isoformat()],env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 print('parity ended',rc,flush=True)
