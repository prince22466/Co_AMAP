"""Continue the approved queue after an interrupted VM command session."""
import os,sys,subprocess,time,socket,fcntl,json
from pathlib import Path
from datetime import datetime
R=Path(__file__).parent.resolve();root=R.parent;py=root/'.venv/bin/python';os.chdir(R)
inv=json.loads((root/'attempt_5/compute.json').read_text());assert inv['date']=='2027-01-01' and inv['authorized_minutes']==360 and inv['resources'][0]['hostname']==socket.gethostname() and inv['max_parallel']==4
end=datetime.fromisoformat(inv['absolute_deadline_utc']).timestamp()-450
cap=min(end,datetime.fromisoformat(sys.argv[1]).timestamp())
manager=(R/'portfolio.lock').open('a');fcntl.flock(manager,fcntl.LOCK_EX|fcntl.LOCK_NB)
while time.time()<cap-120:
 with (R/'queue.lock').open('a')as f:
  try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);break
  except BlockingIOError:pass
 time.sleep(5)
else:raise SystemExit('priority queue did not release in time')
path=R/'branch_compact';assert not path.exists()
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MPLCONFIGDIR='/tmp/hvac_mpl')
print('branch starting',datetime.now().astimezone().isoformat(),flush=True)
with (R/'branch_compact.log').open('a')as f:rc=subprocess.run([str(py),str(R/'branch_bank.py'),'--out',str(path),'--deadline',str(cap),'--compact','--max-anchors','40','--workers','3','--horizon','36'],env=env,stdout=f,stderr=subprocess.STDOUT).returncode
print('branch ended',rc,flush=True)
if rc==0 and time.time()<end-120:
 with (R/'branch_compact_training.log').open('a')as f:rc=subprocess.run([str(py),str(R/'train_branch.py'),str(path),'--out',str(R/'branch_compact_model')],env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 print('training ended',rc,flush=True)
manager.close()
