"""Run rich paired motif bank only after the existing four-lane stack queue."""
import fcntl,sys,time,json,subprocess,os,socket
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
else:raise SystemExit('stack did not release in time')
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MPLCONFIGDIR='/tmp/hvac_mpl')
def run(cmd,name):
 print(name,'start',datetime.now().astimezone().isoformat(),flush=True)
 with (R/(name+'.log')).open('a')as f:rc=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 print(name,'end',rc,flush=True);return rc
if not (R/'branch_rich').exists():
 rc=run([str(py),str(R/'branch_bank.py'),'--out',str(R/'branch_rich'),'--deadline',str(min(cap-120,time.time()+35*60)),'--compact','--sham','--rich','--max-anchors','40','--workers','3','--horizon','36'],'branch_rich')
 if rc:raise SystemExit(rc)
if time.time()<cap-45:run([str(py),str(R/'train_branch.py'),str(R/'branch_rich'),'--out',str(R/'branch_rich_model')],'branch_rich_training')
manager.close()
