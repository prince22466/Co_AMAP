"""Resume completed-anchor evidence and run matched rich motifs, then raw-heat tuning."""
import fcntl,sys,time,json,subprocess,os,socket,shutil
from pathlib import Path
from datetime import datetime
R=Path(__file__).parent.resolve();root=R.parent;py=root/'.venv/bin/python';os.chdir(R)
inv=json.loads((root/'attempt_5/compute.json').read_text());assert inv['date']=='2027-01-01' and inv['authorized_minutes']==360 and inv['resources'][0]['hostname']==socket.gethostname() and inv['max_parallel']==4
end=datetime.fromisoformat(inv['absolute_deadline_utc']).timestamp()
cap=min(end-180,datetime.fromisoformat(sys.argv[1]).timestamp())
manager=(R/'portfolio.lock').open('a');fcntl.flock(manager,fcntl.LOCK_EX|fcntl.LOCK_NB)
with (R/'queue.lock').open('a')as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MPLCONFIGDIR='/tmp/hvac_mpl',V82_A3_MODEL_PATH=str(root/'attempt_3/fitted/models.npz'))
def run(cmd,name):
 print(name,'start',datetime.now().astimezone().isoformat(),flush=True)
 with (R/(name+'.log')).open('a')as f:rc=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 print(name,'end',rc,flush=True);return rc
if not (R/'branch_rich_tail').exists():
 run([str(py),str(R/'branch_bank.py'),'--out',str(R/'branch_rich_tail'),'--start','3168','--deadline',str(min(cap-1200,time.time()+15*60)),'--compact','--sham','--rich','--max-anchors','40','--workers','3','--horizon','36'],'branch_rich_tail')
if not (R/'branch_rich_joined').exists():
 dest=R/'branch_rich_joined';dest.mkdir()
 # The progress receipt lags a partially written anchor. Choose the
 # later replay's complete paired group (all motifs and the same sham)
 # for any overlap; never mix the branches of different fork sessions.
 tail=list((R/'branch_rich_tail').glob('[0-9]*.json'))
 replaced={f.name.split('-')[0] for f in tail}
 for f in (R/'branch_rich').glob('[0-9]*.json'):
  if f.name.split('-')[0] not in replaced:shutil.copyfile(f,dest/f.name)
 for f in tail:shutil.copyfile(f,dest/f.name)
 print('joined',len(list(dest.glob('*.json'))),'replayed overlap anchors',sorted(replaced & {f.name.split('-')[0] for f in (R/'branch_rich').glob('[0-9]*.json')}),flush=True)
if not (R/'branch_rich_model/receipt.json').exists():
 run([str(py),str(R/'train_branch.py'),str(R/'branch_rich_joined'),'--out',str(R/'branch_rich_model')],'branch_rich_training')
# Every proposed variant is actually simulated; only evaluator sees scores.
C=R/'evolve_configs';C.mkdir(exist_ok=True)
def stage(name,cfg,nb,deadline):
 names=list(cfg);(C/(name+'_names.json')).write_text(json.dumps(names))
 for k,v in cfg.items():(C/(k+'.json')).write_text(json.dumps(v,indent=2))
 if deadline>time.time()+120:
  run([str(py),str(R/'queue_stage.py'),'--stage',name,'--steps','4109','--names',str(C/(name+'_names.json')),'--config-dir',str(C),'--workers','4','--notebook',str(nb),'--deadline',str(deadline)],name)
c={}
for mode in ('ranked_light','ranked_medium','ranked_warm','ranked_single','ranked_risk','ranked_reserve'):
 c['rich_'+mode]=dict(branch=dict(fixed=mode,rich=True,cooldown=36))
for model in ('fit_week1_tree.json','fit_all_tree.json','fit_week1.json','fit_all_development.json'):
 if (R/'branch_rich_model'/model).exists():
  c['rich_'+model[:-5]]=dict(branch=dict(model='branch_rich_model/'+model,rich=True,cooldown=36))
stage('rich_actual',c,root/'repo/Co_Kaggle/g8/submissions/submission-nb - Version 81.ipynb',min(cap-1500,time.time()+20*60))
c={}
for v in (.94,.96,1.0,.78,.85):c['raw_close_'+str(v)]=dict(v83=dict(pulse_blend_close=v))
for v in (.15,.45,.65,.85):c['raw_open_'+str(v)]=dict(v83=dict(pulse_blend_open=v))
for v in (.35,.5,.75,.9):c['raw_core_'+str(v)]=dict(v83=dict(pulse_blend_core=v))
for v in (.03,.08,.2,.4):c['raw_release_p_'+str(v)]=dict(v83=dict(pocc_max_close=v,pulse_blend_close=.98))
for mode,amp,ph in [('confidence',.35,['open','core','close']),('disagreement',.5,['open','core','close']),('depart',.5,['close']),('vacancy',.5,['close']),('confidence',.6,['core']),('disagreement',.35,['close'])]:
 c['fusion_'+mode+'_'+str(amp)+'_'+str(len(ph))+'_'+ph[0]]=dict(v83=dict(pulse_blend_close=.98),fusion=dict(mode=mode,amplitude=amp,phases=ph))
for v in (.65,.85,1.05,1.3):c['raw_state_'+str(v)]=dict(v83=dict(state_scale=v,pulse_blend_close=.98))
stage('raw_evolution',c,root/'attempt_3/built/V82_A3_raw_heat.ipynb',cap)
manager.close()
