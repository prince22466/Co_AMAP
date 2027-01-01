"""Resumable six-hour Singapore 7 CPU portfolio. No external actions.
Stages never overlap simulations; each runner enforces the dated inventory
and cutoff. Summaries distinguish exact 4109 runs from prefixes.
"""
import json,os,sys,subprocess,time,socket,fcntl,random,hashlib,copy,traceback
from pathlib import Path
from datetime import datetime
R=Path(__file__).parent.resolve();root=R.parent;py=root/'.venv/bin/python';repo=root/'repo';os.chdir(R)
inventory=root/'attempt_5/compute.json';inv=json.loads(inventory.read_text())
assert inv['date']=='2027-01-01' and inv['authorized_minutes']==360 and inv['resources'][0]['hostname']==socket.gethostname() and inv['max_parallel']==4
deadline=datetime.fromisoformat(inv['absolute_deadline_utc']).timestamp()
end=deadline-450
assert time.time()<end
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MPLCONFIGDIR='/tmp/hvac_mpl')
manager=(R/'portfolio.lock').open('w');fcntl.flock(manager,fcntl.LOCK_EX|fcntl.LOCK_NB)
statepath=R/'portfolio_status.json';state=json.loads(statepath.read_text())if statepath.is_file()else {'stages':{},'status':'running'}
def update(stage,status,**kw):
 state['status']='running';state['stage']=stage;state['stages'][stage]=dict(status=status,updated_utc=datetime.utcnow().isoformat()+'Z',**kw)
 tmp=statepath.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2));tmp.replace(statepath)
 print(stage,status,kw,flush=True)
def remaining():return max(0,end-time.time())
def wait_no_queue():
 while time.time()<end:
  with (R/'queue.lock').open('a')as f:
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return
   except BlockingIOError:pass
  time.sleep(10)
 raise TimeoutError('no lane before cutoff')
def rows(stage,n=None):
 out=[]
 for p in (R/'runs'/stage).glob('*/summary.json'):
  try:s=json.loads(p.read_text())
  except ValueError:continue
  if s['status']=='complete' and (n is None or s['steps']==n):
   s['name']=p.parent.name;s['path']=str(p.parent);s['stage']=stage;out.append(s)
 return sorted(out,key=lambda r:r['mean_losses']['total'])
def rank_unique(rr,limit=12):
 vals=set();ret=[]
 for q in rr:
  # identical aggregate and exact baseline agreement is sufficient to avoid
  # expensive duplicate simulations in screening only.
  k=tuple(round(q['mean_losses'][x],12)for x in ('total','energy','carbon','comfort'))
  if k in vals:continue
  vals.add(k);ret.append(q)
  if len(ret)>=limit:break
 return ret
def queue(stage,configs,n,minutes,nb=None):
 if remaining()<90:return []
 if state['stages'].get(stage,{}).get('status')=='complete':return rows(stage,n)
 wait_no_queue()
 cdir=R/'portfolio_configs'/stage;cdir.mkdir(exist_ok=True,parents=True)
 for name,c in configs.items():(cdir/(name+'.json')).write_text(json.dumps(c,indent=2))
 names=R/'portfolio_configs'/(stage+'.json');names.write_text(json.dumps(list(configs)))
 # Resume only complete existing runs. Use a retry stage for interrupted
 # arms rather than overwriting evidence.
 if (R/'runs'/stage).exists():
  stale=[p for p in (R/'runs'/stage).iterdir()if p.is_dir()and not any(x['name']==p.name for x in rows(stage,n))]
  if stale:
   need={k:v for k,v in configs.items()if k not in {x['name']for x in rows(stage,n)}}
   if need:
    retry=stage+'_retry_'+str(int(time.time()))
    return rows(stage,n)+queue(retry,need,n,minutes,nb)
 dd=min(end,time.time()+minutes*60)
 argv=[str(py),str(R/'queue_stage.py'),'--stage',stage,'--steps',str(n),'--names',str(names),'--config-dir',str(cdir),'--workers','4','--deadline',str(dd)]
 if nb:argv+=['--notebook',str(nb)]
 update(stage,'running',count=len(configs),steps=n,deadline=dd)
 with (R/(stage+'.log')).open('a')as f:rc=subprocess.run(argv,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 rr=rows(stage,n)
 update(stage,'complete',exit_code=rc,verified=len(rr),planned=len(configs),best=[{k:v for k,v in q.items()if k in ('name','mean_losses','peak_excursion_K','same_baseline_action','tuning')}for q in rank_unique(rr,5)])
 return rr
def bank(stage,minutes,smoke=False):
 if remaining()<90:return None
 path=R/stage
 if (path/'progress.json').is_file():return path
 wait_no_queue();dd=min(end,time.time()+minutes*60)
 cmd=[str(py),str(R/'branch_bank.py'),'--out',str(path),'--deadline',str(dd),'--stride','12'if smoke else '24','--max-anchors','2'if smoke else '120','--horizon','12'if smoke else '36','--mode','smoke'if smoke else 'bank','--workers','3']
 update(stage,'running',deadline=dd)
 with (R/(stage+'.log')).open('a')as f:rc=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
 v=json.loads((path/'progress.json').read_text())if (path/'progress.json').is_file()else {}
 errors=[]
 for f in path.glob('[0-9]*.json'):
  q=json.loads(f.read_text())
  if q.get('error'):errors.append([f.name,q['error'].splitlines()[-1]])
 update(stage,'complete'if rc==0 else 'error',exit_code=rc,progress=v,child_errors=errors[:12],child_error_count=len(errors))
 return path if rc==0 else None
try:
 update('screen864','monitoring',note='Waiting for the original 120-arm queue; no duplicate work')
 wait_no_queue()
 screen=rows('screen864',864);update('screen864','complete',verified=len(screen),best=[(q['name'],q['mean_losses']['total'])for q in rank_unique(screen,10)])
 # Early branch interface probe before investing in counterfactual bank.
 smoke=bank('branch_smoke',8,True)
 # Full causal tests: screen leaders, raw behavior probes, and history-aware
 # reoccupancy risk. Run whole period, not only favorable opening/closing.
 cfg={}
 for q in rank_unique(screen,12):cfg['screen_'+q['name']]=q['tuning']
 for v in (.35,.75,1.0):
  cfg['forecast_history_'+str(v)]=dict(daily=dict(blend=0.,forecast_mix=v,forecast_count=True,days_min=2,span=1))
 cfg['daily_logit_light']=dict(daily=dict(blend=.2,mode='logit',projection=False,span=2,days_min=2,forecast_mix=.25,forecast_count=True))
 cfg['daily_project_light']=dict(daily=dict(blend=.15,mode='logit',projection=True,span=2,days_min=2,forecast_mix=.35,forecast_count=True))
 for days,cut,K,close,gap in [(3,.1,.6,False,6),(3,.1,1.2,False,6),(3,.1,1.8,False,6),(3,.16,1.2,False,4),(3,.2,1.7,False,4),(2,.1,.6,True,8),(2,.1,1.2,True,8),(3,.1,1.7,True,6),(4,.1,1.7,False,4),(3,.1,2.4,False,8),(3,.1,1.5,False,3),(3,.12,1.5,True,3)]:
  name=f'hazard_d{days}_r{cut}_K{K}_c{int(close)}_g{gap}'
  cfg[name]=dict(hazard=dict(min_days=days,risk_cut=cut,max_K=K,close_only=close,gap=gap,pmax=.15,heat_max=.42,recovery_weight=.25,leak=.025,core_scale=.8,release_fraction=.9))
 for mode in ('light','medium','warm','reserve'):
  cfg['motif_fixed_'+mode]=dict(branch=dict(fixed=mode))
 full=queue('full_initial',cfg,4109,min(100,remaining()/60*.42))
 # Branch bank runs with incumbent frozen V81 from original exact trajectory.
 # Do not train ranker if smoke did not prove parent and child semantics.
 if smoke is not None and state['stages'].get('branch_smoke',{}).get('child_error_count',1)==0 and remaining()>30*60:
  path=bank('branch_bank_full',min(105,remaining()/60*.48))
  if path is not None:
   mdir=R/'branch_model';update('branch_training','running')
   with (R/'branch_training.log').open('a')as f:rc=subprocess.run([str(py),str(R/'train_branch.py'),str(path),'--out',str(mdir)],env=env,stdout=f,stderr=subprocess.STDOUT).returncode
   update('branch_training','complete'if rc==0 else 'error',exit_code=rc)
   if rc==0:
    cfg2={}
    for model in ('fit_week1','fit_all_development'):
     for gain,cd in ((.00005,24),(.00015,36),(.00035,36),(.00005,12)):
      cfg2[f'{model}_g{gain}_c{cd}']=dict(branch=dict(model='branch_model/'+model+'.json',min_gain=gain,cooldown=cd))
    if full:
     seed=full[0]['tuning']
     if 'branch'not in seed:cfg2['ranker_plus_best']=dict(seed)|dict(branch=dict(model='branch_model/fit_week1.json',min_gain=.00005,cooldown=24))
    full+=queue('ranker_full',cfg2,4109,min(45,remaining()/60*.36))
 # Raw heat refit from Attempt 3 had actual independently trained gains.
 # Stacking is tested, not assumed additive.
 nb=root/'attempt_3/built/V82_A3_raw_heat.ipynb'
 if nb.is_file()and remaining()>18*60:
  cfg3={'raw_heat':{}}
  for q in rank_unique(full,7):
   if 'branch' in q['tuning'] and q['tuning']['branch'].get('model','').endswith('fit_all_development.json'):continue
   cfg3['stack_'+q['name']]=q['tuning']
  full+=queue('raw_heat_stack',cfg3,4109,min(45,remaining()/60*.38),nb)
 # Adaptive global parameter search around the best actual causal settings.
 # First screen prefixes, then complete every selected candidate.
 if remaining()>15*60:
  rng=random.Random(92173);best=rank_unique(full,6)
  if not best:best=rank_unique(screen,6)
  mutate={}
  for n in range(32):
   q=copy.deepcopy(best[n%len(best)]['tuning']) if best else {}
   q.setdefault('v83',{});q.setdefault('actor',{})
   a=q['actor'];v=q['v83']
   if n%4==0 or rng.random()<.35:a['base_margin']=rng.choice([.005,.009,.015,.025,.04,.06])
   if n%4==1 or rng.random()<.3:a['sigma_mult']=rng.choice([.25,.4,.6,.85,1.,1.4])
   if rng.random()<.45:v['pulse_blend_close']=rng.choice([.7,.85,.95,.99,1.])
   if rng.random()<.45:v['pocc_max_close']=rng.choice([.06,.1,.15,.25,.35])
   if rng.random()<.45:v['max_relax_K_close']=rng.choice([.5,1.0,1.5,2.,2.8])
   if rng.random()<.4:v['recovery_weight_close']=rng.choice([.05,.15,.3,.6])
   if rng.random()<.35:v['state_scale']=rng.choice([.7,.85,1.,1.15,1.35])
   if rng.random()<.35:v['r4_open_margin']=rng.choice([.01,.025,.045,.075])
   if 'hazard'in q:
    h=q['hazard'];h['max_K']=rng.choice([.6,1.2,1.8,2.4]);h['risk_cut']=rng.choice([.07,.1,.15,.2]);h['gap']=rng.choice([3,5,8,12])
   # Exclude calibrated selector from fast mutations: support learned on
   # different temperature histories, needs full requalification.
   if 'branch'in q and q['branch'].get('model'):q.pop('branch')
   mutate['evolve_%02d'%n]=q
  evo=queue('evolve_screen2016',mutate,2016,min(50,remaining()/60*.5))
  cfg4={'evo_'+q['name']:q['tuning']for q in rank_unique(evo,8)}
  if cfg4 and remaining()>7*60:full+=queue('evolve_full',cfg4,4109,min(60,remaining()/60))
 # Final measured ranking only complete 4109 runs, stock physics.
 allfull=[]
 for st in (R/'runs').iterdir():
  if st.is_dir():allfull+=rows(st.name,4109)
 allfull.sort(key=lambda q:q['mean_losses']['total'])
 summary={'target':.005511301218867411*.92,'promoted_v81':.005357665198050292,'original_v81':.005511301218867411,'complete_full_runs':len(allfull),'best':[{k:v for k,v in q.items()if k in ('name','stage','mean_losses','peak_excursion_K','same_baseline_action','tuning','notebook_sha','runtime_seconds','counters')}for q in rank_unique(allfull,20)],'completed_at_utc':datetime.utcnow().isoformat()+'Z'}
 (R/'portfolio_final.json').write_text(json.dumps(summary,indent=2))
 state['status']='complete';state['stage']='final';state['summary']=summary
 statepath.write_text(json.dumps(state,indent=2));print(json.dumps(summary,indent=2),flush=True)
except BaseException:
 state['status']='error';state['error']=traceback.format_exc();statepath.write_text(json.dumps(state,indent=2));raise
finally:manager.close()
