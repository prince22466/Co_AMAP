"""Resumable, bounded local simulator job queue. One process per authorized lane."""
import subprocess,os,json,time,sys,socket,argparse
from pathlib import Path
from datetime import datetime
p=argparse.ArgumentParser()
p.add_argument('--stage',required=True);p.add_argument('--steps',type=int,required=True)
p.add_argument('--names',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
p.add_argument('--config-dir',type=Path,default=Path('sweep_config'))
p.add_argument('--physics',default='stock');p.add_argument('--notebook',type=Path)
p.add_argument('--runner',type=Path,default=Path('run_tune.py'));p.add_argument('--deadline',type=float)
a=p.parse_args()
R=Path(__file__).parent.resolve();root=R.parent;repo=root/'repo';py=root/'.venv/bin/python';invp=root/'attempt_5/compute.json'
names=json.loads(a.names.read_text());conf=a.config_dir.resolve();runner=a.runner.resolve()
if not names or not isinstance(names,list) or len(set(names))!=len(names):raise ValueError('invalid names')
assert all(isinstance(n,str) and all(c.isalnum() or c in '_.+-' for c in n) for n in names)
nb=a.notebook.resolve() if a.notebook else repo/'Co_Kaggle/g8/submissions/submission-nb - Version 81.ipynb'
ref=root/'attempt_4/SG7_base_4109/trace.jsonl'
dest=R/'runs'/a.stage;dest.mkdir(parents=True,exist_ok=True)
lock=R/'queue.lock'
import fcntl
with lock.open('w')as lf:
 try:fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:raise SystemExit('queue already active')
 env=os.environ.copy();env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MPLCONFIGDIR='/tmp/hvac_mpl')
 # Additional archive-trained candidate portfolio. Parent holds the
 # exclusive queue lock, so the four replay workers cannot overlap other
 # simulations. Record any failure and keep unaffected experiments running.
 if a.stage=='full_initial' and (R/'all_trajectories.npz').is_file() and (R/'round2_trajectories.npz').is_file():
  inv=json.loads(invp.read_text())
  cap=datetime.fromisoformat(inv['absolute_deadline_utc']).timestamp()
  if a.deadline is not None:cap=min(cap,a.deadline)
  prep_deadline=min(cap-120,time.time()+18*60)
  if prep_deadline>time.time()+180 and not (R/'teacher_configs.json').is_file():
   log=(R/'teacher_prepare.log').open('ab')
   rc=subprocess.run([str(py),str(R/'teacher_prepare.py'),'--deadline',str(prep_deadline)],env=env,stdout=log,stderr=subprocess.STDOUT).returncode
   log.close();print('teacher_prepare',rc,flush=True)
  if (R/'teacher_configs.json').is_file():
   extra=json.loads((R/'teacher_configs.json').read_text())
   for name,cfg in extra.items():
    if name not in names:
     (conf/(name+'.json')).write_text(json.dumps(cfg,indent=2));names.append(name)
 if a.stage=='full_initial':
  # Matched ablation: above-floor release versus coordinated floor SAT reset.
  for name,allow in [('hazard_floor_allowed',True),('hazard_above_floor_only',False)]:
   if name not in names:
    data=dict(hazard=dict(min_days=3,risk_cut=.10,max_K=1.8,gap=5,pmax=.15,heat_max=.42,recovery_weight=.25,leak=.025,core_scale=.8,release_fraction=.9,allow_floor=allow))
    (conf/(name+'.json')).write_text(json.dumps(data,indent=2));names.append(name)
 if a.stage=='full_initial':
  # First-arrival identities are poorly repeatable in SG7 (diagnostic
  # overlap ~0.11), so test outcome-weighted opening corridors without
  # relying on an exact room schedule. New variants include after opening.
  extra=[]
  for K,risk,post,off in [(.25,1.,True,False),(.45,1.,True,False),(.65,1.,True,False),(.45,.65,True,False),(.55,.65,False,False),(.75,.55,False,True),(.35,1.15,False,False)]:
   name=f'opening_corridor_K{K}_r{risk}_post{int(post)}_off{int(off)}'
   if name not in names:
    data=dict(opening=dict(soft_K=K,risk_weight=risk,post_only=post,post_off=off,risk_budget=min(.2,K*.35),head_max=.7,hours_after=.8,tail=8,debt_tol=.12,warm_sat=True,scale_menu=True))
    (conf/(name+'.json')).write_text(json.dumps(data,indent=2));extra.append(name)
  names=names[:min(5,len(names))]+extra+names[min(5,len(names)):]
 if a.stage in ('ranker_full','raw_heat_stack'):
  # Combine validated complementary phase variants. Read completed factual
  # score receipts only outside policy, and then run actual joint closed loop.
  full=[]
  base_loss=.005357665198050292
  for fp in (R/'runs'/'full_initial').glob('*/summary.json'):
   q0=json.loads(fp.read_text())
   if q0.get('status')!='complete' or q0.get('steps')!=4109:continue
   if q0['mean_losses']['total']>base_loss*1.012:continue
   full.append((q0,fp.parent))
  def phase_loss(row,which):
   q0,path=row;v=0.
   with (path/'trace.jsonl').open()as f:
    for line in f:
     q=json.loads(line);h=int(q['timestamp'][11:13])+int(q['timestamp'][14:16])/60
     if (5<=h<7 if which=='open' else 15<=h<19):v+=float(q['total'])
   return v
  op=[q for q in full if q[0]['tuning'].get('opening') or q[0]['tuning'].get('daily')]
  hz=[q for q in full if q[0]['tuning'].get('hazard')]
  if op and hz:
   o=min(op,key=lambda q:phase_loss(q,'open'));h=min(hz,key=lambda q:phase_loss(q,'close'))
   comb=dict(o[0]['tuning']);comb.update(h[0]['tuning'])
   name='phase_combo_corridor_hazard'
   if name not in names:
    (conf/(name+'.json')).write_text(json.dumps(comb,indent=2));names.insert(0,name)
   best=min(full,key=lambda q:q[0]['mean_losses']['total'])
   if best[0]['tuning'].get('v83') or best[0]['tuning'].get('actor'):
    merged=dict(comb)
    for k in ('v83','actor'):
     if best[0]['tuning'].get(k):merged[k]=dict(comb.get(k,{}))|best[0]['tuning'][k]
    name='phase_combo_plus_tuned'
    if name not in names:(conf/(name+'.json')).write_text(json.dumps(merged,indent=2));names.insert(1,name)
  if a.stage=='raw_heat_stack':
   # Across stages, choose actual best complete not list insertion order.
   allrows=full[:]
   for fp in (R/'runs'/'ranker_full').glob('*/summary.json'):
    q0=json.loads(fp.read_text())
    if q0.get('status')=='complete' and q0.get('steps')==4109:allrows.append((q0,fp.parent))
   if allrows:
    best=min(allrows,key=lambda q:q[0]['mean_losses']['total']);name='actual_best_stack'
    if name not in names:(conf/(name+'.json')).write_text(json.dumps(best[0]['tuning'],indent=2));names.insert(0,name)
 if a.stage in ('ranker_full','raw_heat_stack'):
  # Long initial queue may stop at its stage cutoff; preserve the most
  # promising unevaluated learned suggestions rather than silently dropping
  # them. All are still actual matched stock simulations.
  if (R/'teacher_configs.json').is_file():
   extra=json.loads((R/'teacher_configs.json').read_text())
   missing=[]
   for n,cfg in extra.items():
    f=R/'runs'/'full_initial'/n/'summary.json'
    done0=json.loads(f.read_text())if f.is_file()else {}
    if done0.get('status')=='complete' and done0.get('steps')==4109:continue
    nn='deferred_'+n
    if nn not in names:
     (conf/(nn+'.json')).write_text(json.dumps(cfg,indent=2));missing.append(nn)
   names=missing+names
  if a.stage=='ranker_full':
   direct=[]
   for mode in ('opening_direct85','opening_direct65','opening_delay','closing_direct'):
    n='direct_'+mode
    if n not in names:
     (conf/(n+'.json')).write_text(json.dumps(dict(branch=dict(fixed=mode)),indent=2));direct.append(n)
   names=direct+names
 if a.stage=='ranker_full':
  for model in ('fit_week1_tree.json','fit_all_tree.json'):
   if (R/'branch_model'/model).is_file():
    n='leaf_ranker_'+model.split('.')[0]
    if n not in names:
     (conf/(n+'.json')).write_text(json.dumps(dict(branch=dict(model='branch_model/'+model,min_gain=.00005,cooldown=36)),indent=2));names.insert(0,n)
 q=[];finished={};active={}
 for n in names:
  path=dest/n
  if (path/'summary.json').is_file():
   s=json.loads((path/'summary.json').read_text())
   if s['status']=='complete' and s['steps']==a.steps:finished[n]=s;continue
   raise SystemExit(f'existing noncomplete result {path}; use a fresh retry stage')
  if path.exists():raise SystemExit(f'existing unverified result {path}')
  if not (conf/(n+'.json')).is_file():raise SystemExit(f'missing config {n}')
  q.append(n)
 def save():
  data={'stage':a.stage,'steps':a.steps,'total':len(names),'complete':len(finished),'active':{n:v[0].pid for n,v in active.items()},'queued':q,'last_update_utc':datetime.now().astimezone().isoformat(),
        'best':sorted([{'name':n,'loss':s.get('mean_losses',{}).get('total'),'peak_excursion_K':s.get('peak_excursion_K')}for n,s in finished.items() if s.get('status')=='complete'],key=lambda x:x['loss'])[:12]}
  tmp=dest/'queue_status.tmp';tmp.write_text(json.dumps(data,indent=2));tmp.replace(dest/'queue_status.json')
 try:
  while q or active:
   # reopen inventory before every dispatch; resource, identity, date and cutoff.
   inv=json.loads(invp.read_text());assert inv['date']=='2027-01-01' and inv['authorized_minutes']==360 and inv['resources'][0]['hostname']==socket.gethostname() and inv['resources'][0]['enabled'] is True
   deadline=datetime.fromisoformat(inv['absolute_deadline_utc']).timestamp()
   if a.deadline is not None:deadline=min(deadline,a.deadline)
   workers=min(a.workers,inv['max_parallel'],4)
   while q and len(active)<workers and time.time()<deadline-60:
    n=q.pop(0);path=dest/n
    log=(dest/(n+'.log')).open('wb')
    argv=[str(py),str(runner),'--steps',str(a.steps),'--deadline',str(deadline),'--notebook',str(nb),'--reference',str(ref),'--out',str(path),'--physics',a.physics,'--tuning',str(conf/(n+'.json')),'--controller-mode',n,'--thin']
    proc=subprocess.Popen(argv,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT)
    active[n]=(proc,log)
   for n,(proc,log) in list(active.items()):
    rc=proc.poll()
    if rc is None:continue
    log.close();del active[n]
    s=json.loads((dest/n/'summary.json').read_text())if (dest/n/'summary.json').exists()else {'status':'error','steps':0}
    s['exit_code']=rc;finished[n]=s
    print(a.stage,n,rc,s.get('status'),s.get('steps'),s.get('mean_losses',{}).get('total'),flush=True)
   if time.time()>deadline-30:
    q.clear()
    if time.time()>deadline:
     for proc,log in active.values():
      if proc.poll() is None:proc.terminate()
   save()
   if active or q:time.sleep(3)
 finally:
  for proc,log in active.values():
   if proc.poll() is None:proc.terminate()
   log.close()
  save()
