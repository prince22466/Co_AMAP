"""Same closed-loop gateway test; energy and hidden labels stay evaluator-side."""
import argparse,collections,hashlib,json,math,os,random,sys,time,traceback,socket
from pathlib import Path
import numpy as np
from datetime import datetime
import resource
wall_start=time.monotonic()
p=argparse.ArgumentParser()
p.add_argument('--profile',action='store_true');p.add_argument('--steps',type=int,default=4109);p.add_argument('--deadline',type=float,required=True)
p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=184271)
p.add_argument('--notebook',required=True);p.add_argument('--physics',choices=('stock','balanced','meter'),default='stock')
p.add_argument('--reference',type=Path);p.add_argument('--case',default='building_train_8/singapore_7')
p.add_argument('--controller-mode',default='base');p.add_argument('--tuning',type=Path);p.add_argument('--thin',action='store_true');p.add_argument('--branch-model',type=Path);p.add_argument('--branch-fixed',choices=('light','medium','warm','warm4','reserve','local','off','equiv'));p.add_argument('--branch-min-gain',type=float);p.add_argument('--branch-cooldown',type=int)
a=p.parse_args();r=Path.cwd().resolve();out=Path(a.out).resolve();out.mkdir(exist_ok=False,parents=True)
inv=json.loads((Path(__file__).parent/'compute.json').read_text())
assert inv['date']=='2027-01-01' and inv['authorized_minutes']==60 and inv['resources'][0]['hostname']==socket.gethostname() and 1<=inv['max_parallel']<=4
assert time.time()<a.deadline<=datetime.fromisoformat(inv['absolute_deadline_utc']).timestamp()
assert a.case.startswith('building_train_') and '/' in a.case
if a.reference is not None:a.reference=a.reference.resolve()
if a.tuning is not None:a.tuning=a.tuning.resolve()
if a.branch_model is not None:a.branch_model=a.branch_model.resolve()
data=r/'Co_Kaggle/g8/competition_material/Data'
os.chdir(data);sys.path[:0]=[str(data),str(r)]
from Co_Kaggle.g8.rl.common.simulator import load_controller,validate_action,weighted_losses
from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data
sys.path.insert(0,str(Path(__file__).parent.parent/'attempt_5'))
from energy_balance import install
install(a.physics)
random.seed(a.seed);np.random.seed(a.seed)
cfg=data/'smart_buildings/training_scenarios'/a.case/'config.gin';assert cfg.is_file()
env=load_hybrid_environment(cfg);env.metrics_path=None;env._occupancy_normalization_constant=125.
meta=create_building_meta_data(env,cfg.parent);spec=env.action_spec()
nb=Path(a.notebook).resolve() if Path(a.notebook).is_absolute() else r/a.notebook
cl=load_controller(81,path=nb);g=cl.get_action.__globals__
tune=json.loads(a.tuning.read_text()) if a.tuning else {}
R=Path(__file__).parent.resolve()
if tune.get('daily'):
 exec(compile((R/'daily_belief.py').read_text(),'daily_belief.py','exec'),g)
 g['DAILY_BELIEF_CONFIG']=tune['daily']
 exec(compile((R/'belief_hook.py').read_text(),'belief_hook.py','exec'),g)
if tune.get('branch'):
 b=tune['branch'];assert set(b)<={'model','fixed','min_gain','cooldown','rich'}
 if b.get('model'):a.branch_model=(R/Path(b['model'])).resolve()
 if b.get('fixed'):a.branch_fixed=b['fixed']
 if b.get('min_gain') is not None:a.branch_min_gain=float(b['min_gain'])
 if b.get('cooldown') is not None:a.branch_cooldown=int(b['cooldown'])
if a.branch_model or a.branch_fixed or tune.get('hazard') or tune.get('teacher') or tune.get('opening') or tune.get('empirical'):
 exec(compile((R/'branch_policy.py').read_text(),'branch_policy.py','exec'),g)
 g['BRANCH_RICH_FEATURES']=bool(tune.get('branch',{}).get('rich',False))
 if a.branch_model:
  exec(compile((R/'branch_selector.py').read_text(),'branch_selector.py','exec'),g)
  md=json.loads(a.branch_model.read_text())
  if a.branch_min_gain is not None:md['min_gain']=a.branch_min_gain
  if a.branch_cooldown is not None:md['cooldown']=a.branch_cooldown
  g['BRANCH_CONTROL']['selector']=g['BranchSelector'](md)
 else:g['BRANCH_CONTROL']['mode']=a.branch_fixed
if tune.get('hazard'):
 exec(compile((R/'hazard_history.py').read_text(),'hazard_history.py','exec'),g)
 g['HAZARD_CONFIG']=tune['hazard']
 exec(compile((R/'hazard_service.py').read_text(),'hazard_service.py','exec'),g)
if tune.get('teacher'):
 tc=tune['teacher'];md=json.loads((R/tc['model']).read_text())
 exec(compile((R/'teacher_features.py').read_text(),'teacher_features.py','exec'),g)
 exec(compile((R/'teacher_model.py').read_text(),'teacher_model.py','exec'),g)
 g['TEACHER_CONFIG']=tc;g['TEACHER_MODELS']=(g['PortableForest'](md['room']),g['PortableForest'](md['ahu']),md)
 exec(compile((R/'teacher_policy.py').read_text(),'teacher_policy.py','exec'),g)
 cl=g['TransferPolicy']
if tune.get('opening'):
 g['OPENING_CORRIDOR_CONFIG']=tune['opening']
 exec(compile((R/'opening_corridor.py').read_text(),'opening_corridor.py','exec'),g)
if tune.get('empirical'):
 ec=tune['empirical'];md=json.loads((R/ec['model']).read_text())
 exec(compile((R/'teacher_features.py').read_text(),'teacher_features.py','exec'),g)
 exec(compile((R/'teacher_model.py').read_text(),'teacher_model.py','exec'),g)
 g['EMP_CONFIG']=ec;g['EMP_META']={k:v for k,v in md.items()if k!='forest'};g['EMP_MODEL']=g['PortableForest'](md['forest'])
 exec(compile((R/'empirical_policy.py').read_text(),'empirical_policy.py','exec'),g);cl=g['TransferPolicy']
if tune.get('fusion'):
 exec(compile((R/'fusion_policy.py').read_text(),'fusion_policy.py','exec'),g)
 g['install_fusion'](g['HybridContext'],tune['fusion'])
if tune.get('streak'):
 assert 'V82_STREAK_CONFIG' in g
 g['V82_STREAK_CONFIG']=tune['streak']
assert set(tune)<= {'v83','actor','daily','branch','hazard','teacher','opening','empirical','fusion','streak'}
assert set(tune.get('actor',{}))<= {'horizon','base_margin','sigma_mult','terminal_discount','min_gain_frac','max_step0_dev','comfort_risk_mult'}
if tune.get('v83'):
 assert all(isinstance(v,(bool,float,int,str))for v in tune['v83'].values())
 g['V83_CONFIG'].update(tune['v83'])
pol=cl(meta,spec)
for k,v in tune.get('actor',{}).items():
 assert isinstance(v,(float,int)) and math.isfinite(v)
 setattr(pol.actor,k,v)
obs,_=env.reset()
# Locate the real simulator by its public wrapper; policy receives only obs.
# Read diagnostics strictly evaluator-side, after env.step.
building=env.building;sim=getattr(building,'simulator',None) or getattr(building,'_simulator',None)
if sim is None:
    raise RuntimeError(f'No simulator handle on {type(building).__name__}')
boil=sim._hvac.hot_water_system._heat_source
assert hasattr(boil,'_a5_last')
(out/'meta_public.json').write_text(json.dumps({k:v for k,v in meta.items() if k in ('observation_field_names','action_field_names')},default=str))
actor_ids=[str(meta['observation_field_names'][z['temperature']]).split('_zone_air_temperature_sensor')[0].replace('VAV_','room_')for u in pol.baseline.ahus for z in u['zones']]
ref=None if a.reference is None else [json.loads(l)for l in a.reference.open()]
if ref is not None:assert len(ref)>=a.steps
def atomic(path,x):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(x,allow_nan=False));tmp.replace(path)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
start=time.monotonic();counter=collections.Counter();tot=np.zeros(4);meters=np.zeros(5);peak_max=0.;last='';latencies=[];balances=collections.Counter()
def progress(status='running'):
 n=counter['steps'];c=g.get('V82_COUNTER',{})
 report={'case':a.case,'mode':a.controller_mode,'physics':a.physics,'status':status,'seed':a.seed,'steps':n,'target':a.steps,'last_timestamp':last,
 'mean_losses':dict(zip(['total','energy','carbon','comfort'],(tot/max(n,1)).tolist())),
 'meter_kWh':dict(zip(['gas','fan','chiller','pump','coil_heat'],meters.tolist())),
 'peak_excursion_K':peak_max,'runtime_seconds':time.monotonic()-start,'inclusive_runtime_seconds':time.monotonic()-wall_start,'peak_rss_MiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.,'mean_controller_ms':float(np.mean(latencies))if latencies else 0.,
 'same_baseline_action':counter['same_baseline_action'],'water_on_steps':counter['water_on_steps'],'counters':dict(c),'physical_balance':dict(balances),
 'notebook_sha':sha(nb),'config_sha':sha(cfg),'tuning':tune,'tuning_sha':sha(a.tuning)if a.tuning else None,'branch_model_sha':sha(a.branch_model)if a.branch_model else None,'branch_fixed':a.branch_fixed,'branch_min_gain':a.branch_min_gain,'branch_cooldown':a.branch_cooldown}
 cfg0=g.get('V83_CONFIG');report['v83_config']=cfg0 if isinstance(cfg0,dict)else None
 atomic(out/'summary.json',report);print(json.dumps(report),flush=True)
status='complete'
import cProfile
prof=cProfile.Profile() if a.profile else None
try:
 with (out/'trace.jsonl').open('w',buffering=1)as f:
  for i in range(a.steps):
   if time.time()>a.deadline-30:status='deadline_prefix';break
   t0=time.perf_counter()
   if prof is not None:prof.enable()
   action=validate_action(pol.get_action(obs.copy()),spec)
   if prof is not None:prof.disable()
   lat=(time.perf_counter()-t0)*1000.;latencies.append(lat)
   newobs,rew,done,trunc,_=env.step(action)
   info,resp=env.get_reward_info_and_response()
   parts=weighted_losses(resp.normalized_productivity_regret,resp.normalized_energy_cost,resp.normalized_carbon_emission,env.reward_function.weights)
   rooms=sorted(info.zone_reward_infos);zones=[info.zone_reward_infos[z]for z in rooms]
   peak=max([max(0.,q.heating_setpoint_temperature-q.zone_air_temperature,q.zone_air_temperature-q.cooling_setpoint_temperature)for q in zones if q.average_occupancy>0]or[0.])
   gas=sum(float(v.natural_gas_heating_energy_rate)for v in info.boiler_reward_infos.values())/12000.
   pump=sum(float(v.pump_electrical_energy_rate)for v in info.boiler_reward_infos.values())/12000.
   fan=sum(float(v.blower_electrical_energy_rate)for v in info.air_handler_reward_infos.values())/12000.
   chill=sum(abs(float(v.air_conditioning_electrical_energy_rate))for v in info.air_handler_reward_infos.values())/12000.
   tank=dict(boil._a5_last or {})
   assert all(math.isfinite(v)for v in tank.values()if isinstance(v,(int,float)))
   coil=float(tank.get('coil_W',0.))/12000.
   balances['max_abs_residual_J']=max(balances['max_abs_residual_J'],abs(float(tank.get('residual_J',0.))))
   balances['total_loss_kWh']+=float(tank.get('loss_W',0.))/12000.
   balances['total_dump_kWh']+=float(tank.get('dump_W',0.))/12000.
   balances['total_balanced_charge_kWh']+=float(tank.get('charge_W',0.))/12000.
   if i==0:balances['initial_tank_K']=tank.get('start_K',0.)
   balances['final_tank_K']=tank.get('end_K',0.)
   counter['water_on_steps']+=int(action['discrete_action'][pol.baseline.water_run])
   rec={'timestamp':str(env.current_simulation_timestamp),'total':-float(rew),'energy':float(parts['energy']),'carbon':float(parts['carbon']),'comfort':float(parts['comfort']),'peak_excursion':float(peak),'gas_kWh':gas,'fan_kWh':fan,'chiller_kWh':chill,'pump_kWh':pump,'coil_kWh':coil,'tank':tank,'room_temp':[float(q.zone_air_temperature)for q in zones],'room_occ':[float(q.average_occupancy)for q in zones],'action':{k:v.tolist()for k,v in action.items()},'public_obs':np.asarray(obs,np.float32).tolist(),'controller_ms':lat}
   pp=getattr(pol.actor,'_v83_pocc',None);mu=getattr(pol.actor,'_v83_count_forecast',None)
   if (np.shape(pp)==(len(actor_ids),) and np.shape(mu)==(len(actor_ids),) and np.isfinite(pp).all() and np.isfinite(mu).all() and set(actor_ids)==set(info.zone_reward_infos)):
    rec['estimated_count']=np.asarray(mu,float).tolist();rec['estimated_occupied_probability']=np.asarray(pp,float).tolist();rec['actor_order_occupancy']=[float(info.zone_reward_infos[k].average_occupancy)for k in actor_ids]
   if ref is not None:
    base=ref[i]
    if rec['timestamp']!=base['timestamp'] or rec['room_occ']!=base['room_occ']:raise AssertionError(('exogenous mismatch',i))
    counter['same_baseline_action']+=int(rec['action']==base['action'])
   if a.thin:
    rec.pop('public_obs',None);rec.pop('room_temp',None);rec.pop('actor_order_occupancy',None);rec.pop('estimated_count',None);rec.pop('estimated_occupied_probability',None)
   f.write(json.dumps(rec,allow_nan=False,separators=(',',':'))+'\n')
   counter['steps']+=1;tot+=np.array([rec[k]for k in ('total','energy','carbon','comfort')]);meters+=np.array([gas,fan,chill,pump,coil]);peak_max=max(peak_max,peak);last=rec['timestamp'];obs=newobs
   if i%144==143:progress()
   if done or trunc:
    if i+1<a.steps:raise RuntimeError('early termination')
    break
except BaseException:
 status='error';(out/'error.txt').write_text(traceback.format_exc());raise
finally:
 progress(status);env.close()
 if prof is not None:
  import pstats
  prof.dump_stats(str(out/'controller.prof'))
  with (out/'profile.txt').open('w') as f:pstats.Stats(prof,stream=f).sort_stats('cumulative').print_stats(90)
