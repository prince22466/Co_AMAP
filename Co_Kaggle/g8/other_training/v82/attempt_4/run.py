"""Private matched closed-loop runner: policy sees only public gateway obs.
Reference/evaluator labels are held exclusively by this runner after act().
"""
import argparse,collections,hashlib,json,math,os,random,sys,time,traceback,socket
from pathlib import Path
import numpy as np
from datetime import datetime, timezone
p=argparse.ArgumentParser()
p.add_argument('--mode',choices=('off','bias','service','joint','teacher','expected','prefer','marginal','sequence','imitation','opening','v83'),required=True)
p.add_argument('--steps',type=int,default=4109);p.add_argument('--deadline',type=float,required=True)
p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=184271)
p.add_argument('--teacher',type=Path,default=None)
p.add_argument('--notebook',default='V82_research.ipynb')
p.add_argument('--teacher-runtime',choices=('teacher_runtime','teacher_runtime_multi','teacher_runtime_independent'),default='teacher_runtime')
p.add_argument('--case',default='building_train_8/singapore_7')
p.add_argument('--reference',type=Path,default=None)
p.add_argument('--no-reference',action='store_true')
p.add_argument('--config',type=Path,default=None)
p.add_argument('--count-model',type=Path,default=None)
p.add_argument('--prior-model',type=Path,default=None)
p.add_argument('--target-model',type=Path,default=None)
p.add_argument('--heat-model',type=Path,default=None)
p.add_argument('--rom-model',type=Path,default=None)
a=p.parse_args()
r=Path.cwd().resolve();root=r;out=Path(a.out).resolve();out.mkdir(exist_ok=False,parents=True)
inv=json.loads((Path(__file__).parent/'compute.json').read_text());assert inv['date']==datetime.now(timezone.utc).date().isoformat() and 0<inv['authorized_minutes']<=1440 and inv['resources'][0]['hostname']==socket.gethostname() and 1<=inv['max_parallel']<=4
assert time.time()<a.deadline<=datetime.fromisoformat(inv['absolute_deadline_utc']).timestamp()
if a.reference is not None:a.reference=a.reference.resolve()
assert a.no_reference or a.reference is not None
if a.config is not None:a.config=a.config.resolve()
if a.count_model is not None:a.count_model=a.count_model.resolve()
if a.prior_model is not None:a.prior_model=a.prior_model.resolve()
if a.target_model is not None:a.target_model=a.target_model.resolve()
if a.heat_model is not None:a.heat_model=a.heat_model.resolve()
if a.rom_model is not None:a.rom_model=a.rom_model.resolve()
data=root/'Co_Kaggle/g8/competition_material/Data'
os.chdir(data);sys.path[:0]=[str(data),str(root)]
from Co_Kaggle.g8.rl.common.simulator import load_controller,validate_action,weighted_losses
from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data
random.seed(a.seed);np.random.seed(a.seed)
assert len(a.case.split('/'))==2 and all(v.replace('_','').isalnum()for v in a.case.split('/'))
cfg=data/'smart_buildings/training_scenarios'/a.case/'config.gin'
assert cfg.is_file()
env=load_hybrid_environment(cfg);env.metrics_path=None;env._occupancy_normalization_constant=125.
meta=create_building_meta_data(env,cfg.parent);spec=env.action_spec()
nb=Path(a.notebook).resolve() if Path(a.notebook).is_absolute() else r/a.notebook;cl=load_controller(81,path=nb);g=cl.get_action.__globals__;assert a.mode=='v83' and a.config is None and a.teacher is None
assert g['V83_CONFIG']['r4_open'] is True
assert a.teacher is None
pol=cl(meta,spec);obs,_=env.reset()
actor_ids=[str(meta['observation_field_names'][z['temperature']]).split('_zone_air_temperature_sensor')[0].replace('VAV_','room_')for u in pol.baseline.ahus for z in u['zones']]

# Strictly evaluator-side reference. Never attached to policy.
ref=None if a.no_reference else [json.loads(l)for l in (a.reference or root/'delayed/results/baseline.jsonl').open()]
if ref is not None:assert len(ref)>=a.steps
def atomic(path,x):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(x,allow_nan=False));tmp.replace(path)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
start=time.monotonic();counter=collections.Counter();tot=np.zeros(4);peak_max=0.;last='';latencies=[]
def progress(status='running'):
 n=counter['steps'];c=g.get('V82_COUNTER',{});db=getattr(pol,'v81_experience',None)
 report={'case':a.case,'mode':a.mode,'status':status,'seed':a.seed,'steps':n,'target':a.steps,'last_timestamp':last,
 'mean_losses':dict(zip(['total','energy','carbon','comfort'],(tot/max(n,1)).tolist())),
 'peak_excursion_K':peak_max,'runtime_seconds':time.monotonic()-start,'mean_controller_ms':float(np.mean(latencies))if latencies else 0.,
 'same_baseline_action':counter['same_baseline_action'],'counters':dict(c),'attempt4_counters':{k:v for k,v in c.items() if k.startswith('a4_') or k.startswith('r4_open_') or k.startswith('v83_release_')},'trusted_bias_rooms':int(np.sum((db.bias_n>=db.MIN_BIAS)&(db.bias_corrected<db.bias_native))) if db is not None and hasattr(db,'bias_n') else 0,
 'notebook_sha':sha(nb),'config_sha':sha(cfg),'teacher_sha':sha(a.teacher)if a.teacher else None,'v83_config':g['V83_CONFIG'],'count_model_sha':sha(a.count_model)if a.count_model else None,'prior_model_sha':sha(a.prior_model)if a.prior_model else None,'target_model_sha':sha(a.target_model)if a.target_model else None}
 est=getattr(getattr(pol.actor,'response',None),'_a3_estimator',None)
 if est is not None:
  report['a3_estimator']={'native_MAE_K':est.native_all/max(1,est.all_n),'rls_MAE_K':est.model_all/max(1,est.all_n),'eval_rooms':est.all_n,
   'excitation_updates':int(est.count.sum()),'trusted_rooms':int(est.trust.sum()),'mean_predictive_sigma_K':float(np.mean(est.sigma)),
   'mean_param_sigma_K':float(np.mean(est.param_sigma)),'mean_coverage':float(np.mean(est.cov_hits)),
   'lag2_MAE_K':est.lag2_sum/max(1,est.lag_n),'wrong_lag1_MAE_K':est.lag1_sum/max(1,est.lag_n),'lag_diag_n':est.lag_n}
 re=getattr(getattr(pol.actor,'response',None),'_a3_residual',None)
 if re is not None:report['a3_residual_estimator']={'native_MAE_K':re.native_all/max(1,re.all_n),'rls_MAE_K':re.model_all/max(1,re.all_n),'eval_rooms':re.all_n,'excitation_updates':int(re.count.sum()),'trusted_rooms':int(re.trust.sum()),'mean_predictive_sigma_K':float(np.mean(re.sigma)),'mean_param_sigma_K':float(np.mean(re.param_sigma)),'mean_coverage':float(np.mean(re.cov_hits))}
 report['a4_mode']=g.get('A4_MODE','baseline')
 report['public_zero_scheduled']=counter['public_zero_scheduled']
 report['public_zero_schedule_on']=counter['public_zero_schedule_on']
 report['public_zero_actual_positive_eval_only']=counter['public_zero_actual_positive_eval_only']
 report['a3_core_model_frames']=counter['a3_core_model_frames']
 if os.environ.get('V82_A3_MODEL_PATH') and any(w in g.get('A3_MODE','baseline') for w in ('raw_pulse','raw_heat','norm_pulse','norm_heat','aug_pulse','aug_heat','cond_heat')):
  report['a3_weights_sha']=sha(Path(os.environ['V82_A3_MODEL_PATH']))
 if getattr(pol,'v83_prior',None) is not None and pol.v83_prior.stats is not None:
  st=pol.v83_prior.stats;report['prior_calibration']={k:np.asarray(st[k]).mean(axis=1).tolist() for k in ('n','mae0','maer','maea')}
 atomic(out/'summary.json',report);print(json.dumps(report),flush=True)
status='complete'
try:
 with (out/'trace.jsonl').open('w',buffering=1)as f:
  for i in range(a.steps):
   if time.time()>a.deadline-30:status='deadline_prefix';break
   t0=time.perf_counter();action=validate_action(pol.get_action(obs.copy()),spec);lat=(time.perf_counter()-t0)*1000.;latencies.append(lat)
   newobs,rew,done,trunc,_=env.step(action)
   info,resp=env.get_reward_info_and_response()
   parts=weighted_losses(resp.normalized_productivity_regret,resp.normalized_energy_cost,resp.normalized_carbon_emission,env.reward_function.weights)
   rooms=sorted(info.zone_reward_infos);zones=[info.zone_reward_infos[z]for z in rooms]
   peak=max([max(0.,q.heating_setpoint_temperature-q.zone_air_temperature,q.zone_air_temperature-q.cooling_setpoint_temperature)for q in zones if q.average_occupancy>0]or[0.])
   gas=sum(float(v.natural_gas_heating_energy_rate)for v in info.boiler_reward_infos.values())/12000.
   fan=sum(float(v.blower_electrical_energy_rate)for v in info.air_handler_reward_infos.values())/12000.
   chill=sum(abs(float(v.air_conditioning_electrical_energy_rate))for v in info.air_handler_reward_infos.values())/12000.
   rec={'timestamp':str(env.current_simulation_timestamp),'total':-float(rew),'energy':float(parts['energy']),'carbon':float(parts['carbon']),'comfort':float(parts['comfort']),'peak_excursion':float(peak),'gas_kWh':gas,'fan_kWh':fan,'chiller_kWh':chill,'room_temp':[float(q.zone_air_temperature)for q in zones],'room_occ':[float(q.average_occupancy)for q in zones],'action':{k:v.tolist()for k,v in action.items()},'public_obs':np.asarray(obs,np.float32).tolist(),'controller_ms':lat}
   frame=g['_v81_public_frame'](pol.actor,pol.baseline,obs)
   if frame is not None:
    key,_,people,scheduled=frame
    rec['public_headcount']=people;rec['public_schedule_now']=scheduled
    rec['a4_fast_reason']=getattr(pol.actor,'_a4_fast_reason','disabled')
    rec['native_ctx_empty']=bool(getattr(pol.actor,'ctx_empty',False))
    rec['native_holiday_mode']=bool(getattr(pol.actor,'holiday_mode',False))
    if people==0 and scheduled:
     counter['public_zero_scheduled']+=1
     counter['public_zero_schedule_on']+=int(any(action['discrete_action'][:3]))
     counter['public_zero_actual_positive_eval_only']+=int(sum(rec['room_occ'])>0)
   est=getattr(getattr(pol.actor,'response',None),'_a3_estimator',None)
   if est is not None:rec['a3']={'trusted':int(est.trust.sum()),'rooms':est.n,'mean_sigma_K':float(np.mean(est.sigma)),'param_sigma_K':float(np.mean(est.param_sigma)),'mean_native_sigma_K':float(np.mean(pol.actor.response.sigma)),'mean_coverage':float(np.mean(est.cov_hits)),'updates':int(est.count.sum())}
   if getattr(pol.actor,'_a3_model_core',None) is not None:
    core=bool(pol.actor._a3_model_core);rec['a3_core_model']=core;counter['a3_core_model_frames']+=int(core)
   pp=getattr(pol.actor,'_v83_pocc',None);mu=getattr(pol.actor,'_v83_count_forecast',None)
   if (np.shape(pp)==(len(actor_ids),) and np.shape(mu)==(len(actor_ids),) and np.isfinite(pp).all() and np.isfinite(mu).all()
       and set(actor_ids)==set(info.zone_reward_infos)):
    rec['estimated_count']=np.asarray(mu,float).tolist();rec['estimated_occupied_probability']=np.asarray(pp,float).tolist()
    rec['actor_order_occupancy']=[float(info.zone_reward_infos[k].average_occupancy)for k in actor_ids]
   re=getattr(getattr(pol.actor,'response',None),'_a3_residual',None)
   if re is not None:rec['a3_residual']={'trusted':int(re.trust.sum()),'rooms':re.n,'mean_sigma_K':float(np.mean(re.sigma)),'param_sigma_K':float(np.mean(re.param_sigma)),'mean_coverage':float(np.mean(re.cov_hits)),'updates':int(re.count.sum())}
   if ref is not None:
    base=ref[i]
    if rec['timestamp']!=base['timestamp'] or rec['room_occ']!=base['room_occ']:raise AssertionError(('exogenous mismatch',i))
    same=rec['action']==base['action'];counter['same_baseline_action']+=int(same)
    if a.mode=='off' and (not same or abs(rec['total']-base['total'])>1e-8):raise AssertionError(('baseline parity',i,same,rec['total'],base['total']))
   f.write(json.dumps(rec,allow_nan=False,separators=(',',':'))+'\n')
   counter['steps']+=1;tot+=np.array([rec[k]for k in ('total','energy','carbon','comfort')]);peak_max=max(peak_max,peak);last=rec['timestamp'];obs=newobs
   if i%144==143:progress()
   if done or trunc:
    if i+1<a.steps:raise RuntimeError('early termination')
    break
except BaseException:
 status='error';(out/'error.txt').write_text(traceback.format_exc());raise
finally:
 progress(status);env.close()
