"""Evaluator-side supervised training capture. Exclude target building.
Feature matrices are collected before the simulator step. True labels stay
in an evaluator-only dataset; no labels or loss are passed to controller.
"""
import argparse,json,os,random,sys,time,hashlib
from pathlib import Path
from datetime import datetime
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--steps',type=int,default=1152);p.add_argument('--seed',type=int,default=184271);p.add_argument('--deadline',type=float,required=True);p.add_argument('--out',required=True);p.add_argument('--repo');p.add_argument('--nb');p.add_argument('--diagnostic-target',action='store_true');a=p.parse_args()
root=Path(a.repo).resolve() if a.repo else Path(__file__).parent.parent/'repo'
out=Path(a.out).resolve()
if not a.diagnostic_target and (Path(__file__).parent/'stop_extra_collection').exists():
    print('Training snapshot already frozen; skipping new collection.',flush=True);sys.exit(0)
out.mkdir(parents=True,exist_ok=False)
nb=Path(a.nb).resolve() if a.nb else Path(__file__).parent/'V82_A3_collect.ipynb'
assert a.diagnostic_target or not a.case.startswith('building_train_8/'), 'Target layout entirely excluded from model training.'
assert time.time()<a.deadline
data=root/'Co_Kaggle/g8/competition_material/Data'
os.chdir(data);sys.path[:0]=[str(data),str(root)]
from Co_Kaggle.g8.rl.common.simulator import load_controller,validate_action,weighted_losses
from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data
random.seed(a.seed);np.random.seed(a.seed)
cfg=data/'smart_buildings/training_scenarios'/a.case/'config.gin';assert cfg.is_file()
env=load_hybrid_environment(cfg);env.metrics_path=None;env._occupancy_normalization_constant=125.
meta=create_building_meta_data(env,cfg.parent);spec=env.action_spec();cls=load_controller(81,path=nb);g=cls.get_action.__globals__;pol=cls(meta,spec);obs,_=env.reset()
# Explicit actor order (not sorted evaluator room order).
rn=[str(meta['observation_field_names'][z['temperature']]).split('_zone_air_temperature_sensor')[0].replace('VAV_','room_') for u in pol.baseline.ahus for z in u['zones']]
n=len(rn);assert len(set(rn))==n
# Collection workload cap for large layouts only, not a policy rule.
if not a.diagnostic_target and n>65:a.steps=min(a.steps,1152)
heat_raw,heat_norm,pulse_raw,pulse_norm,labels,head,actions,temps,pred,stats=[],[],[],[],[],[],[],[],[],[]
loss=[];st=time.monotonic();hshape=None;pshape=None
# all rows retained; missing model context is represented by NaNs, not zeros.
for i in range(a.steps):
    if time.time()>a.deadline-30:break
    act=validate_action(pol.get_action(obs.copy()),spec)
    ctx=pol.v83_count
    pr=getattr(ctx.pulse,'a3_last',None);hr=getattr(ctx.heat,'a3_last',None)
    pulse_raw.append(None if pr is None else pr[0]);pulse_norm.append(None if pr is None else pr[1])
    heat_raw.append(None if hr is None else hr[0]);heat_norm.append(None if hr is None else hr[1])
    hh=ctx.pulse.g1
    head.append(float(hh[ctx.pulse.gn.index('headcount_gateway')]) if hh is not None else np.nan)
    response=pol.actor.response;est=response._a3_estimator
    pred.append(np.stack([est.feat[:,0],est.sigma,est.param_sigma,est.count,est.exc,est.trust.astype(float),est.err,est.native,est.cov_hits,response.sigma],axis=1).astype(np.float32))
    actions.append((act['continuous_action'].copy(),act['discrete_action'].copy()))
    newobs,rew,done,trunc,_=env.step(act);info,resp=env.get_reward_info_and_response()
    keys=set(info.zone_reward_infos)
    if i==0:
        if set(rn)!=keys:
            print('Mapping expected IDs',rn[:4],'actual',list(keys)[:4],flush=True);raise AssertionError('actor/evaluator room mismatch')
    labels.append(np.asarray([info.zone_reward_infos[k].average_occupancy for k in rn],np.float32))
    temps.append(np.asarray([info.zone_reward_infos[k].zone_air_temperature for k in rn],np.float32));loss.append(float(-rew))
    obs=newobs
    if i%144==143:print(json.dumps({'case':a.case,'steps':i+1,'loss':float(np.mean(loss)),'runtime':time.monotonic()-st,'trusted':int(est.trust.sum()),'excited':float(est.count.mean())}),flush=True)
    if done or trunc:break
def stack(rows):
    sample=next((x for x in rows if x is not None),None)
    if sample is None:raise ValueError('no features')
    valid=np.array([x is not None for x in rows]);arr=np.stack([x if x is not None else np.full(sample.shape,np.nan,np.float32) for x in rows])
    return arr,valid
pr,pvalid=stack(pulse_raw);pn,_=stack(pulse_norm);hr,hvalid=stack(heat_raw);hn,_=stack(heat_norm)
Y=np.stack(labels);G=np.array(head)
err=[]
for lag in (0,1,2,3):
    err.append(float(np.mean(np.abs(G[lag:]-Y[:len(Y)-lag].sum(1)))) if np.isfinite(G[lag:]).all() else None)
diag={'case':a.case,'target_only':a.diagnostic_target,'steps':len(Y),'rooms':n,'pulse_features':pr.shape[-1],'heat_features':hr.shape[-1],'normalized_pulse_features':pn.shape[-1],'normalized_heat_features':hn.shape[-1],'headcount_alignment_MAE_lags_0_1_2_3':err,
 'native_temperature_mae_K':est.native_all/max(1,est.all_n),'rls_temperature_mae_K':est.model_all/max(1,est.all_n),'aligned_eval_rooms':est.all_n,
 'lag2_mae_K':est.lag2_sum/max(1,est.lag_n),'wrong_lag1_mae_K':est.lag1_sum/max(1,est.lag_n),'lag_diag_n':est.lag_n,
 'excitation_updates':float(est.count.sum()),'trusted_rooms':int(est.trust.sum()),'mean_loss':float(np.mean(loss)),
 'schema_sha':hashlib.sha256(json.dumps({'room':g['ROOM_FEATURES'],'global':g['GLOBAL_FEATURES'],'heat_names':pol.v83_count.heat.model['feature_names'],'idx':pol.v83_count.heat.model['idx'].tolist()},sort_keys=True).encode()).hexdigest(),'elapsed':time.monotonic()-st,'status':'complete' if len(Y)==a.steps else 'prefix'}
np.savez_compressed(out/'features.npz',pulse_raw=pr,pulse_norm=pn,heat_raw=hr,heat_norm=hn,pvalid=pvalid,hvalid=hvalid,labels=Y,head=G,temperature=np.stack(temps),rls=np.stack(pred),loss=np.asarray(loss),cont=np.stack([p[0]for p in actions]),disc=np.stack([p[1]for p in actions]))
(out/'summary.json').write_text(json.dumps(diag,indent=2));print(json.dumps(diag),flush=True);env.close()
