"""One-use 864-step V72 occupancy research prefix evaluator, official simulator.
Separate from V73 full-episode gate. Source preparation reads no held-out
labels and starts no simulator. A root-reviewed byte-pinned freeze is mandatory
before loading either ordinary or transfer acceptance role view in a run.
"""
from __future__ import annotations
import argparse, csv, gzip, hashlib, importlib.util, json, math, os, random, struct, sys, time
from pathlib import Path
for _v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[_v]='1'
import numpy as np
import pandas as pd
import paired_eval as P
import train_occupancy_v72 as T
import train_v72_final as D
from occupancy_model_v72_final import FINAL_RESOURCE_LIMITS
from occupancy_model_v72_reliability import RELIABILITY_FORMAT
from spec import ROOM_FEATURES,GLOBAL_FEATURES
PREFIX_STEPS=864
ORDINARY_IDS={'va01','va02','va03'}
TRANSFER_IDS={'va-transfer01','va-transfer02','va-transfer03'}


def stamp(s):
    p=pd.Timestamp(s);return p.tz_convert('UTC') if p.tzinfo is not None else p.tz_localize('UTC')

CORRECTED_RUNTIME_SHA='a8357d80305c5b8812c98d03686514509f790ab7498e0f3216db1df890cf9d3d'
CORRECTION_RECEIPT_SHA='1db2fd943ab663e41a41cb28869c3ec39819ba92dd876cdd60fc764ab5ea6d93'
CORRECTED_RESOURCE_AUDIT_SHA='574b32892d92a0dcf7764d71672f851146e8e762509d0abfa34fd03815a4b39c'
def source_hashes(features,projection,deployed_runtime,runtime_correction,corrected_resource_audit):
    P.ensure(P.sha(deployed_runtime)==CORRECTED_RUNTIME_SHA and P.sha(runtime_correction)==CORRECTION_RECEIPT_SHA and P.sha(corrected_resource_audit)==CORRECTED_RESOURCE_AUDIT_SHA,'unapproved deployment-only resource correction')
    return {'runner':P.sha(__file__),'trajectory_metrics':P.sha(P.__file__),'feature_extractor':P.sha(features),'projection':P.sha(projection),'runtime_and_training':D.sources(),'deployment_runtime_sha256':CORRECTED_RUNTIME_SHA,'runtime_correction_receipt_sha256':CORRECTION_RECEIPT_SHA,'corrected_public_resource_audit_sha256':CORRECTED_RESOURCE_AUDIT_SHA}

def verify_runtime_correction(a,model):
    source_hashes(a.features,a.projection,a.deployed_runtime,a.runtime_correction,a.corrected_resource_audit);r=P.read(a.runtime_correction);z=P.read(a.corrected_resource_audit)
    P.ensure(r['original_runtime_sha256']==D.sources()['occupancy_model_v72_final.py'] and r['corrected_runtime_sha256']==CORRECTED_RUNTIME_SHA and r['model_sha256']==P.sha(a.model) and r['admission_threshold']==model['admission_threshold'] and r['original_resource_limits']==FINAL_RESOURCE_LIMITS==model['resource_limits'],'deployment correction changed model/resource criterion')
    P.ensure(z['corrected_runtime_sha256']==CORRECTED_RUNTIME_SHA and z['data_lock_sha256']==model['data_lock_sha256'] and z['identical_all_supported_FIT_CAL_projection'] and z['supported']==z['total_steps'] and z['positive_supported']==z['positive_steps'],'corrected guard changes registered FIT/CAL support')


def load_module(path,name):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def reward_capture(original_callable,buffer):
    # Bind the original callable in a separate closure; the loop's scalar
    # reward_value can never rebind it on the next official env.step.
    def capture(*args,**kwargs):
        info=original_callable(*args,**kwargs);buffer.append(info);return info
    return capture

def load_views(ordinary,transfer,approved_ordinary_sha,approved_transfer_sha):
    P.ensure(P.sha(ordinary)==approved_ordinary_sha and P.sha(transfer)==approved_transfer_sha,'unapproved role views')
    a=P.read(ordinary);b=P.read(transfer)
    for v,ids,parent in ((a,ORDINARY_IDS,D.PRIMARY_PANEL_SHA),(b,TRANSFER_IDS,D.TRANSFER_PANEL_SHA)):
        P.ensure(v['split']=='acceptance' and v['parent_manifest_sha256']==parent and {x['id'] for x in v['plans']}==ids and all(x['split']=='acceptance' and x['steps']==PREFIX_STEPS for x in v['plans']),'unexpected acceptance prefix role')
    plans={x['id']:x for x in a['plans']+b['plans']};P.ensure(len(plans)==6 and len({x['building_group'] for x in plans.values()})==6,'duplicate evaluation geometry')
    return plans

def check_model_model_sources(model_path,features):
    m=P.read(model_path);P.ensure(m['format']==RELIABILITY_FORMAT and m['training_reference_notebook_sha256']==D.V71_SHA and m['training_reference_feature_source_sha256']==D.FEATURE_SOURCES and m['source_hashes']==D.sources() and m['calibration_accessed'] and not m['acceptance_accessed'] and m['opening_deployment_enabled'] is False,'unapproved final calibrated model source');P.ensure(P.sha(features)==D.FEATURE_SOURCES['features_physical.py'],'physical feature source mismatch');return m

def create_freeze(a):
    P.ensure(a.root_approved_freeze_metadata,'explicit root approval required to inspect evaluation-view metadata');plans=load_views(a.ordinary_view,a.transfer_view,a.ordinary_view_sha,a.transfer_view_sha)
    P.ensure(P.sha(a.v71)==D.V71_SHA,'not the frozen e119 V71');m=check_model_model_sources(a.model,a.features);verify_runtime_correction(a,m);build=P.read(a.v72_build)
    P.ensure(build['base_v71_sha256']==P.sha(a.v71) and build['model_sha256']==P.sha(a.model) and build['notebook_sha256']==P.sha(a.v72) and not build.get('historical_pilot',False) and not build.get('reference_fixture',False) and not build.get('physical_reference_fixture',False) and build['source_hashes']['features_physical.py']==P.sha(a.features) and build['source_hashes']['projection.py']==P.sha(a.projection) and build['training_final_runtime_sha256']==D.sources()['occupancy_model_v72_final.py'] and build['final_runtime_sha256']==CORRECTED_RUNTIME_SHA and build['corrected_runtime_receipt_sha256']==CORRECTION_RECEIPT_SHA and build['reliability_runtime_sha256']==D.sources()['occupancy_model_v72_reliability.py'],'V72 build receipt does not pin final notebook/model/runtime')
    z={'format':'v72-paired-prefix-research-freeze-v1','ordinary_view_sha256':P.sha(a.ordinary_view),'transfer_view_sha256':P.sha(a.transfer_view),'case_ids':sorted(plans),'notebook_sha256':{'v71':P.sha(a.v71),'v72':P.sha(a.v72)},'model_sha256':P.sha(a.model),'build_receipt_sha256':P.sha(a.v72_build),'sources':source_hashes(a.features,a.projection,a.deployed_runtime,a.runtime_correction,a.corrected_resource_audit),'selected_primary':m['selected_primary_variant'],'selected_admission':m['selected_admission'],'admission_threshold':m['admission_threshold'],'calibration_summary':m['calibration_admission_summary'],'steps':PREFIX_STEPS,'scope':'864-step paired research prefix only; separate ordinary and transfer panels, no 30-day or competition score qualification, no tuning/rerolls. A CAL failure remains experimental.'}
    P.write(a.out,z);print('prefix freeze',P.sha(a.out),flush=True)

def load_frozen(a):
    P.ensure(a.root_approved_single_prefix and P.sha(a.freeze)==a.approved_freeze_sha,'No root-approved prefix freeze');f=P.read(a.freeze)
    P.ensure(f['format']=='v72-paired-prefix-research-freeze-v1' and f['steps']==PREFIX_STEPS and f['sources']==source_hashes(a.features,a.projection,a.deployed_runtime,a.runtime_correction,a.corrected_resource_audit) and f['model_sha256']==P.sha(a.model) and f['build_receipt_sha256']==P.sha(a.v72_build) and f['notebook_sha256']=={'v71':P.sha(a.v71),'v72':P.sha(a.v72)},'freeze source/model differs')
    plans=load_views(a.ordinary_view,a.transfer_view,f['ordinary_view_sha256'],f['transfer_view_sha256']);P.ensure(sorted(plans)==f['case_ids'],'freeze case identities differ');m=check_model_model_sources(a.model,a.features);verify_runtime_correction(a,m);P.ensure(m['admission_threshold']==f['admission_threshold'] and m['selected_primary_variant']==f['selected_primary'] and m['selected_admission']==f['selected_admission'],'freeze criterion changed');return f,plans,m

def critical_valid(X):
    i={k:j for j,k in enumerate(ROOM_FEATURES)};k=['measured_K','delta_measured_K','innovation_kW','gain_K_per_kW','prediction_sigma_K','current_pred_K','idle_pred_K','outdoor_K'];return np.isfinite(X[:,[i[v] for v in k]]).all(1)

def predicted_fields(pred,R):
    out={k:np.full(R,np.nan) for k in ('p_vacant_now','p_vacant_action','p_joint_vacant','expected_count_now','expected_count_action','admission_score')}
    if pred is not None and pred.get('supported',False):
        for k in out:
            q=np.asarray(pred[k],float);P.ensure(q.shape==(R,) and np.isfinite(q).all(),f'invalid learned prediction {k}');out[k]=q.copy()
    return out

def zero_net_cohort(x):
    y=x['count_now'];d=np.diff(y,axis=0);z=(d.sum(1)==0)&np.any(d!=0,axis=1);m=np.zeros(y.shape,bool);m[1:]=(d!=0)&z[:,None];lag=np.zeros_like(m);lag[2:]=m[1:-1];return m,lag

def classification_report(x):
    """All classifier labels used after actual action, not in policy.
    Shared nonempty and raw-scheduled-nonempty denominators allow pairing.
    Unknown/unsupported rows remain in admission denominators, and are excluded
    only from proper-score summaries with explicit supported counts.
    """
    y=x['count_now'];a=x['count_action'];N=y.sum(1);J=np.where((y==0)&(a==0),0.,1.);shape=y.shape;zero,lag=zero_net_cohort(x)
    scopes={'all':np.ones(shape,bool),'positive_aggregate':np.broadcast_to(N[:,None]>0,shape),'raw_scheduled_positive':np.broadcast_to((N>0)[:,None]&x['raw_schedule'][:,0,None],shape),'native_or_current_service':np.broadcast_to(x['service'][:,None]&(N[:,None]>0),shape),'zero_net_changed_rooms':zero,'after_zero_net_changed_rooms':lag};out={}
    for key,scope in scopes.items():
        support=scope&x['model_supported'][:,None]&x['room_supported'];native_count_m=scope&np.isfinite(x['native_counts']);q={}
        for label,field in (('native_or_actual_widened_band','applied'),('all_actual_widened_target_bands','wide_all'),('projected_learned_vacancy','projected'),('model_raw_admission','admit')):
            calls=x[field];joint_runs=T.runs(calls,J,scope);action_runs=T.runs(calls,a,scope)
            q[label]={'joint':T.binary_metrics(calls,J,scope),'action':T.binary_metrics(calls,a,scope),'joint_false_runs':{**joint_runs,'longest_false_run_minutes':5*joint_runs['longest_false_run_ticks'],'false_room_minutes':5*int((calls&scope&(J>0)).sum())},'action_false_runs':{**action_runs,'longest_false_run_minutes':5*action_runs['longest_false_run_ticks'],'false_room_minutes':5*int((calls&scope&(a>0)).sum())}}
        q.update(room_ticks=int(scope.sum()),supported_prediction_room_ticks=int(support.sum()),unsupported_prediction_room_ticks=int((scope&~support).sum()),native_count_available_room_ticks=int(native_count_m.sum()),native_count_MAE_now=float(np.abs(x['native_counts'][native_count_m]-y[native_count_m]).mean()) if native_count_m.any() else None)
        q['learned_probability_metrics_supported']={'vacant_now':T.probability_metrics(x['p_vacant_now'],y==0,support),'vacant_action':T.probability_metrics(x['p_vacant_action'],a==0,support),'joint_vacant':T.probability_metrics(x['p_joint_vacant'],J==0,support),'count_MAE_now':float(np.abs(x['expected_count_now'][support]-y[support]).mean()) if support.any() else None,'count_MAE_action':float(np.abs(x['expected_count_action'][support]-a[support]).mean()) if support.any() else None}
        both=support&native_count_m;unif=np.broadcast_to((N/shape[1])[:,None],shape)
        q['common_count_comparison']={'n':int(both.sum()),'native_now_MAE':float(np.abs(x['native_counts'][both]-y[both]).mean()) if both.any() else None,'learned_now_MAE':float(np.abs(x['expected_count_now'][both]-y[both]).mean()) if both.any() else None,'uniform_count_now_MAE':float(np.abs(unif[both]-y[both]).mean()) if both.any() else None}
        q['supported_simple_comparators']={'uniform_count_now_MAE':float(np.abs(unif[support]-y[support]).mean()) if support.any() else None,'persist_current_learned_count_action_MAE':float(np.abs(x['expected_count_now'][support]-a[support]).mean()) if support.any() else None,'persist_current_vacancy_action':T.probability_metrics(x['p_vacant_now'],a==0,support)}
        # Equal coverage retrospective ranking diagnostic on common factual
        # features, not an operational/adaptive threshold on heldout.
        z=support&np.isfinite(x['admission_score']);budget=int((x['applied']&scope).sum());zz=x['admission_score'][z];j=J[z];o=np.lexsort((np.random.default_rng(731221).random(len(j)),-zz));ad=np.zeros(len(j),bool);b=min(budget,len(j));ad[o[:b]]=True
        q['matched_actual_band_ranking_diagnostic']={'requested_budget':budget,'supported_room_ticks':len(j),'available_exact_budget':bool(b==budget and budget>0),'true_joint':int((ad&(j==0)).sum()),'false_joint':int((ad&(j>0)).sum()),'precision':T.div(int((ad&(j==0)).sum()),b),'operational_threshold_unchanged':True}
        q['fixed_retrospective_coverage_rank']={}
        for frac in (.05,.10,.25):
            b2=int(np.floor(frac*len(o)));truth=j[o[:b2]]==0;q['fixed_retrospective_coverage_rank'][str(frac)]={'budget':b2,'true_joint':int(truth.sum()),'false_joint':int((~truth).sum()),'precision':T.div(int(truth.sum()),b2)}
        out[key]=q
    support=x['model_supported'];count_err=np.abs(np.sum(x['expected_count_now'],axis=1)-N);return {'scopes':out,'model_supported_ticks':int(support.sum()),'model_unsupported_ticks':int((~support).sum()),'max_coherent_aggregate_error':float(count_err[support].max()) if support.any() else None,'zero_net_event_ticks':int(np.any(zero,axis=1).sum()),'zero_net_changed_room_ticks':int(zero.sum()),'zero_net_lagged_room_ticks':int(lag.sum())}


def run_prefix(a):
    fr,plans,model=load_frozen(a);P.ensure(a.case in plans and a.variant in ('v71','v72'),'case/variant not approved');plan=plans[a.case]
    return run_case(a,fr,plan,model,PREFIX_STEPS,'one-use research prefix')

def run_case(a,fr,plan,model,steps,scope):
    # The only nonacceptance caller is separately source- and data-pinned
    # smoke on one registered FIT scene, never a held-out geometry.
    P.ensure((scope=='one-use research prefix' and plan['split']=='acceptance' and steps==PREFIX_STEPS) or (scope=='known FIT integration smoke' and plan['split']=='train' and plan['id']=='tr04' and steps==144),'unapproved case/horizon/scope')
    a.out.mkdir(parents=True,exist_ok=False);P.write(a.out/'launch.json',{'freeze_sha256':P.sha(a.freeze),'case':a.case,'variant':a.variant,'scope':scope})
    repo=a.repo.resolve();data=repo/'Co_Kaggle/g8/competition_material/Data';P.ensure(str(data.resolve())==str(Path(plan['data_root']).resolve()),'locked data root differs')
    cfg=Path(plan['config_path']);P.ensure(P.sha(cfg)==plan['config_sha256'],'config hash mismatch')
    for fn,pin in plan['input_hashes'].items():P.ensure(P.sha(fn)==pin,'scenario input changed')
    if plan['generator_module_dir'] is not None:sys.path.insert(0,str(plan['generator_module_dir']))
    sys.path[:0]=[str(data),str(repo)];from Co_Kaggle.g8.rl.common import simulator as sim
    from Co_Kaggle.g8.rl.p24.energy_meter import SimulatorEnergy
    from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
    F=load_module(a.features,'v72_eval_physical_features');projection=load_module(a.projection,'v72_eval_projection');os.chdir(data);random.seed(plan['seed']);np.random.seed(plan['seed']);t0=time.monotonic();env=load_hybrid_environment(cfg);env.metrics_path=None
    bmeta=create_building_meta_data(env,Path(plan['building_metadata_dir']));spec=env.action_spec();cls=sim.load_controller(int(a.variant[1:]),path=a.v71 if a.variant=='v71' else a.v72);policy=cls(bmeta,spec);ac=policy.actor;b=policy.baseline
    rev={i:k for k,i in b.fields.items()};names=[rev[z['temperature']].split('_zone_air_temperature_sensor')[0].replace('VAV_','room_',1) for u in b.ahus for z in u['zones']];R=len(names);P.ensure(R==plan['num_rooms'] and len(b.ahus)==plan['num_ahus'] and len(set(names))==R,'room mapping mismatch');mapping=F.static_actor_mapping(ac,b)
    building=env.building;occ=building.occupancy;P.ensure(building.simulator._occupancy is occ,'occupancy source mismatch');owner=next(k for k in type(building).mro() if isinstance(k.__dict__.get('num_occupants'),property));getter=owner.__dict__['num_occupants'];raw_occ=occ.average_zone_occupancy;saved={};cap=None
    def occspy(z,t1,t2):
        v=raw_occ(z,t1,t2)
        if cap is not None:
            P.ensure(z not in cap,'duplicate passive room label');cap[z]=(float(v),stamp(t1),stamp(t2))
        return v
    occ.average_zone_occupancy=occspy
    def count_hook(self):
        nonlocal cap
        P.ensure(cap is None,'nested passive occupancy getter');cap={}
        try:pub=getter.fget(self);snap=cap
        finally:cap=None
        now=stamp(self.current_timestamp);P.ensure(set(snap)==set(names) and all(t1==now-pd.Timedelta(minutes=5) and t2==now for _,t1,t2 in snap.values()),'passive count timestamp/room alignment');saved.update(count=float(pub),labels={k:v[0] for k,v in snap.items()},clock=now);return pub
    owner.num_occupants=property(count_hook,getter.fset,getter.fdel,getter.__doc__)
    original_reward_callable=env.get_reward_info_and_response;buffer=[]
    env.get_reward_info_and_response=reward_capture(original_reward_callable,buffer)
    resp_cls=cls.__init__.__globals__['AdaptiveMaterialZoneResponse'];original_predict=resp_cls.predict;pr={}
    def pred_hook(self,temperature,*,outdoor=None,skip_adapt=False):
        pr.clear();pr.update(F.capture_predict_inputs(self,skip_adapt));pr['_response']=self;r=original_predict(self,temperature,outdoor=outdoor,skip_adapt=skip_adapt);F.finish_prediction(pr,r,R);return r
    resp_cls.predict=pred_hook
    target_owner=next(k for k in type(ac).mro() if 'targets' in k.__dict__);native_targets=target_owner.__dict__['targets'];feats={};acts=[];previous_count=np.nan;obs=None
    def targets(self,base,now,soon,people):
        P.ensure(pr.get('_response') is self.response,'selected response missing')
        # The model after a legitimate V71 fallback/clock reset may have less
        # history than the scorer's full physical trace. Capture exactly its
        # pre-target causal slots; prove each retained command is an actual
        # emitted command, never manufacture unobserved evidence for parity.
        if a.variant=='v72':
            hh=list(getattr(self,'_v72_history',[]));pc=float(getattr(self,'_v72_prev_people',np.nan));P.ensure(len(hh)<=min(2,len(acts)),'V72 command history exceeds actual history')
            for k,v in zip(hh,acts[-len(hh):] if hh else []):P.ensure(np.array_equal(k[0],v[0]) and np.array_equal(k[1],v[1]),'V72 history differs from actual emitted command')
        else:hh=acts.copy();pc=previous_count
        X,G=F.features_from_actor(self,base,obs,now,soon,people,pr,pc,hh,mapping);lo,hi=native_targets(self,base,now,soon,people);dep=getattr(self,'departures',None);cnt=np.asarray(dep.counts,float).copy() if dep is not None else np.full(R,np.nan);service=bool(self.ctx_now and not self.ctx_empty and not self.ctx_eod_off)
        feats.clear();feats.update(actor=self,response=self.response,X=X,G=G,history=hh,low=np.asarray(lo,float).copy(),high=np.asarray(hi,float).copy(),service=service,native_counts=cnt);return lo,hi
    target_owner.targets=targets
    deployed=load_module(a.deployed_runtime,'v72_eval_corrected_runtime');shadow=deployed.V72FinalReliabilityInference(model);obs,_=env.reset();buffer.clear();start=stamp(plan['start']);P.ensure(stamp(building.current_timestamp)==start and float(env.occupancy_normalization_constant)==0.,'public normalizer/start mismatch');metrics=P.TrajectoryMetrics();meter=SimulatorEnergy();O=[];current_hash=hashlib.sha256();reason_counts={};resources={};shadow_time=[];runtime_time=[];actual_label_overlap=0;native_target_records=0;feature_parity=0;storage_issued_checks=0
    try:
        for t in range(steps):
            clock=stamp(building.current_timestamp);P.ensure(clock==start+pd.Timedelta(minutes=5*t)==saved['clock'],'decision clock mismatch');prior=dict(saved);raw=np.asarray([b._value(obs,b.fields.get('comfort_mode_now')),b._value(obs,b.fields.get('comfort_mode_soon'))],float);P.ensure(np.isin(raw,[0.,1.]).all(),'raw schedule invalid');feats.clear();pr.clear();s0=time.monotonic();action=sim.validate_action(policy.get_action(obs),spec);runtime_time.append(time.monotonic()-s0);live=policy.actor;actual=bool(feats and feats.get('actor') is live and feats.get('response') is live.response and pr.get('_response') is live.response);physical=b._value(obs,b.fields.get('hws_supply_water_temperature_sensor'));storage=getattr(policy.storage_safety,'previous',None)
            if storage is not None:
                P.ensure(abs(float(storage['actual'])-float(physical))<1e-4 and abs(float(storage['issued'])-(310.+40.*(.5+.5*float(action['continuous_action'][b.water_supply]))))<1e-4,'storage actual/issued command mismatch');storage_issued_checks+=1
            pred=None;projected=np.zeros(R,bool);applied=np.zeros(R,bool);wide_all=np.zeros(R,bool);admit=np.zeros(R,bool);counts=np.full(R,np.nan);srv=False;room_support=np.zeros(R,bool);reason='no_selected_target'
            if actual:
                X,G=feats['X'],feats['G'];P.ensure(float(G[6])==np.float32(physical) and G[0]==prior['count'],'causal raw tank/headcount mismatch')
                for lag,offset in ((1,25),(2,34)):P.ensure(np.array_equal(X[:,offset:offset+9],np.stack(F.previous_commands(b,feats['history'],lag),axis=-1).astype('float32'),equal_nan=True),'actual prior command history mismatch')
                feature_parity+=1;native_target_records+=1;srv=feats['service'];counts=feats['native_counts'];wide_all=(feats['low']<b.comfort[0]-.5)&(feats['high']>b.comfort[1]+.5);applied=wide_all&srv
                if a.variant=='v71':
                    st=time.monotonic();pred=shadow.step(X,G,np.isfinite(X),np.isfinite(G),raw_schedule=raw);shadow_time.append(time.monotonic()-st);p0={**pred,'vacancy_now':pred['p_vacant_now'],'vacancy_action':pred['p_vacant_action'],'threshold':model['admission_threshold']};projected,reason=projection.project_v72_vacancies(p0,G[0],srv,len(acts)==2,critical_valid(X))
                else:
                    diag=live._v72_last;P.ensure(diag is not None,'V72 selected target record absent');pred=diag['prediction'];projected=np.asarray(diag['vacant'],bool);reason=diag['reason'];srv=bool(diag['service']);P.ensure(srv==feats['service'] and np.asarray(diag['applied_low']).shape==(R,) and np.array_equal(diag['applied_low'],feats['low']) and np.array_equal(diag['applied_high'],feats['high']),'V72 applied band and selected actor mismatch')
                    # Standalone replay on the selected causal trace (not an
                    # alternate action). Exact probability parity audits that
                    # V71's speculative rollback cannot advance learned state twice.
                    st=time.monotonic();check=shadow.step(X,G,np.isfinite(X),np.isfinite(G),raw_schedule=raw);shadow_time.append(time.monotonic()-st)
                    if pred is not None:
                        P.ensure(bool(pred['supported'])==bool(check['supported']),'V72 selected model support mismatch')
                        if check['supported']:
                            for k in predicted_fields(check,R):P.ensure(np.array_equal(np.asarray(pred[k]),np.asarray(check[k])),'V72 selected-state model prediction replay differs')
                    else:shadow.reset()
                if pred is not None and pred.get('supported',False):
                    admit=np.asarray(pred['admit_vacant'],bool).copy();room_support=np.asarray(pred.get('room_supported',np.ones(R,bool)),bool)&critical_valid(X)
                previous_count=float(G[0])
            else:
                # No selected target permission: count no vacancy or classifier
                # calls, reset shadow to avoid reusing stale posterior.
                shadow.reset();previous_count=np.nan
                if a.variant=='v72':P.ensure(getattr(live,'_v72_last',None) is None,'discarded actor vacancy evidence')
            resource=(pred or {}).get('resource_diagnostic',{});rkey=resource.get('reason','no_model_prediction');resources[rkey]=resources.get(rkey,0)+1;reason_counts[reason]=reason_counts.get(reason,0)+1
            # All private labels first used here, AFTER the actuator command.
            y=np.asarray([prior['labels'][k] for k in names],float);P.ensure(T.integer_y(y).all() and y.sum()==prior['count'],'exact room label aggregate mismatch');current_hash.update(str(clock).encode());current_hash.update(y.astype('<f8').tobytes());current_hash.update(raw.astype('<f8').tobytes())
            ah=P.sha_bytes(action['continuous_action'].astype('<f4',copy=False).tobytes()+action['discrete_action'].astype('<i4',copy=False).tobytes());obs2,reward_value,done,trunc,_=env.step(action);P.ensure(not done and not trunc and len(buffer)==1,'prefix stopped or reward called differently');info,rs=buffer.pop();a_truth=np.asarray([info.zone_reward_infos[k].average_occupancy for k in names],float);P.ensure(set(info.zone_reward_infos)==set(names) and T.integer_y(a_truth).all() and stamp(info.start_timestamp.ToJsonString())==clock+pd.Timedelta(minutes=5) and stamp(info.end_timestamp.ToJsonString())==clock+pd.Timedelta(minutes=10),'reward label mismatch')
            if t>=2:P.ensure(np.array_equal(O[-2]['count_action'],y),'t+2 action occupancy alignment');actual_label_overlap+=1
            terms=sim.weighted_losses(rs.normalized_productivity_regret,rs.normalized_energy_cost,rs.normalized_carbon_emission,env.reward_function.weights);P.ensure(math.isclose(P.fsum(terms.values()),-float(reward_value),abs_tol=1e-8,rel_tol=1e-7),'official normalized loss mismatch');meter.update(info);zones={k:(float(v.average_occupancy),float(v.zone_air_temperature),float(v.heating_setpoint_temperature),float(v.cooling_setpoint_temperature)) for k,v in info.zone_reward_infos.items()};metrics.update(t,building.current_timestamp.date().isoformat(),info.end_timestamp.ToJsonString(),ah,float(reward_value),terms,zones)
            room_commands=np.asarray([(action['continuous_action'][z['damper']],action['continuous_action'][z['valve']],action['discrete_action'][u['run']],action['continuous_action'][u['supply']],action['continuous_action'][u['pressure']],action['continuous_action'][u['recirc']],action['discrete_action'][b.water_run],action['continuous_action'][b.water_supply],action['continuous_action'][b.water_pressure]) for u in b.ahus for z in u['zones']],float)
            airflow=np.asarray([float(info.zone_reward_infos[k].air_flow_rate) for k in names]);airflow_setpoint=np.asarray([float(info.zone_reward_infos[k].air_flow_rate_setpoint) for k in names]);P.ensure(room_commands.shape==(R,9) and np.isfinite(airflow).all() and (airflow>=0).all(),'official simulator service metrics invalid')
            O.append({'count_now':y,'count_action':a_truth,'raw_schedule':raw.astype(bool),'native_counts':counts,'service':srv,'model_supported':bool(pred is not None and pred.get('supported',False)),'room_supported':room_support,'admit':admit,'projected':projected,'applied':applied,'wide_all':wide_all,'action_sha':ah,'decision_time':str(clock),'final_continuous_action':action['continuous_action'].copy(),'final_discrete_action':action['discrete_action'].copy(),'room_commands':room_commands,'modeled_zone_airflow_m3s':airflow,'modeled_zone_airflow_setpoint_m3s':airflow_setpoint,'reward_room_temperature_K':np.asarray([zones[k][1] for k in names]),**predicted_fields(pred,R)})
            acts.append((action['continuous_action'].copy(),action['discrete_action'].copy()));acts[:]=acts[-2:];obs=obs2
            if (t+1)%144==0:P.write(a.out/'progress.json',{'case':a.case,'variant':a.variant,'steps':t+1,'elapsed_s':time.monotonic()-t0})
        x={k:np.stack([q[k] for q in O]) for k in O[0]};x['room_names']=np.asarray(names);np.savez_compressed(a.out/'diagnostic.npz',**x);report=classification_report(x);kwh=meter.report();P.ensure(all(v is not None and np.isfinite(v) and v>=0 for v in kwh.values()),'unsupported modeled energy meter')
        result={'scenario':plan['id'],'panel':('transfer' if plan['id'] in TRANSFER_IDS else 'ordinary') if plan['split']=='acceptance' else 'known-FIT-smoke','variant':a.variant,'steps':steps,'full_episode':False,'scope':scope+'; official simulator, no 30-day claim','building_group':plan['building_group'],'climate_group':plan['climate_group'],'weather_group':plan['weather_group'],'seed':plan['seed'],'occupancy_seed':plan['occupancy_seed'],'convection_seed':plan['convection_seed'],'freeze_sha256':P.sha(a.freeze),'source_sha256':fr['notebook_sha256'][a.variant],'model_sha256':fr['model_sha256'],'config_sha256':plan['config_sha256'],'input_sha256':plan['input_hashes'],'building_metadata_digest':P.state_digest(bmeta),'start':str(start),'end':str(stamp(building.current_timestamp)),'actual_observation_occupancy_normalizer':0.,'current_occupancy_time_and_schedule_sha256':current_hash.hexdigest(),'actual_label_overlap_t_plus2_checks':actual_label_overlap,'selected_target_feature_checks':feature_parity,'native_target_records':native_target_records,'storage_issued_checks':storage_issued_checks,'raw_kwh':kwh,'total_raw_kwh':kwh['gas_boiler']+kwh['electric_total'],'runtime_seconds':time.monotonic()-t0,'controller_step_latency_seconds':{'median':float(np.median(runtime_time)),'p95':float(np.percentile(runtime_time,95)),'max':float(max(runtime_time))},'separate_shadow_inference_latency_seconds':{'median':float(np.median(shadow_time)),'p95':float(np.percentile(shadow_time,95)),'max':float(max(shadow_time))} if shadow_time else None,'projection_reasons':reason_counts,'resource_reasons':resources,'classification':report,'diagnostic_sha256':P.sha(a.out/'diagnostic.npz'),'policy_diagnostics':getattr(policy,'v72_diagnostics',None),**metrics.report(steps)};P.write(a.out/'receipt.json',result);print('prefix result',a.case,a.variant,result['loss'],result['energy'],result['carbon'],result['comfort'],flush=True)
    finally:env.close()


def paired_compare(a):
    P.ensure(P.sha(a.freeze)==a.approved_freeze_sha and a.root_approved_single_prefix,'unapproved comparison');f=P.read(a.freeze);rr={}
    for path in a.receipt:
        q=P.read(path);key=(q['scenario'],q['variant']);P.ensure(key not in rr and q['freeze_sha256']==P.sha(a.freeze) and q['source_sha256']==f['notebook_sha256'][q['variant']] and q['steps']==PREFIX_STEPS and q['full_episode'] is False and q['actual_label_overlap_t_plus2_checks']==PREFIX_STEPS-2,'receipt source/coverage mismatch');P.ensure(P.sha(Path(path).parent/'diagnostic.npz')==q['diagnostic_sha256'],'diagnostic bytes mismatch');rr[key]=(q,Path(path).parent/'diagnostic.npz')
    P.ensure(set(rr)=={(s,v) for s in f['case_ids'] for v in ('v71','v72')},'incomplete prefix comparisons');out={}
    for panel,ids in (('ordinary',ORDINARY_IDS),('transfer',TRANSFER_IDS)):
        rows=[]
        for s in sorted(ids):
            (b,bp),(c,cp)=rr[s,'v71'],rr[s,'v72']
            for k in ('steps','building_group','climate_group','weather_group','seed','occupancy_seed','convection_seed','freeze_sha256','config_sha256','input_sha256','building_metadata_digest','start','end','actual_observation_occupancy_normalizer','current_occupancy_time_and_schedule_sha256','occupancy_and_time_sha256'):P.ensure(c[k]==b[k],f'unpaired {s} {k}')
            with np.load(bp,allow_pickle=False) as bz,np.load(cp,allow_pickle=False) as cz:
                for k in ('count_now','count_action','room_names','decision_time','raw_schedule'):P.ensure(np.array_equal(bz[k],cz[k]),f'actual paired labels differ {s} {k}')
                difference=int(np.count_nonzero(bz['action_sha']!=cz['action_sha']))
                delta_cmd=cz['room_commands']-bz['room_commands'];delta_flow=cz['modeled_zone_airflow_m3s']-bz['modeled_zone_airflow_m3s'];projected=cz['projected'];applied=cz['applied'];occupied=cz['count_action']>0;native=bz['applied'];new=projected&~native
                actuation={'normalized_command_scope':'actual final issued commands; modeled zone air_flow_rate from official reward records (not a physical meter)', 'different_continuous_command_components':int(np.count_nonzero(bz['final_continuous_action']!=cz['final_continuous_action'])),'different_discrete_command_components':int(np.count_nonzero(bz['final_discrete_action']!=cz['final_discrete_action'])),'learned_projected_room_ticks':int(projected.sum()),'learned_projected_and_widened_room_ticks':int((projected&applied).sum()),'learned_new_beyond_native_room_ticks':int(new.sum()),'learned_projected_and_damper_changed_room_ticks':int((projected&(delta_cmd[:,:,0]!=0)).sum()),'learned_projected_and_valve_changed_room_ticks':int((projected&(delta_cmd[:,:,1]!=0)).sum()),'learned_projected_and_AHU_run_changed_room_ticks':int((projected&(delta_cmd[:,:,2]!=0)).sum()),'learned_projected_and_modeled_airflow_changed_room_ticks':int((projected&(np.abs(delta_flow)>1e-8)).sum()),'learned_projected_and_modeled_airflow_decreased_room_ticks':int((projected&(delta_flow< -1e-8)).sum()),'learned_projected_occupied_with_lower_modeled_flow':int((projected&occupied&(delta_flow< -1e-8)).sum()),'modeled_total_zone_flow_volume_m3_V71':float(bz['modeled_zone_airflow_m3s'].sum()*300.),'modeled_total_zone_flow_volume_m3_V72':float(cz['modeled_zone_airflow_m3s'].sum()*300.)}
            delta={k:c[k]-b[k] for k in ('loss','energy','carbon','comfort','total_raw_kwh')};tails=P.tails_no_worse(c,b);rows.append({'case':s,'V71':{k:b[k] for k in delta},'V72':{k:c[k] for k in delta},'delta':delta,'changed_gateway_actions':difference,'accepted_calls_vs_issued_actuation':actuation,'tail_failures':tails,'prefix_D_and_tails_nonworse':bool(delta['comfort']<=1e-8 and not tails),'factual_V71_model_shadow_and_native':b['classification'],'V72_own_trajectory_model_and_actual_bands':c['classification']})
        B={k:float(np.mean([r['V71'][k] for r in rows])) for k in rows[0]['delta']};C={k:float(np.mean([r['V72'][k] for r in rows])) for k in rows[0]['delta']};out[panel]={'case_count':len(rows),'equal_case_mean_V71':B,'equal_case_mean_V72':C,'relative_prefix_loss_reduction':1-C['loss']/B['loss'] if B['loss']>0 else None,'all_case_D_and_tails_nonworse':all(r['prefix_D_and_tails_nonworse'] for r in rows),'both_energy_carbon_lower':C['energy']<B['energy'] and C['carbon']<B['carbon'],'rows':rows}
    P.write(a.out,{'scope':'Separate ordinary and transfer 864-step prefix research, not full evaluation or promotion. Fixed model/no reroll; factual V71 shadow counts not coupled action effects.','freeze_sha256':P.sha(a.freeze),'panels':out});print('paired prefix report',P.sha(a.out),flush=True)


def cli():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True);f=sub.add_parser('freeze');r=sub.add_parser('run');c=sub.add_parser('compare')
    for q in (f,r):
        for k in ('ordinary-view','transfer-view','v71','v72','v72-build','model','features','projection','deployed-runtime','runtime-correction','corrected-resource-audit'):q.add_argument('--'+k,type=Path,required=True)
    f.add_argument('--ordinary-view-sha',required=True);f.add_argument('--transfer-view-sha',required=True);f.add_argument('--root-approved-freeze-metadata',action='store_true');f.add_argument('--out',type=Path,required=True)
    for q in (r,c):q.add_argument('--freeze',type=Path,required=True);q.add_argument('--approved-freeze-sha',required=True);q.add_argument('--root-approved-single-prefix',action='store_true');q.add_argument('--out',type=Path,required=True)
    r.add_argument('--repo',type=Path,required=True);r.add_argument('--case',required=True);r.add_argument('--variant',choices=('v71','v72'),required=True);c.add_argument('--receipt',type=Path,action='append',required=True);a=p.parse_args()
    if a.command=='freeze':create_freeze(a)
    elif a.command=='run':run_prefix(a)
    else:paired_compare(a)
if __name__=='__main__':cli()
