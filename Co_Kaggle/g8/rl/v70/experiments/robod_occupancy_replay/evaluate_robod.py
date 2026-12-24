"""Frozen factual-trajectory ROBOD occupancy-model evaluation. No training.
No raw labels or predictions are written; per-episode and per-arm statistics only.
This evaluator requires an independent reviewed release pin for all nine cases.
"""
import argparse,datetime,hashlib,json,math,sys,os
from pathlib import Path
for _v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[_v]='1'
import numpy as np
MANIFEST_SHA='2872c192df6a3878ac7f1fa6a92aa57a8b2c2b0fe5445eb518d122108eaac834'
NATIVE_SHA='88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e'
COUNT_FREEZE='0a9649a7f23792e6efe8bbf537e9be2169a477187925a736586a9f36e5181e6a'
HAZARD_FREEZE='f9e08e75754ea4abd954ec688bf3118d294d6e812daf3837e471992191e71da8'
MODEL_PINS={'stock':'f88decb72d171ebd3d97500de7a837f3ddee4284cc2a7e9fd54156349ef25f62','augmented':'bb82cfd9956942d0692a2389875de63f988e31d766d3320730550ca08400dcaa','expanded':'59b4a7869b9c360e9ce3393fb66a943668741f0537f1f8d0dc7a1dafec7799f6'}
HAZARD_PINS={'H1':'b1c685cec0b6b75a9437528b2488442a333dccf1692dd1c00e8905371ef23508','H2':'d1015edd613727b68088129c87977ecabed39a12544da0cd66d7f0016ba77b0d'}
COUNT_SOURCES={'occupancy_model.py':'beb630a2f4c87dcde4bb787c956e12b124d78d41b08627089d59b5d2f91053e4','event_filter.py':'3ca2c50ba656d693d1e3be4c115106bda432a19d1325f2aaffeab748afdd290f','spec.py':'9493e016d4f9aaf5002789cb6eff040b1df39438eff7d9afab243d031a214334','features.py':'f610cd4ae35c7c400c6ad6004154804eea81dd5aafed654794aed8e40465835f'}
HAZARD_SOURCES={'hazard_features.py':'e23b57a73aa20f92906b35b4a3fa04d8ba85a0a220bc7295cc36fa3ed9eb0a47'}
ARMS=('stock_occupancy','raw_count','presence_one')
CONTEXT=('raw_schedule_now','raw_schedule_soon','native_gate','native_ctx_now','native_ctx_empty','native_ctx_eod')
CUTOFFS=('0.9','0.7','0.5')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def div(n,d):return float(n/d) if d else None
def i(x):return int(np.sum(x))
def stamp(s):return datetime.datetime.fromisoformat(str(s).replace('Z','+00:00')).timestamp()
def valid_truth(y):return np.isfinite(y)&(y>=0)
def integral(y):return valid_truth(y)&(np.abs(y-np.rint(y))<1e-5)
def aggregate_supported(total,R,K):return integral(total)&(total<=R*K)
def proportion_table(a):return {str(k):i(v) for k,v in a.items()}
def no_nan_prob(p):return np.isfinite(p).all(axis=-1)&(p>=0).all(axis=-1)&(np.abs(p.sum(axis=-1)-1.)<1e-6)
def validate_inputs(manifest,prior,hazard):
    assert sha(manifest)==MANIFEST_SHA
    m=read(manifest);assert m['status']=='REGISTERED_DESIGN_AWAITS_EXPLICIT_THERMAL_SIM_AUTHORIZATION'
    assert m['native_notebook_sha256']==NATIVE_SHA and m['prior_frozen_count_review_sha256']==COUNT_FREEZE and m['frozen_hazard_review_sha256']==HAZARD_FREEZE
    plans=m['plans'];assert len(plans)==9 and {(p['group_id'],p['arm']) for p in plans}=={(f'robod-window-{j}',a) for j in (1,2,3) for a in ARMS}
    assert all(p['split']=='measured_validation_only' and p['steps']==864 and p['n_rooms']==5 and p['id']==f"robod-w{p['group_id'][-1]}-{p['arm']}" for p in plans)
    cf=prior/'all-models-freeze-reviewed.json';hf=hazard/'final-hazard-freeze.json';assert sha(cf)==COUNT_FREEZE and sha(hf)==HAZARD_FREEZE
    c,h=read(cf),read(hf);models={};hm={}
    for k,d in COUNT_SOURCES.items():assert sha(prior/k)==d==c['source_hashes'][k],k
    for k,d in HAZARD_SOURCES.items():assert sha(hazard/k)==d==h['evaluation_runtime_source_hashes'][k],k
    for k,d in MODEL_PINS.items():
        p=prior/f'final-{k}'/'model.json';assert sha(p)==d==c[k]['model_sha256'];models[k]=read(p)
        assert models[k]['artifact_count_max']==(2 if k=='stock' else 3) and set(models[k]['models'])=={'x','schedule','event'}
        for b,a in models[k]['models'].items():
            for key in ('threshold','native_intersection_threshold','coverage_threshold'):assert a[key]==c[k]['thresholds'][b][key]
        for key in ('threshold','native_intersection_threshold','coverage_threshold'):assert models[k]['persistence'][key]==c[k]['persistence_thresholds'][key]
    for k,d in HAZARD_PINS.items():
        p=hazard/k/'model.json';assert sha(p)==d==h['models'][k]['sha256'];hm[k]=read(p);assert hm[k]['calibration']==h['models'][k]['calibrated_thresholds']
    assert hm['H2']['no_new_unique_observations'] and hm['H2']['alias_of_H1_model_sha256']==HAZARD_PINS['H1'] and hm['H2']['model']==hm['H1']['model'] and hm['H2']['calibration']==hm['H1']['calibration']
    return m,models,hm

def load_episode(root,p,rr,room_features,global_features):
    d=root/'episodes'/p['id'];r=read(d/'receipt.json');assert sha(d/'receipt.json')==rr['receipt_sha256']
    assert r['plan']==p and r['steps']==p['steps'] and r['registered_replay_manifest_sha256']==MANIFEST_SHA and r['notebook_sha256']==NATIVE_SHA
    assert r['all_decision_count_reconciliations']==864 and r['all_reward_t_minus2_checks']==862 and r['all_public_clock_checks']==864
    assert r['source_labels_exact'] is (None if p['arm']=='stock_occupancy' else True)
    assert r['headcount_normalizer']==0.0 and sha(d/'config.gin')==p['config_sha256']==rr['config_sha256']==r['actual_config_sha256']
    assert sha(d/'data.npz')==rr['data_sha256']==r['data_sha256']
    assert sha(d/'native_gate_context.npz')==rr['native_gate_context_sha256']==r['native_gate_context_sha256']
    # Only after release gates/hashes: exact arrays. No source raw CSV needed.
    with np.load(d/'data.npz',allow_pickle=False) as z:
        fields=('X','global_X','X_valid','global_valid','count_now','count_action','native_vacant','native_counts','native_confidence','native_low','native_high','decision_time','label_start','label_end','action_label_start','action_label_end','action_sha','room_names','ahu_index')
        x={k:np.array(z[k]) for k in fields}
        assert tuple(z['feature_names'].tolist())==tuple(room_features) and tuple(z['global_feature_names'].tolist())==tuple(global_features)
    with np.load(d/'native_gate_context.npz',allow_pickle=False) as z:ctx={k:np.array(z[k],bool) for k in CONTEXT}
    assert x['X'].shape==(864,5,43) and x['global_X'].shape==(864,18) and all(v.shape==(864,) for v in ctx.values())
    assert x['X_valid'].shape==x['X'].shape and x['global_valid'].shape==x['global_X'].shape
    assert np.array_equal(x['X_valid'],np.isfinite(x['X'])) and np.array_equal(x['global_valid'],np.isfinite(x['global_X']))
    for k in ('count_now','count_action','native_vacant','native_counts','native_confidence','native_low','native_high'):assert x[k].shape==(864,5),k
    assert set(x['room_names'].tolist())==set(p['room_map']) and len(set(x['room_names']))==5
    assert x['action_sha'].shape==(864,) and all(len(str(v))==64 for v in x['action_sha'])
    timeline={k:np.array([stamp(v) for v in x[k]]) for k in ('decision_time','label_start','label_end','action_label_start','action_label_end')};t=timeline['decision_time']
    assert t[0]==stamp(p['simulation_start']) and np.all(np.diff(t)==300)
    assert np.array_equal(timeline['label_start'],t-300) and np.array_equal(timeline['label_end'],t)
    assert np.array_equal(timeline['action_label_start'],t+300) and np.array_equal(timeline['action_label_end'],t+600)
    assert np.array_equal(x['count_action'][:-2],x['count_now'][2:])
    total=x['global_X'][:,list(global_features).index('headcount_gateway')].astype(float)
    # True source/aggregate reconciliation is verified, not a feature or a
    # criterion for skipping counts > trained K. Assert collector contract.
    assert valid_truth(x['count_now']).all() and valid_truth(x['count_action']).all() and np.all(np.isfinite(total))
    assert np.array_equal(np.sum(x['count_now'],axis=1).astype(int),total.astype(int)) and np.all(np.abs(total-np.rint(total))<1e-5)
    x.update(plan=p,context=ctx,total=total,receipt_sha256=rr['receipt_sha256'],data_sha256=rr['data_sha256'],native_context_sha256=rr['native_gate_context_sha256'])
    return x

def scopes(e,G):
    X=e['global_X'];ctx=e['context'];T,R=e['count_now'].shape
    total=e['total'];nonnull=np.isfinite(total)&(total>=0);positive=nonnull&(total>0)
    interpreted=(X[:,G.index('schedule_now')]>.5);service=ctx['native_ctx_now']&~ctx['native_ctx_empty']&~ctx['native_ctx_eod']&positive
    tmask={'all':np.ones(T,bool),'raw_scheduled':ctx['raw_schedule_now'],'raw_unscheduled':~ctx['raw_schedule_now'],'raw_preopening':ctx['raw_schedule_soon']&~ctx['raw_schedule_now'],'interpreted_schedule_nonempty':interpreted&positive,'positive_aggregate':positive,'empty_aggregate':nonnull&(total==0),'native_service':service,'native_departure_gate':service&ctx['native_gate'],'native_service_no_departure_gate':service&~ctx['native_gate']}
    # Actual native target projection implies these calls; scope not inferred
    # from labels or model class support. Keep exact common proposal mask.
    proposal=np.asarray(e['native_vacant'],bool)
    # Recorded wider native bands can occur outside departure gate or positive
    # service. Keep that full mask and report active departure gate separately.
    return {k:np.broadcast_to(v[:,None],(T,R)) for k,v in tmask.items()},proposal,service

def binary_counts(y,call,mask):
    valid=mask&valid_truth(y);truth=y==0;called=valid&call;false=called&~truth;good=called&truth
    return {'scoped_room_ticks':i(mask),'valid_truth_room_ticks':i(valid),'unknown_truth_room_ticks':i(mask&~valid_truth(y)),'actual_vacant':i(valid&truth),'actual_occupied':i(valid&~truth),'called_vacant':i(called),'true_vacant_admitted':i(good),'false_vacant_occupied':i(false),'abstained':i(valid&~call)}
def add_rates(d):
    d=dict(d);d.update(vacancy_precision=div(d['true_vacant_admitted'],d['called_vacant']),vacancy_recall=div(d['true_vacant_admitted'],d['actual_vacant']),false_vacancy_rate=div(d['false_vacant_occupied'],d['actual_occupied']),decision_coverage=div(d['called_vacant'],d['valid_truth_room_ticks']));return d

def false_runs(y,call,mask):
    false=mask&valid_truth(y)&(y>0)&call;prev=np.vstack((np.zeros((1,false.shape[1]),bool),false[:-1]));n=i(false&~prev);age=np.zeros(false.shape[1],int);long=0
    for row in false:age=np.where(row,age+1,0);long=max(long,int(age.max()))
    return {'false_runs':n,'longest_false_run_ticks':long,'longest_false_run_minutes':5*long}

def ranking_diagnostic(y,score,eligible,scope,k,*,lowest=False,seed=786721):
    # Retrospective exact-budget comparison only, no deployment threshold.
    # Ties are deterministic and labels never enter ordering. Unsupported
    # predictions cannot be made into synthetic supported calls.
    m=eligible&scope&np.isfinite(score);available=i(m)
    if k==0 or k>available:return {'available':False,'requested_calls':int(k),'eligible_scores':available,'reason':'zero target calls' if k==0 else 'not enough supported scores'}
    z=score[m];rt=np.random.default_rng(seed).random(len(z));order=np.lexsort((rt,z if lowest else -z));flag=np.zeros(len(z),bool);flag[order[:k]]=True;calls=np.zeros(y.shape,bool);calls[m]=flag
    return {'available':True,'requested_calls':int(k),'eligible_scores':available,'rank_only_not_deployment':True,**add_rates(binary_counts(y,calls,scope)),**false_runs(y,calls,scope)}

def count_scores(q,truth,support,mask,aggregate_ok,K):
    """All raw labels enter MAE and vacancy scores; no clipping or class dropping."""
    y=np.asarray(truth,float);valid=mask&valid_truth(y);qok=no_nan_prob(q);use=valid&qok
    within=integral(y)&(y<=K);out=valid&~within
    exp=np.asarray(q,float)@np.arange(K+1);p0=q[...,0];vacant=y==0
    def cls(m):
        s=use&m;inside=s&within;absum=float(np.abs(exp[s]-y[s]).sum());sqsum=float(np.square(exp[s]-y[s]).sum())
        # Bounded predictions are retained on aggregate-unsupported and >K
        # targets. Categorical NLL is conditional-on-label-support only;
        # beyond K the exact count model assigns zero probability.
        yi=np.rint(y[inside]).astype(int);r=q[inside];truep=r[np.arange(len(yi)),yi];zero=i(truep<=0)
        nllsum=float(-np.log(np.maximum(truep,1e-300)).sum());brier=float(np.square(p0[s]-vacant[s]).sum());bl=float(-np.log(np.maximum(np.where(vacant[s],p0[s],1.-p0[s]),1e-12)).sum())
        return {'valid_room_ticks':i(valid&m),'scored_room_ticks':i(s),'unscored_room_ticks':i(valid&m&~qok),'count_absolute_error_sum':absum,'count_squared_error_sum':sqsum,'count_MAE':div(absum,i(s)),'count_RMSE':math.sqrt(sqsum/i(s)) if i(s) else None,'label_support_count_scored':i(inside),'label_outside_support_scored':i(s&~within),'zero_count_probability_within_support':zero,'count_NLL_sum_within_support_floored_at_1e300':nllsum,'count_NLL_within_support_floored_at_1e300':div(nllsum,i(inside)),'count_NLL_all_exact':None if i(s&~within) or zero else div(nllsum,i(inside)),'count_NLL_all_exact_is_infinite':bool(i(s&~within) or zero),'vacancy_brier_sum':brier,'vacancy_brier':div(brier,i(s)),'vacancy_logloss_sum':bl,'vacancy_logloss':div(bl,i(s))}
    return {'raw_valid_room_ticks':i(valid),'raw_label_outside_model_support':i(out),'raw_count_gt_K':i(valid&(y>K)),'raw_noninteger_count':i(valid&~integral(y)),'raw_gt_K_despite_aggregate_support':i(valid&(y>K)&aggregate_ok[:,None]),'conditioned_inference_room_ticks':i(valid&support[:,None]),'actual_label_supported_room_ticks':i(valid&within),'all_raw_model_predictions':cls(np.ones_like(mask,bool)),'within_true_count_support':cls(within),'outside_true_count_support':cls(~within),'conditioned_inference_only':cls(support[:,None]),'unconditioned_fallback_only':cls(~support[:,None])}

def event_masks(y):
    change=np.zeros(y.shape,bool);known=valid_truth(y);change[1:]=known[1:]&known[:-1]&(y[1:]!=y[:-1]);lag1=np.zeros_like(change);lag1[1:]=change[:-1];lag23=np.zeros_like(change);lag23[2:]|=change[:-2];lag23[3:]|=change[:-3]
    return {'same_tick_change':change,'one_tick_after_change':~change&lag1,'two_three_ticks_after_change':~change&~lag1&lag23,'stable_or_initial':~change&~lag1&~lag23}

def veto_metrics(y,proposal,accepted,retracted,scope,supported,service=None):
    # Unconditioned or unavailable model evidence does NOT erase a native
    # vacancy. Distinguish accepted evidence, explicit veto and native fallback.
    assert not np.any(accepted&~proposal) and not np.any(retracted&~proposal) and not np.any(accepted&retracted)
    service=np.ones_like(proposal,bool) if service is None else np.broadcast_to(service[:,None],proposal.shape)
    assert not np.any(retracted&~service);kept=proposal&~retracted;native=add_rates(binary_counts(y,proposal,scope));retained=add_rates(binary_counts(y,kept,scope));valid=scope&valid_truth(y);truth=y==0
    return {'native':native,'retained_applied_proposals':retained,'verifier_supported_native_proposals':i(proposal&scope&supported),'verifier_accepted':i(accepted&scope),'explicit_vetoes':i(retracted&scope),'unsupported_native_fallbacks':i(proposal&scope&service&~supported),'not_enabled_outside_service_native_fallbacks':i(proposal&scope&~service),'true_native_proposals_vetoed':i(retracted&valid&truth),'false_native_proposals_vetoed':i(retracted&valid&~truth),'native_proposal_retention':div(i(kept&scope),i(proposal&scope)),'eligible_true_native_retention':div(retained['true_vacant_admitted'],native['true_vacant_admitted']),'native_false_runs':false_runs(y,proposal,scope),'retained_false_runs':false_runs(y,kept,scope)}

def causal_features(e,RF,GF):
    from occupancy_model import CausalFeatures
    from event_filter import EventFeatures
    b=CausalFeatures(RF,GF);ev=EventFeatures(RF,GF);xx=[];sched=[];ex=[];es=[]
    for t,(X,G,V,W) in enumerate(zip(e['X'],e['global_X'],e['X_valid'],e['global_valid'])):
        a,s=b.one(X,V,G,W,reset=t==0);z,ok=ev.one(X,V,G,W,reset=t==0);xx.append(a);sched.append(s);ex.append(z);es.append(ok)
    return np.asarray(xx),np.asarray(sched),np.asarray(ex),np.asarray(es)

def infer_count(artifact,feature,features,event_features,event_support,total,direct_future=None):
    from occupancy_model import OccupancyInference,condition_counts,normalized
    from event_filter import LearnedEventFilter
    p=[];f=[];ok=[]
    if feature=='event':
        m=LearnedEventFilter(artifact);mix=float(artifact['future_direct_mix']);assert direct_future is not None
        for t,x in enumerate(total):
            n,a,s=m.step(event_features[t],float(x),event_support[t],reset=t==0);p.append(n);f.append((1-mix)*a+mix*direct_future[t]);ok.append(s)
    elif feature=='persistence':
        # Exact original frozen persistence comparator (no new calibration).
        A=np.asarray(artifact['transition'],float);K=A.shape[-1]-1;R=features.shape[1];pr=None;prtotal=None
        for x in total:
            if pr is None:q=np.full((R,K+1),1./(K+1))
            else:
                delta=x-prtotal if math.isfinite(float(x)) and prtotal is not None else 0.;idx=0 if delta<-.5 else 2 if delta>.5 else 1;q=pr@A[idx]
            c=condition_counts(q,float(x));s=c is not None;c=c if s else normalized(q);p.append(c);f.append(c.copy());ok.append(s);pr=c;prtotal=float(x) if math.isfinite(float(x)) else None
    else:
        # Exact deployment-time filter, resets prior after unsupported totals.
        # Old offline batch lagged evaluator can propagate after an invalid prior
        # aggregate; live controller deliberately does not. No new model.
        m=OccupancyInference(artifact)
        for t,x in enumerate(total):
            n,a,s=m.step(features[t],float(x),reset=t==0);p.append(n);f.append(a);ok.append(s)
    return np.asarray(p),np.asarray(f),np.asarray(ok,bool)

def evaluate_count(e,artifact,feature,K,now,future,supported,sc,prop,service,RF):
    y0=e['count_now'];y1=e['count_action'];agg=aggregate_supported(e['total'],y0.shape[1],K);score=np.minimum(now[...,0],future[...,0]);finite=no_nan_prob(now).all(axis=1)&no_nan_prob(future).all(axis=1)
    assert not np.any(supported&~agg),'conditioning outside class support'
    ready=supported&finite;per_room=ready[:,None]&np.isfinite(e['X'][:,:,RF.index('prediction_sigma_K')]);threshold=float(artifact['native_intersection_threshold'])
    # Operational fallback is native on unsupported/invalid prediction. Never
    # treat label out-of-range as a deployment gate (truth not known online).
    enabled=per_room&service[:,None];accepted=prop&enabled&(score>=threshold);veto=prop&enabled&~accepted
    counts={};admissions={};vmetrics={}
    for name,scope in sc.items():
        counts[name]={'now':count_scores(now,y0,supported,scope,agg,K),'action':count_scores(future,y1,supported,scope,agg,K)}
        admissions[name]={'model_only_at_frozen_threshold':add_rates(binary_counts(y1,per_room&(score>=float(artifact['threshold'])),scope)),'model_only_at_frozen_coverage_cutoff':add_rates(binary_counts(y1,per_room&(score>=float(artifact['coverage_threshold'])),scope)),'unsupported_abstained_room_ticks':i(scope&~per_room),'retrospective_equal_native_call_budget':ranking_diagnostic(y1,score,per_room,scope,i(prop&scope))}
        vmetrics[name]=veto_metrics(y1,prop,accepted,veto,scope,per_room,service)
    eres={k:count_scores(now,y0,supported,sc['positive_aggregate']&m,agg,K) for k,m in event_masks(y0).items()}
    aggregate_error=np.abs((now@np.arange(K+1)).sum(axis=1)-e['total'])
    return {'K':K,'feature':feature,'fixed_thresholds':{k:float(artifact[k]) for k in ('threshold','native_intersection_threshold','coverage_threshold')},'conditioning':{'ticks':len(agg),'aggregate_supported_ticks':i(agg),'aggregate_above_RK_ticks':i(valid_truth(e['total'])&(e['total']>y0.shape[1]*K)),'aggregate_noninteger_ticks':i(valid_truth(e['total'])&~integral(e['total'])),'aggregate_invalid_ticks':i(~valid_truth(e['total'])),'conditioned_ticks':i(supported),'unconditioned_ticks':i(~supported),'valid_model_output_ticks':i(finite),'decision_supported_ticks':i(ready),'target_now_any_room_gt_K_ticks':i(np.any(y0>K,axis=1)),'target_now_any_room_gt_K_despite_aggregate_support_ticks':i(np.any(y0>K,axis=1)&agg),'target_action_any_room_gt_K_ticks':i(np.any(y1>K,axis=1)),'actual_future_total_above_RK_ticks_offline_only':i(np.sum(y1,axis=1)>y0.shape[1]*K),'aggregate_max_error_conditioned':float(aggregate_error[supported].max()) if supported.any() else None},'scoped_count_metrics':counts,'model_only_admission':admissions,'native_veto':vmetrics,'count_now_change_strata_positive_aggregate':eres,'native_veto_action_change_strata_positive_aggregate':{k:veto_metrics(y1,prop,accepted,veto,sc['positive_aggregate']&q,per_room,service) for k,q in event_masks(y1).items()}}

def evaluate_hazard(e,artifact,sc,prop,service,RF,GF):
    from hazard_features import HazardFeatures
    b=HazardFeatures(RF,GF);m=artifact['model'];scores=[]
    for t in range(len(e['total'])):
        a,_=b.one(e['X'][t],e['global_X'][t],(prop[t]&service[t]),e['native_counts'][t],e['native_confidence'][t],reset=t==0)
        s=np.clip((a-np.asarray(m['mean']))/np.asarray(m['std']),-8.,8.)@np.asarray(m['coef'])+float(m['intercept']);scores.append(s)
    z=np.asarray(scores);c=artifact['calibration']['hazard'];ab=c['platt'];p=1./(1.+np.exp(-np.clip(np.clip((z-ab['mean'])/ab['scale'],-20.,20.)*ab['a']+ab['b'],-80.,80.)))
    # H1 is a binary conditional hazard, not a count distribution. Exact
    # frozen overlay does NOT impose K3 aggregate support; report separately.
    ready=np.isfinite(z).all(axis=1)&valid_truth(e['total']);valid=ready[:,None]&np.isfinite(e['X'][:,:,RF.index('prediction_sigma_K')]);y=e['count_action'];hazard=y>0
    methods={};masks={}
    for name,scope in sc.items():
        mask=scope&prop&service[:,None]&valid_truth(y)&np.isfinite(p);pp=p[mask];yy=hazard[mask];brier=float(np.square(pp-yy).sum());nll=float(-np.log(np.maximum(np.where(yy,pp,1.-pp),1e-12)).sum())
        masks[name]={'conditional_native_proposals':i(scope&prop&service[:,None]),'full_native_proposals':i(scope&prop),'scored_native_proposals':i(mask),'actual_false_native':i(mask&hazard),'conditional_false_Brier_sum':brier,'conditional_false_Brier':div(brier,len(pp)),'conditional_false_NLL_sum':nll,'conditional_false_NLL':div(nll,len(pp))}
        methods[name]={}
        for k in CUTOFFS:
            th=float(c['score_thresholds'][k]);enabled=valid&service[:,None];a=prop&enabled&(z<=th);v=prop&enabled&~a;methods[name][k]=veto_metrics(y,prop,a,v,scope,valid,service)
            native_scope=scope&prop&service[:,None];budget=int(np.floor(float(k)*i(native_scope)+1e-10));methods[name][k]['retrospective_matched_native_retention']=ranking_diagnostic(y,z,valid&prop&service[:,None],native_scope,budget,lowest=True,seed=641877)
    return {'scope':'binary risk conditional on actual native vacancy proposals; no count MAE claimed','fixed_score_cutoffs':c['score_thresholds'],'fixed_probability_cutoffs':c['risk_probability_thresholds'],'supported_ticks':i(ready),'unsupported_ticks':i(~ready),'aggregate_above_3R_ticks_diagnostic_not_gate':i(valid_truth(e['total'])&(e['total']>3*y.shape[1])),'native_proposals_on_aggregate_above_3R':i(prop&(e['total']>3*y.shape[1])[:,None]),'proper_hazard_metrics':masks,'native_veto_at_frozen_cutoffs':methods,'native_veto_action_change_strata_positive_aggregate_at_primary_cutoff':{k:veto_metrics(y,prop,prop&valid&service[:,None]&(z<=float(c['score_thresholds']['0.9'])),prop&valid&service[:,None]&(z>float(c['score_thresholds']['0.9'])),sc['positive_aggregate']&q,valid,service) for k,q in event_masks(y).items()}}

def evaluate_episode(e,models,hm,RF,GF):
    sc,prop,service=scopes(e,GF);base={'plan_id':e['plan']['id'],'arm':e['plan']['arm'],'group_id':e['plan']['group_id'],'steps':len(e['total']),'rooms':e['count_now'].shape[1],'digests':{k:e[k] for k in ('data_sha256','receipt_sha256','native_context_sha256')},'scopes':{k:i(v) for k,v in sc.items()},'native':{},'models':{},'hazard':{}}
    for k,s in sc.items():base['native'][k]={'count_now':add_rates(binary_counts(e['count_now'],prop,s)),'count_action':add_rates(binary_counts(e['count_action'],prop,s)),'false_vacancy_runs':false_runs(e['count_action'],prop,s)}
    X,S,EX,ES=causal_features(e,RF,GF)
    for variant,m in models.items():
        K=m['artifact_count_max'];out={};direct=None
        for feat in ('x','schedule','event','persistence'):
            a=m['persistence'] if feat=='persistence' else m['models'][feat];pr,fu,ok=infer_count(a,feat,S if feat=='schedule' else X,EX,ES,e['total'],direct)
            if feat=='x':direct=fu
            out[feat]=evaluate_count(e,a,feat,K,pr,fu,ok,sc,prop,service,RF)
        base['models'][variant]=out
    base['hazard']['H1']=evaluate_hazard(e,hm['H1'],sc,prop,service,RF,GF);base['hazard']['H2']={'exact_alias_of_H1':True,'model_sha256':HAZARD_PINS['H2'],'same_metrics_as':'H1'}
    return base

def aggregate_arm(rows):
    # Exact micro counts plus equal-case means; no pooling raw-count vs
    # synthetic presence vs stock. Keep entire per-case metrics separately.
    result={'groups':len(rows),'decisions':sum(r['steps'] for r in rows),'room_ticks':sum(r['steps']*r['rooms'] for r in rows),'count_models':{},'hazard':{},'native':{}}
    def pool_binary(xs):
        ks=('scoped_room_ticks','valid_truth_room_ticks','unknown_truth_room_ticks','actual_vacant','actual_occupied','called_vacant','true_vacant_admitted','false_vacant_occupied','abstained');return add_rates({k:sum(r[k] for r in xs) for k in ks})
    def pool_count(xs):
        n=sum(r['scored_room_ticks'] for r in xs);a=sum(r['count_absolute_error_sum'] for r in xs);b=sum(r['vacancy_brier_sum'] for r in xs);nl=sum(r['vacancy_logloss_sum'] for r in xs);fit=[r['count_MAE'] for r in xs if r['count_MAE'] is not None]
        return {'scored_room_ticks':n,'unscored_room_ticks':sum(r['unscored_room_ticks'] for r in xs),'count_MAE_micro_raw':div(a,n),'count_MAE_equal_case':float(np.mean(fit)) if fit else None,'vacancy_Brier_micro':div(b,n),'vacancy_NLL_micro':div(nl,n),'label_outside_support_scored':sum(r['label_outside_support_scored'] for r in xs),'count_NLL_all_exact_is_infinite':any(r['count_NLL_all_exact_is_infinite'] for r in xs)}
    def pool_veto(xs):
        native=pool_binary([r['native'] for r in xs]);kept=pool_binary([r['retained_applied_proposals'] for r in xs]);return {'native':native,'retained_applied_proposals':kept,'explicit_vetoes':sum(r['explicit_vetoes'] for r in xs),'unsupported_native_fallbacks':sum(r['unsupported_native_fallbacks'] for r in xs),'not_enabled_outside_service_native_fallbacks':sum(r['not_enabled_outside_service_native_fallbacks'] for r in xs),'true_native_proposals_vetoed':sum(r['true_native_proposals_vetoed'] for r in xs),'false_native_proposals_vetoed':sum(r['false_native_proposals_vetoed'] for r in xs),'native_proposal_retention':div(kept['called_vacant'],native['called_vacant']),'native_false_runs':sum(r['native_false_runs']['false_runs'] for r in xs),'native_longest_false_run_ticks':max(r['native_false_runs']['longest_false_run_ticks'] for r in xs),'retained_false_runs':sum(r['retained_false_runs']['false_runs'] for r in xs),'retained_longest_false_run_ticks':max(r['retained_false_runs']['longest_false_run_ticks'] for r in xs)}
    for scope in ('all','positive_aggregate','native_service','native_departure_gate'):
        result['native'][scope]=pool_binary([r['native'][scope]['count_action'] for r in rows])
    for v in rows[0]['models']:
        result['count_models'][v]={}
        for b in rows[0]['models'][v]:
            xs=[r['models'][v][b] for r in rows];d={}
            # Include all raw count errors and support/operational service views.
            for s in ('all','positive_aggregate','native_service','native_departure_gate'):
                d[s]={'now':pool_count([x['scoped_count_metrics'][s]['now']['all_raw_model_predictions'] for x in xs]),'action':pool_count([x['scoped_count_metrics'][s]['action']['all_raw_model_predictions'] for x in xs]),'native_veto':pool_veto([x['native_veto'][s] for x in xs])}
            d['conditioning_totals']={k:sum(x['conditioning'][k] for x in xs) for k in ('ticks','aggregate_supported_ticks','aggregate_above_RK_ticks','aggregate_noninteger_ticks','aggregate_invalid_ticks','conditioned_ticks','unconditioned_ticks','decision_supported_ticks','target_now_any_room_gt_K_ticks','target_now_any_room_gt_K_despite_aggregate_support_ticks','target_action_any_room_gt_K_ticks','actual_future_total_above_RK_ticks_offline_only')};result['count_models'][v][b]=d
    for s in ('all','positive_aggregate','native_service','native_departure_gate'):
        result['hazard'][s]={k:pool_veto([x['hazard']['H1']['native_veto_at_frozen_cutoffs'][s][k] for x in rows]) for k in CUTOFFS}
    result['hazard']['H2_alias_of_H1']=True
    return result

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--manifest',type=Path,required=True);a.add_argument('--prior-dir',type=Path,required=True);a.add_argument('--hazard-dir',type=Path,required=True);a.add_argument('--verify-only',action='store_true');a.add_argument('--replay-root',type=Path);a.add_argument('--release-receipt',type=Path);a.add_argument('--approved-release-sha');a.add_argument('--prelaunch-freeze',type=Path);a.add_argument('--metric-protocol',type=Path);a.add_argument('--out',type=Path);x=a.parse_args()
    m,models,hm=validate_inputs(x.manifest,x.prior_dir,x.hazard_dir)
    if x.verify_only:print(json.dumps({'metadata_source_model_pins_verified':True,'manifest_sha256':MANIFEST_SHA,'evaluator_sha256':sha(__file__),'n_plans':len(m['plans']),'count_model_sha256':MODEL_PINS,'hazard_model_sha256':HAZARD_PINS,'no_data_access':True},indent=2));return
    assert x.replay_root and x.release_receipt and x.approved_release_sha and x.prelaunch_freeze and x.metric_protocol and x.out and not x.out.exists(),'one explicitly reviewed release; new output only'
    assert sha(x.release_receipt)==x.approved_release_sha;release=read(x.release_receipt)
    assert release['manifest_sha256']==MANIFEST_SHA and release['evaluator_sha256']==sha(__file__) and release['root_approved_single_evaluation'] is True
    assert sha(x.prelaunch_freeze)==release['prelaunch_freeze_sha256'] and sha(x.metric_protocol)==release['metric_protocol_sha256']
    pre=read(x.prelaunch_freeze);assert pre['replay_manifest_sha256']==MANIFEST_SHA and pre['evaluator_sha256']==sha(__file__) and pre['metric_protocol_sha256']==sha(x.metric_protocol)
    assert release['registered_nine_complete'] is True and release['source_trace_sha256']==m['source_trace_sha256']
    assert set(release['cases'])==set(p['id'] for p in m['plans'])
    for p in m['plans']:
        d=x.replay_root/'episodes'/p['id'];rr=release['cases'][p['id']];assert set(rr)=={'data_sha256','receipt_sha256','native_gate_context_sha256','config_sha256'}
        for n,k in [('data.npz','data_sha256'),('receipt.json','receipt_sha256'),('native_gate_context.npz','native_gate_context_sha256'),('config.gin','config_sha256')]:assert sha(d/n)==rr[k],(p['id'],n)
    # Only import exact pinned dependency code. All features computed causally
    # from one factual V68 trajectory per arm; no altered simulator action.
    sys.path[:0]=[str(x.prior_dir),str(x.hazard_dir)]
    from spec import ROOM_FEATURES,GLOBAL_FEATURES
    from occupancy_model import CausalFeatures
    from event_filter import EventFeatures
    from hazard_features import HazardFeatures
    assert len(ROOM_FEATURES)==43 and len(GLOBAL_FEATURES)==18
    rows=[]
    for p in m['plans']:
        e=load_episode(x.replay_root,p,release['cases'][p['id']],ROOM_FEATURES,GLOBAL_FEATURES);rows.append(evaluate_episode(e,models,hm,list(ROOM_FEATURES),list(GLOBAL_FEATURES)));print(p['id'],'complete',flush=True)
    output={'scope':'Measured-count replay validation only. Synthetic floor/weather/thermal simulator; stock, raw measured counts, and synthetic presence dose kept separate. No fit, no threshold adjustment, no model selection, no nonnative action or causal control-effect claim.','manifest_sha256':MANIFEST_SHA,'evaluator_sha256':sha(__file__),'release_sha256':sha(x.release_receipt),'prelaunch_freeze_sha256':sha(x.prelaunch_freeze),'metric_protocol_sha256':sha(x.metric_protocol),'count_frozen_receipt_sha256':COUNT_FREEZE,'hazard_frozen_receipt_sha256':HAZARD_FREEZE,'count_model_pins':MODEL_PINS,'hazard_model_pins':HAZARD_PINS,'runtime_source_pins':COUNT_SOURCES|HAZARD_SOURCES,'rows':rows,'per_arm':{arm:aggregate_arm([r for r in rows if r['arm']==arm]) for arm in ARMS},'limits':'Count support is not inferred actual-room support; >K actual counts remain in raw MAE and vacancy Brier, categorical exact full NLL is infinite outside support. Unconditioned outputs reported, operational fallback preserves native. H1/H2 binary hazard cannot claim count error. Three paired windows per arm, no iid room-tick inference; no source/derived measured room labels or per-tick predictions exported.'}
    validate_inputs(x.manifest,x.prior_dir,x.hazard_dir);x.out.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n');print('Wrote aggregate results:',x.out.name)
if __name__=='__main__':main()
