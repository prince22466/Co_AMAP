"""Final V72 training protocol: exact repaired V71 e119 FIT/CAL only.

Primary variable-support event/count filter compares original-only with
transfer-augmented training under 3 complete held trajectory folds. Reliability
uses only cross-fitted causal features from the selected primary; C=.01 was
frozen during initial-reference research. All model-family/admission choices
occur before reading the locked original CAL. No acceptance loader or path.
"""
import argparse, datetime, json
from pathlib import Path
import numpy as np
import train_occupancy_v72 as T
import train_filter_v72 as TF
import train_reliability_v72 as TR
from occupancy_model_v72_filter import FilterFeatures, LearnedStateFilter,V72_FILTER_FORMAT,logits_linear,logit
from occupancy_model_v72_reliability import RELIABILITY_FORMAT,RELIABILITY_NAMES,ReliabilityFeatures
from occupancy_model_v72_final import FINAL_RESOURCE_LIMITS,guarded_reliability_step
from occupancy_model_v72 import v72_calibrate,v72_admission
from spec import ROOM_FEATURES,GLOBAL_FEATURES
V71_SHA='e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23'
PRIMARY_PANEL_SHA=T.PANEL_SHA
PRIMARY_PANEL_LOCK='291ed4d2b5117302abdd508bf945309a597b787bb0b8744f1de43bb2b6214473'
TRANSFER_PANEL_SHA='6772b058ca2dc59844d8c18bb7a055aa009556f1dbecacd9bbd1157220993a84'
TRANSFER_PANEL_LOCK='c9449d37882841d2f520527ee0507d08e23feb5f027e2da22b8cabc6c9cfd186'
TRANSFER_VIEW_SHA='8288771e66264a9924023fddaf79a2c8faf1a7c23388c4952a64d482f433ae9f'
TRANSFER_VIEW_LOCK='7cf94fe7015541eb47892384f51d038db4e07b7812ef684a531c5b81cacd9bbc'
COLLECTOR_LOCK_SHA='a6e909eddde99c9454b26b022f2888596bc9ad556c4601fc6564fbf51527f295'
PRIMARY_COLLECTOR_SHA='f2a002b8f713bc4baa5abd06e117ad682177fb41d6ba444419382f7a8715c942'
TRANSFER_COLLECTOR_SHA='d5d9a37d91fe82df8afc8c1e488219b950f324a9d22949ffdfdbbfc69517db6e'
FEATURE_SOURCES={'spec.py':'9493e016d4f9aaf5002789cb6eff040b1df39438eff7d9afab243d031a214334','features_physical.py':'4318204ad0ffa12773335c63d53ef9e2222797d4d3ab18b79bcf596f79ff8178'}
TRANSFER_IDS={'tr-transfer01','tr-transfer02','tr-transfer03'}
FOLDS=(('tr01','tr05','tr09','tr-transfer02'),('tr02','tr06','tr07','tr-transfer03'),('tr03','tr04','tr08','tr-transfer01'))
RELIABILITY_C=.01
STRENGTH=1.

def sources():return {**TR.sources(),**{k:T.sha(Path(__file__).with_name(k)) for k in ('occupancy_model_v72_final.py','train_v72_final.py')}}

def plans(primary,transfer):
    f,c=T.approved_plans(primary);T.ensure(T.sha(transfer)==TRANSFER_VIEW_SHA,'unapproved transfer FIT-only manifest');m=T.read(transfer)
    T.ensure(m['kind']=='occupancy-transfer-supplement' and m['split']=='train' and m['parent_manifest_sha256']==TRANSFER_PANEL_SHA and m['parent_manifest_lock']==TRANSFER_PANEL_LOCK and m['view_lock_sha256']==TRANSFER_VIEW_LOCK,'transfer lock mismatch')
    t=m['plans'];T.ensure({p['id'] for p in t}==TRANSFER_IDS and all(p['split']=='train' and p['steps']==1152 for p in t),'transfer FIT only')
    T.ensure(set(k for fold in FOLDS for k in fold)==T.TRAIN_IDS|TRANSFER_IDS and len(set(k for fold in FOLDS for k in fold))==12 and sum(map(len,FOLDS))==12,'invalid folds')
    for key in ('building_group','weather_group','climate_group'):
        T.ensure(not ({p[key] for p in f+t}&{p[key] for p in c}),'transfer leaks CAL group')
    T.ensure(len({p['building_group'] for p in f+t+c})==15,'duplicate building group')
    return f+t,c

def verify_collector_lock(path):
    T.ensure(T.sha(path)==COLLECTOR_LOCK_SHA,'unexpected revised collector lock');m=T.read(path)
    T.ensure(m['revised_notebook_sha256']==V71_SHA and m['physical_feature_sha256']==FEATURE_SOURCES['features_physical.py'] and m['collector_sources']['collect_revised_factual.py']['source_sha256']==PRIMARY_COLLECTOR_SHA and m['collector_sources']['collect_revised_transfer_factual.py']['source_sha256']==TRANSFER_COLLECTOR_SHA,'revised collector lock inconsistent')


def timestamps(x):
    out=[]
    for a in x:
        z=datetime.datetime.fromisoformat(str(a).replace('Z','+00:00'))
        if z.tzinfo is None:z=z.replace(tzinfo=datetime.timezone.utc)
        out.append(z.timestamp())
    return np.asarray(out)


def raw_episode(root,p,pinned):
    """Read exact approved source-bound FIT/CAL only. Never glob episodes."""
    ident=p['id'];transfer=ident in TRANSFER_IDS;split=p['split']
    T.ensure((ident in T.TRAIN_IDS|TRANSFER_IDS and split=='train') or (ident in T.CAL_IDS and split=='calibration'),'no acceptance loader')
    d=Path(root)/'episodes'/ident;r=T.read(d/'receipt.json');n,R=p['steps'],p['num_rooms']
    T.ensure(pinned['receipt_sha256']==T.sha(d/'receipt.json') and pinned['data_sha256']==T.sha(d/'data.npz') and pinned['config_sha256']==T.sha(d/'config.gin'),'final data lock byte mismatch')
    T.ensure(r['plan']==p and r['steps']==n and r['num_rooms']==R and r['notebook_sha256']==V71_SHA and r['feature_source_sha256']==FEATURE_SOURCES,'revised source/plan/feature mismatch')
    T.ensure(r['source_code_sha256']==(TRANSFER_COLLECTOR_SHA if transfer else PRIMARY_COLLECTOR_SHA) and r['registered_panel_sha256']==(TRANSFER_PANEL_SHA if transfer else PRIMARY_PANEL_SHA) and r['registered_panel_lock']==(TRANSFER_PANEL_LOCK if transfer else PRIMARY_PANEL_LOCK),'unapproved collector/panel')
    T.ensure(r['registered_view_sha256']==(TRANSFER_VIEW_SHA if transfer else T.VIEW_SHA[split]),'wrong view')
    for k,j in (('all_decision_count_reconciliations',n),('all_reward_t_minus2_checks',n-2),('all_public_clock_checks',n),('all_selected_actor_response_checks',n),('all_physical_tank_sensor_checks',n),('all_actual_prior_emitted_command_checks',2*n)):
        T.ensure(r[k]==j,f'{ident}: {k} failed')
    T.ensure(r['data_sha256']==pinned['data_sha256'] and r['actual_config_sha256']==p['config_sha256']==pinned['config_sha256'] and r['headcount_normalizer']==0. and r['max_headcount_integer_reconciliation_error']<1e-4 and r['raw_schedule_present'],'revised config/count mismatch')
    with np.load(d/'data.npz',allow_pickle=False) as z:
        T.ensure(tuple(z['feature_names'].tolist())==tuple(ROOM_FEATURES) and tuple(z['global_feature_names'].tolist())==tuple(GLOBAL_FEATURES),'feature schema mismatch')
        x={k:np.array(z[k]) for k in ('X','global_X','X_valid','global_valid','count_now','count_action','native_vacant','decision_time','label_start','label_end','action_label_start','action_label_end','action_sha')}
        cx={k:np.asarray(z[k],bool) for k in ('raw_schedule_now','raw_schedule_soon','native_ctx_now','native_ctx_empty','native_ctx_eod','native_gate')}
        T.ensure(np.array_equal(z['raw_schedule'],np.column_stack([cx['raw_schedule_now'],cx['raw_schedule_soon']]).astype(np.float32)),'raw schedule mismatch')
    T.ensure(x['X'].shape==(n,R,43) and x['global_X'].shape==(n,18) and x['count_now'].shape==x['count_action'].shape==x['native_vacant'].shape==(n,R),'shape mismatch')
    T.ensure(np.array_equal(np.isfinite(x['X']),x['X_valid']) and np.array_equal(np.isfinite(x['global_X']),x['global_valid']) and all(v.shape==(n,) for v in cx.values()),'validity mismatch')
    tt=timestamps(x['decision_time']);T.ensure(np.all(np.diff(tt)==300) and np.array_equal(timestamps(x['label_start']),tt-300) and np.array_equal(timestamps(x['label_end']),tt) and np.array_equal(timestamps(x['action_label_start']),tt+300) and np.array_equal(timestamps(x['action_label_end']),tt+600),'timestamp mismatch')
    y=x['count_now'].astype(float);a=x['count_action'].astype(float);N=x['global_X'][:,GLOBAL_FEATURES.index('headcount_gateway')].astype(float)
    T.ensure(T.integer_y(y).all() and T.integer_y(a).all() and np.array_equal(y.sum(1),N) and np.array_equal(a[:-2],y[2:]),'integer count or exact t+2 conservation failed')
    service=cx['native_ctx_now']&~cx['native_ctx_empty']&~cx['native_ctx_eod']&(N>0)
    x.update(plan=p,context=cx,total=N,service=service,source_hashes={**pinned,'registered_view_sha256':r['registered_view_sha256'],'collector_sha256':r['source_code_sha256'],'feature_source_sha256':r['feature_source_sha256']});return x


def prep(root,p,pinned):
    e=raw_episode(root,p,pinned);b=FilterFeatures();events=[];valid=[];contexts=[];supported=[]
    for X,G,V,W,rn,rs in zip(e['X'],e['global_X'],e['X_valid'],e['global_valid'],e['context']['raw_schedule_now'],e['context']['raw_schedule_soon']):
        x,v,c,N,ok=b.step(X,G,V,W,(rn,rs));events.append(x);valid.append(v);contexts.append(c);supported.append(ok)
    y=e['count_now'];future=e['count_action'];op=np.zeros(len(y),bool);opok=np.zeros(len(y),bool)
    for t in range(len(y)-6):
        if e['total'][t]==0:opok[t]=True;op[t]=bool((e['total'][t+1:t+7]>0).any())
    # Exact overlay's critical room validity and two actual preceding command
    # slots. Collection receipts guarantee contiguous clocks, final selected
    # actor response and both actual-command history checks on every tick.
    fields={k:i for i,k in enumerate(ROOM_FEATURES)}
    critical=[fields[k] for k in ('measured_K','delta_measured_K','innovation_kW','gain_K_per_kW','prediction_sigma_K','current_pred_K','idle_pred_K','outdoor_K')]
    deploy_room=e['X_valid'][:,:,critical].all(2)&(np.arange(len(y))[:,None]>=2)
    return {'plan':p,'events':np.asarray(events,np.float32),'event_supported':np.asarray(valid,bool),'deploy_room':deploy_room,'context':np.asarray(contexts,np.float32),'supported':np.asarray(supported,bool),'now':y,'action':future,'total':e['total'],'opening':op,'opening_valid':opok,'service':e['service'],'native':e['native_vacant'],'source_hashes':e['source_hashes']}


def make_data_lock(root,fit,cal,out,primary,transfer,collector):
    """Opaque byte provenance only; no label data deserialization or fit."""
    pins={}
    for p in fit+cal:
        d=Path(root)/'episodes'/p['id'];r=T.read(d/'receipt.json');q={'receipt_sha256':T.sha(d/'receipt.json'),'data_sha256':T.sha(d/'data.npz'),'config_sha256':T.sha(d/'config.gin')}
        T.ensure(r['plan']==p and r['notebook_sha256']==V71_SHA and r['data_sha256']==q['data_sha256'] and r['actual_config_sha256']==q['config_sha256']==p['config_sha256'],'data lock mismatch');pins[p['id']]=q
    z={'format':'v72-revised-fit-cal-data-lock-v1','primary_manifest_sha256':T.sha(primary),'transfer_fit_view_sha256':T.sha(transfer),'collector_lock_sha256':T.sha(collector),'reference_notebook_sha256':V71_SHA,'sources':sources(),'resource_limits':FINAL_RESOURCE_LIMITS,'fits':list(sorted(p['id'] for p in fit)),'calibration':list(sorted(p['id'] for p in cal)),'data_pins':pins,'acceptance_accessed':False}
    T.write(out,z);print('opaque data lock',T.sha(out),flush=True)


def read_data_lock(a,fit,cal):
    T.ensure(T.sha(a.data_lock)==a.approved_data_lock_sha256,'data lock not approved');z=T.read(a.data_lock)
    T.ensure(z['format']=='v72-revised-fit-cal-data-lock-v1' and z['primary_manifest_sha256']==PRIMARY_PANEL_SHA and z['transfer_fit_view_sha256']==TRANSFER_VIEW_SHA and z['collector_lock_sha256']==COLLECTOR_LOCK_SHA and z['reference_notebook_sha256']==V71_SHA and z['sources']==sources() and z['resource_limits']==FINAL_RESOURCE_LIMITS and z['fits']==sorted(p['id'] for p in fit) and z['calibration']==sorted(p['id'] for p in cal) and not z['acceptance_accessed'],'wrong data lock metadata')
    return z


def infer(model,e):
    m=LearnedStateFilter(model);rf=ReliabilityFeatures();xx=[];mask=[];raw={k:[] for k in ('pn','pa','pj','mu','fu')};lag=[];lag_valid=[];reasons={}
    for event,es,ct,N,ok in zip(e['events'],e['event_supported'],e['context'],e['total'],e['supported']):
        v,x,res=guarded_reliability_step(m,rf,event,es,ct,N,ok);good=x is not None;mask.append(good);R=len(event);xx.append(x if good else np.zeros((R,len(RELIABILITY_NAMES)),np.float32));lv=good and m.older_total is not None and m.p_lag is not None;lag_valid.append(lv);lag.append(m.p_lag@np.arange(m.p_lag.shape[1]) if lv else np.zeros(R));k=res['reason'];reasons[k]=reasons.get(k,0)+1
        for k,key in (('pn','p0_raw'),('pa','p_action_raw'),('pj','p_joint_raw'),('mu','count_now'),('fu','count_action')):raw[k].append(v[key] if good else np.zeros(R))
    out={k:np.asarray(z) for k,z in raw.items()};out.update(supported=np.asarray(mask,bool),X=np.asarray(xx,np.float32),lag_count=np.asarray(lag),lag_valid=np.asarray(lag_valid,bool),resource_reasons=reasons);return out


def zero_net_metrics(e,o):
    y=e['now'];d=np.diff(y,axis=0);z=(d.sum(1)==0)&np.any(d!=0,axis=1);m=(d!=0)&z[:,None];lag_mask=np.zeros_like(y,dtype=bool);lag_mask[2:]=m[:-1]&o['lag_valid'][2:,None];prev_truth=np.zeros_like(y);prev_truth[1:]=y[:-1];nm=(d.sum(1)!=0)&np.any(d!=0,axis=1)
    return {'zero_net_transition_ticks':int(z.sum()),'zero_net_changed_room_ticks':int(m.sum()),'nonzero_aggregate_transition_ticks':int(nm.sum()),'zero_net_changed_rooms_lag_observed':int(lag_mask.sum()),'zero_net_lagged_revised_previous_count_MAE':float(np.abs(o['lag_count']-prev_truth)[lag_mask].mean()) if lag_mask.any() else None,'zero_net_lagged_current_count_MAE':float(np.abs(o['mu']-y)[lag_mask].mean()) if lag_mask.any() else None}


def primary_score(o):return np.minimum(np.minimum(o['pn'],o['pa']),o['pj'])
def deploy_eligible(e,o,service=False):
    # All positive observed aggregate intervals, not a native occupancy or
    # schedule decision. V72 may independently restore positive-count service.
    return TR.eligible(e,o,service)&e['deploy_room']
def fit_reliability(es,O):
    # Do not train the primary physical event likelihood on this projection
    # mask: only the meta admission/reliability learner uses deploy eligibility.
    masked=[{**e,'event_supported':e['event_supported']&e['deploy_room']} for e in es]
    return TR.fit(masked,O,RELIABILITY_C)
def rank_row(e,o,score):
    m=deploy_eligible(e,o);y=TR.labels(e)
    return {'id':e['plan']['id'],'transfer':e['plan']['id'] in TRANSFER_IDS,'rank':TR.rank(score,y,m),'now_MAE':float(np.abs(o['mu']-e['now'])[m].mean()) if m.any() else None,'action_MAE':float(np.abs(o['fu']-e['action'])[m].mean()) if m.any() else None,'event_support':zero_net_metrics(e,o),'resource_reasons':o['resource_reasons']}


def macro(rows):
    # Explicitly omit unavailable empty eligible cohorts but report counts.
    available=[r for r in rows if r['rank']['0.1']['false_fraction'] is not None]
    T.ensure(bool(available),'no eligible FIT rank groups')
    ap=[r['rank']['joint_AP'] for r in available if r['rank']['joint_AP'] is not None]
    return {'macro_false_fraction':float(np.mean([r['rank']['0.1']['false_fraction'] for r in available])),'macro_AP':float(np.mean(ap)) if ap else None,'ranked_groups':len(available)}


def fit_stage(a,fp,lock):
    train=[prep(a.data_root,p,lock['data_pins'][p['id']]) for p in fp];T.ensure(len(train)==12,'wrong FIT corpus');print('FIT prepared',sum(e['now'].size for e in train),'room-ticks',flush=True)
    tables={};OO={};all_oof_primary={}
    for variant in ('original_only','transfer_augmented'):
        O={};models=[];rows=[]
        for fold in FOLDS:
            sub=[e for e in train if e['plan']['id'] not in fold and (variant=='transfer_augmented' or e['plan']['id'] not in TRANSFER_IDS)];held=[e for e in train if e['plan']['id'] in fold];model={**TF.fit(sub),'likelihood_strength':STRENGTH};models.append({'fit_ids':[e['plan']['id'] for e in sub],'held_ids':list(fold),'params':model})
            for e in held:
                ident=e['plan']['id'];o=infer(model,e);O[ident]=o;rows.append(rank_row(e,o,primary_score(o)));print('OOF primary',variant,ident,rows[-1]['rank']['0.1'],flush=True)
        tables[variant]={'rows':rows,'all':macro(rows),'original':macro([r for r in rows if not r['transfer']]),'transfer':macro([r for r in rows if r['transfer']])};OO[variant]=O;all_oof_primary[variant]=models
    chosen=min(tables,key=lambda k:(tables[k]['all']['macro_false_fraction'],-(tables[k]['all']['macro_AP'] or 0.),k!='original_only'));O=OO[chosen];del OO
    primary_rows=tables[chosen]['rows'];reliability_rows=[]
    for fold in FOLDS:
        sub=[e for e in train if e['plan']['id'] not in fold];held=[e for e in train if e['plan']['id'] in fold];m=fit_reliability(sub,O)
        for e in held:
            o=O[e['plan']['id']];s=TR.sigmoid(logits_linear(m,o['X'])[...,0]);reliability_rows.append(rank_row(e,o,s))
    rm=macro(reliability_rows);pm=macro(primary_rows);k1=(rm['macro_false_fraction'],-(rm['macro_AP'] or 0.));k0=(pm['macro_false_fraction'],-(pm['macro_AP'] or 0.));admission='reliability' if k1<k0 else 'primary'
    rel=fit_reliability(train,O);sub=[e for e in train if chosen=='transfer_augmented' or e['plan']['id'] not in TRANSFER_IDS];base={**TF.fit(sub),'format':V72_FILTER_FORMAT,'likelihood_strength':STRENGTH,'admission_score_mode':'conservative_min','training_reference_notebook_sha256':V71_SHA}
    out={'format':RELIABILITY_FORMAT,'manifest_sha256':PRIMARY_PANEL_SHA,'transfer_fit_view_sha256':TRANSFER_VIEW_SHA,'training_reference_notebook_sha256':V71_SHA,'training_reference_feature_source_sha256':FEATURE_SOURCES,'training_reference_scope':'provisional repaired e119 V71, FIT only; no acceptance', 'resource_limits':FINAL_RESOURCE_LIMITS,'base_filter':base,'reliability_model':rel,'reliability_feature_names':list(RELIABILITY_NAMES),'reliability_C':RELIABILITY_C,'selected_primary_variant':chosen,'selected_admission':admission,'FIT_internal_selection':{'primary_table':tables,'OOF_primary_models':all_oof_primary,'selection_rule':'min equal-trajectory macro false fraction at 10% matched deployment-critical-valid, two-command-ready, positive aggregate coverage, tie larger AP, then original_only; reliability versus chosen primary same rank rule, tie primary. Selection on FIT only. Reliability fold check shares primary OOF training models: development selection only, not independent evidence.','reliability_table':{'rows':reliability_rows,'all':rm,'original':macro([r for r in reliability_rows if not r['transfer']]),'transfer':macro([r for r in reliability_rows if r['transfer']])},'chosen_primary':chosen,'chosen_admission':admission},'fit_input_hashes':{e['plan']['id']:e['source_hashes'] for e in train},'data_lock_sha256':T.sha(a.data_lock),'source_hashes':sources(),'calibration_accessed':False,'acceptance_accessed':False}
    T.write(a.out/'fit_model_uncalibrated.json',out);print('FINAL FIT freeze',T.sha(a.out/'fit_model_uncalibrated.json'),chosen,admission,rm,pm,flush=True)


def cal_stage(a,cp,lock):
    z=T.read(a.frozen_fit);T.ensure(z['format']==RELIABILITY_FORMAT and z['source_hashes']==sources() and z['data_lock_sha256']==T.sha(a.data_lock) and z['training_reference_notebook_sha256']==V71_SHA and not z['calibration_accessed'] and not z['acceptance_accessed'],'wrong final FIT checkpoint');cal=[prep(a.data_root,p,lock['data_pins'][p['id']]) for p in cp]
    base=z['base_filter'];raw=[infer(base,e) for e in cal];heads={k:[] for k in ('vacant_now','vacant_action','vacant_joint','opening_within_30m')};rel_rows=[];L=[]
    for e,o in zip(cal,raw):
        y=e['now'];a0=e['action'];m=o['supported'][:,None]&e['event_supported'];w=np.full(y.shape,1./y.size)
        for k,key,q in (('vacant_now','pn',y==0),('vacant_action','pa',a0==0),('vacant_joint','pj',(y==0)&(a0==0))):heads[k].append((logit(o[key])[m],q[m],w[m]))
        op=e['opening_valid']&o['supported'];l=logits_linear(base['opening_model'],e['context'].mean(1))[:,0];heads['opening_within_30m'].append((l[op],e['opening'][op],np.full(int(op.sum()),1./max(1,int(op.sum())))))
        l=logits_linear(z['reliability_model'],o['X'])[...,0];m=deploy_eligible(e,o);L.append(l);rel_rows.append((l[m],TR.labels(e)[m],np.full(int(m.sum()),1./max(1,int(m.sum())))))
    base['calibration']={k:T.platt(v) for k,v in heads.items()};base['opening_deployment_enabled']=False;base['building_action_reference']='current public aggregate persistence, not a learned replacement';base['admission_threshold']=1.0000001
    z['reliability_calibration']=T.platt(rel_rows);P=[TF.predictions(base,e,o,base['admission_score_mode'],1.0000001) for e,o in zip(cal,raw)];S=[v72_calibrate(l,z['reliability_calibration']) for l in L];scores=[s if z['selected_admission']=='reliability' else p['score'] for s,p in zip(S,P)];false_scores=[]
    for e,o,s in zip(cal,raw,scores):false_scores.extend(s[deploy_eligible(e,o)&~TR.labels(e)].tolist())
    th=float(np.nextafter(max(false_scores),np.inf)) if false_scores else 1.0000001;z['admission_threshold']=th;reports=[]
    for e,o,s,rp,p in zip(cal,raw,scores,S,P):
        primary=p['score'].copy();p['score']=s
        p['admit']=np.stack([v72_admission(v,N,th,ok) for v,N,ok in zip(s,e['total'],o['supported'])])&deploy_eligible(e,o)
        y=TR.labels(e);joint=np.where(y,0.,1.);positive=np.broadcast_to(e['total'][:,None]>0,y.shape);native_service=np.broadcast_to(e['service'][:,None],y.shape)&positive
        r=T.metrics(z,{**e,'supported':o['supported']},p);m=deploy_eligible(e,o,True);allpos=deploy_eligible(e,o)
        r.update(matched_service_rank={'primary':TR.rank(primary,y,m),'reliability':TR.rank(rp,y,m)},matched_all_positive_rank={'primary':TR.rank(primary,y,allpos),'reliability':TR.rank(rp,y,allpos)},resource_reasons=o['resource_reasons'],event_support=zero_net_metrics(e,o),selected_admission_probability=T.probability_metrics(s,y,allpos),all_positive_projected_joint=T.binary_metrics(p['admit'],joint,positive),all_positive_projected_action=T.binary_metrics(p['admit'],e['action'],positive),all_positive_false_runs=T.runs(p['admit'],joint,positive),native_service_projected_joint=T.binary_metrics(p['admit'],joint,native_service),eligible_all_positive_roomticks=int(allpos.sum()),eligible_native_service_roomticks=int(m.sum()))
        reports.append(r)
    true=sum(r['all_positive_projected_joint']['true'] for r in reports);false=sum(r['all_positive_projected_joint']['false'] for r in reports);groups=sum(r['all_positive_projected_joint']['true']>0 for r in reports);native=sum(r['scopes']['nonempty']['native_joint']['true'] for r in reports);total=sum(r['all_positive_projected_joint']['actual_vacant'] for r in reports)
    z['calibration_admission_summary']={'scope':'all observed positive integral aggregate, deployment-critical valid, causal two-command-ready; not restricted to native service','true_joint_vacancy_admissions':true,'false_joint_vacancy_admissions':false,'scenario_groups_nonzero_true':groups,'native_true_joint_admissions':native,'true_joint_vacancy_recall':T.div(true,total),'native_service_true_joint_admissions':sum(r['native_service_projected_joint']['true'] for r in reports),'native_service_false_joint_admissions':sum(r['native_service_projected_joint']['false'] for r in reports),'native_service_groups_nonzero_true':sum(r['native_service_projected_joint']['true']>0 for r in reports),'positive_coverage_calibration_gate':bool(true>0 and false==0 and groups>=2),'threshold_frozen_on_cal_only':True,'nominal_gate_is_not_full_replacement_acceptance':True}
    z['cal_input_hashes']={e['plan']['id']:e['source_hashes'] for e in cal};z['fit_checkpoint_sha256']=T.sha(a.frozen_fit);z['calibration_accessed']=True;z['opening_deployment_enabled']=False;T.write(a.out/'model.json',z);T.write(a.out/'calibration_metrics.json',reports);print('FINAL CAL',T.sha(a.out/'model.json'),z['calibration_admission_summary'],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--transfer-fit-view',type=Path,required=True);p.add_argument('--collector-lock',type=Path,required=True);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--stage',choices=('opaque-lock','fit','calibrate'),required=True);p.add_argument('--data-lock',type=Path);p.add_argument('--approved-data-lock-sha256');p.add_argument('--frozen-fit',type=Path);p.add_argument('--root-approved-fit-cal',action='store_true');a=p.parse_args();verify_collector_lock(a.collector_lock);fp,cp=plans(a.manifest,a.transfer_fit_view);a.out.mkdir(parents=True,exist_ok=False)
    if a.stage=='opaque-lock':make_data_lock(a.data_root,fp,cp,a.out/'data_lock.json',a.manifest,a.transfer_fit_view,a.collector_lock);return
    T.ensure(a.root_approved_fit_cal and a.data_lock and a.approved_data_lock_sha256,'explicit root approval and exact data lock required');lock=read_data_lock(a,fp,cp)
    if a.stage=='fit':fit_stage(a,fp,lock)
    else:
        T.ensure(a.frozen_fit is not None,'missing frozen FIT weights');cal_stage(a,cp,lock)
if __name__=='__main__':main()
