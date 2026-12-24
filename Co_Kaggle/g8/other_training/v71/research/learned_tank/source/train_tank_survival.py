"""Fixed exploratory training on exact train6; separate exploratory calibration3.
No transfer-validation loader or control promotion. Single-thread CPU only.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression,PoissonRegressor
from tank_dataset import TRAIN,CAL,FIT_GROUPS,read_episode,sha,load_json,write_json,support
from tank_features import FEATURE_NAMES,CLOCK_ONLY_NAMES,HORIZONS
from tank_survival import FORMAT,H,START,PROXY_BIN_ENDS,PROXY_BIN_STARTS,bin_design,cdf,logits,flow_proxy
THRESHOLDS=(.05,.10,.25,.50)
MODEL_C=.1;CAL_C=.2;DEMAND_ALPHA=.2

def make_encoder(es,names):
    ids=[FEATURE_NAMES.index(k) for k in names];x=np.concatenate([e['F'][e['idle']][:,ids] for e in es],axis=0)
    med=[];scale=[]
    for j in range(len(ids)):
        v=x[:,j];v=v[np.isfinite(v)]
        m=float(np.median(v)) if len(v) else 0.;s=float(np.std(v)) if len(v) else 1.;med.append(m);scale.append(s if s>1.e-6 else 1.)
    return dict(indices=ids,feature_names=list(names),median=med,scale=scale)
def weight_group(rows):
    # Equal weight per trajectory, not seven thousand independent demand spells.
    W=np.concatenate([np.full(len(x),1./max(1,len(x))) for x in rows]);return W*len(W)/max(1.,W.sum())
def risk_rows(e):
    m=e['idle'][:,None];d=e['duration'][:,None];a=e['event'][:,None]
    # At risk at interval start, observed event inside bin or observed
    # no-event through complete bin. Unresolved partial bins omitted.
    y=a&(d>START)&(d<=H)
    include=m&(d>START)&(y|(d>=H))
    return include,y
def fit_hazard(es,names):
    enc=make_encoder(es,names);Z=[];Y=[]
    for e in es:
        q,y=risk_rows(e);d=bin_design(e['F'],enc);Z.append(d[q]);Y.append(y[q].astype(int))
    z=np.concatenate(Z);y=np.concatenate(Y);w=weight_group(Y)
    # Outer leave-climate-out training may have so few events it cannot
    # identify a model. Explicit constant train-only empirical fallback,
    # reported as unqualified, not silently dropping zero-event groups.
    if len(set(y.tolist()))<2:
        rate=(len(y[y==1])+1)/(len(y)+2)
        return dict(encoder=enc,coef=np.zeros(z.shape[-1]).tolist(),intercept=float(np.log(rate/(1-rate))),constant_due_missing_class=True,fit_risk_rows=len(y),fit_positive_interval_rows=int(y.sum()))
    model=LogisticRegression(C=MODEL_C,solver='lbfgs',max_iter=300,tol=1.e-7)
    model.fit(z,y,sample_weight=w)
    return dict(encoder=enc,coef=model.coef_[0].tolist(),intercept=float(model.intercept_[0]),fit_risk_rows=len(y),fit_positive_interval_rows=int(y.sum()),constant_due_missing_class=False,regularization_C=MODEL_C)
def fit_proxy(es,enc):
    z=[];y=[]
    for e in es:
        q=e['target_proxy'];F=bin_design(e['F'],enc,PROXY_BIN_ENDS,PROXY_BIN_STARTS);inc=[]
        for hi,lo in zip(PROXY_BIN_ENDS,PROXY_BIN_STARTS):
            upper=q[:,HORIZONS.index(int(hi))]
            lower=q[:,HORIZONS.index(int(lo))] if lo else 0.
            inc.append(upper-lower)
        Y=np.stack(inc,axis=1)
        m=e['idle'][:,None]&np.isfinite(Y)
        z.append(F[m]);y.append(np.maximum(0.,Y[m]))
    X=np.concatenate(z);Y=np.concatenate(y);w=weight_group(y)
    if not len(Y) or not np.any(Y>0):return None
    model=PoissonRegressor(alpha=DEMAND_ALPHA,max_iter=300,tol=1.e-7)
    model.fit(X,Y,sample_weight=w)
    return dict(encoder=enc,coef=model.coef_.tolist(),intercept=float(model.intercept_),alpha=DEMAND_ALPHA,fit_rows=len(Y),positive_proxy_rows=int((Y>0).sum()),units='normalized equivalent full-open valve-flow hours; not kWh')
def finite(v):return float(v) if math.isfinite(float(v)) else None
def metrics(e,p):
    m=e['idle'];s=e['standby'];out={}
    for j,h in enumerate(H):
        observed=m & ((e['event']&(e['duration']<=h))|(e['duration']>=h))
        y=e['event']&(e['duration']<=h);rows={}
        for name,scope in [('all_idle',observed),('public_empty_offschedule',observed&s)]:
            v=p[scope,j];t=y[scope];n=len(t);pclip=np.clip(v,1.e-9,1.-1.e-9)
            # One forecast per distinct future service start at the requested H-step
            # lead, if the anchor is observable, valid and idle.
            anchors=[i-int(h) for i in e['actual_event_starts'] if i>=h and scope[i-int(h)] and e['event_index'][i-int(h)]==i]
            rows[name]=dict(n=n,events=int(t.sum()),censored=int((m&~observed).sum()) if name=='all_idle' else int((s&~observed).sum()),
                            brier=finite(np.mean((v-t)**2)) if n else None,logloss=finite(-np.mean(t*np.log(pclip)+(~t)*np.log(1.-pclip))) if n else None,
                            mean_prediction=finite(v.mean()) if n else None,observed_rate=finite(t.mean()) if n else None,
                            unique_event_count_at_exact_lead=len(anchors),at_threshold={str(th):dict(false_negative_anchors=int(((v<th)&t).sum()),false_positive_anchors=int(((v>=th)&~t).sum()),missed_distinct_exact_lead_events=int(sum(p[a,j]<th for a in anchors))) for th in THRESHOLDS})
        out[str(h)]=rows
    return dict(id=e['id'],climate=e['climate'],event_starts=len(e['actual_event_starts']),native_recurrence_supported_idle=int((e['native_recurrence_supported']&m).sum()),horizons=out)
def macro(rows):
    ans={}
    for h in H:
        ans[str(h)]={}
        for scope in ('all_idle','public_empty_offschedule'):
            vals=[r['horizons'][str(h)][scope] for r in rows];vals=[v for v in vals if v['n']]
            ans[str(h)][scope]=dict(groups=len(vals),macro_brier=float(np.mean([v['brier'] for v in vals])) if vals else None,macro_logloss=float(np.mean([v['logloss'] for v in vals])) if vals else None,anchors=sum(v['n'] for v in vals),positive=sum(v['events'] for v in vals),distinct_exact_lead_events=sum(v['unique_event_count_at_exact_lead'] for v in vals),threshold_counts={str(th):{k:sum(v['at_threshold'][str(th)][k] for v in vals) for k in ('false_negative_anchors','false_positive_anchors','missed_distinct_exact_lead_events')} for th in THRESHOLDS})
    return ans
def fit_calibration(es,model):
    q=[];y=[]
    for e in es:
        m,Y=risk_rows(e);q.append(logits(e['F'],model)[m,None]);y.append(Y[m].astype(int))
    X=np.concatenate(q);Y=np.concatenate(y);W=weight_group(y)
    if len(set(Y.tolist()))<2:return dict(slope=1.,intercept=0.,warning='calibration missing class; identity')
    m=LogisticRegression(C=CAL_C,solver='lbfgs',max_iter=300,tol=1.e-7).fit(X,Y,sample_weight=W)
    # Nonnegative slope keeps raw rank ordering; negative fit is unsupported.
    slope=float(m.coef_[0,0]);b=float(m.intercept_[0])
    if slope<0.:return dict(slope=0.,intercept=float(np.log((np.average(Y,weights=W)+1e-9)/(1.-np.average(Y,weights=W)+1e-9))),warning='negative calibration slope; constant descriptive forecast')
    return dict(slope=slope,intercept=b,cal_risk_rows=len(Y),cal_positive_interval_rows=int(Y.sum()),C=CAL_C,scope='exploratory calibration only; not independent event validation')
def proxy_metrics(e,m):
    pred=flow_proxy(e['F'],m);rows={}
    for j,h in enumerate(PROXY_BIN_ENDS):
        q=e['target_proxy'][:,HORIZONS.index(int(h))];a=e['idle']&np.isfinite(q);v=pred[a,j];y=q[a]
        rows[str(h)]=dict(n=int(a.sum()),mae=float(np.mean(abs(v-y))) if len(y) else None,mean_proxy_prediction=float(v.mean()) if len(y) else None,mean_observed_proxy=float(y.mean()) if len(y) else None)
    return rows
def check_lock(a):
    assert sha(a.lock)==a.approved_lock_sha
    d=load_json(a.lock);here=Path(__file__).resolve().parent
    for k,h in d['sources'].items():assert sha(here/k)==h,k
    assert tuple(d['fit_ids'])==TRAIN and tuple(d['cal_ids'])==CAL
    return d
def fit_stage(a,lock):
    es=[read_episode(a.data_root,q) for q in lock['pins'] if q['role']=='fit'];assert tuple(e['id'] for e in es)==TRAIN
    # Fixed recipe before any CAL outcomes. All held climate groups retained
    # including no-event scenes. No hyperparameter search/model selection.
    tables={'main':[],'clock_weather':[],'native_like':[]};leave=[];fold_summary=[]
    for climate,ids in FIT_GROUPS:
        train=[e for e in es if e['id'] not in ids];held=[e for e in es if e['id'] in ids];m=fit_hazard(train,FEATURE_NAMES);b=fit_hazard(train,CLOCK_ONLY_NAMES);leave.append(m)
        for e in held:
            tables['main'].append(metrics(e,cdf(e['F'],m)));tables['clock_weather'].append(metrics(e,cdf(e['F'],b)));tables['native_like'].append(metrics(e,e['native_cdf']))
        fold_summary.append(dict(held_climate=climate,held_ids=list(ids),train_ids=[e['id'] for e in train],independent_train_event_starts=sum(len(e['actual_event_starts']) for e in train),held_event_starts=sum(len(e['actual_event_starts']) for e in held)))
        print('held climate',climate,'scored',flush=True)
    model=fit_hazard(es,FEATURE_NAMES);clock=fit_hazard(es,CLOCK_ONLY_NAMES);proxy=fit_proxy(es,model['encoder'])
    art=dict(format=FORMAT,scope='Exploratory factual emitted-policy hazard only, not qualified for tank control',feature_names=list(FEATURE_NAMES),horizons_ticks=list(HORIZONS),reference_notebook_sha256=lock['reference_notebook_sha256'],data_lock_sha256=sha(a.lock),fit_ids=list(TRAIN),model=model,clock_weather_model=clock,leave_climate_models=leave,demand_proxy_model=proxy,precharge_model=None,retention_utility_model=None,auxiliary_abstention_reason='Only one eligible native idle precharge lead; independent event support insufficient, actual useful heat not observed',qualified_for_control=False,transfer_validation_accessed=False,calibration_accessed=False,independent_training_event_starts=sum(len(e['actual_event_starts']) for e in es))
    write_json(a.out/'fit_model_uncalibrated.json',art)
    write_json(a.out/'fit_diagnostics.json',dict(scope='Leave-one-climate-out development diagnostics, no CAL/transfer data read, fixed models; seven independent FIT starts, overlapping anchors',folds=fold_summary,rows=tables,macro={k:macro(v) for k,v in tables.items()},fit_support=[support(e) for e in es]))
    print('FIT model SHA',sha(a.out/'fit_model_uncalibrated.json'),'FIT diagnostics SHA',sha(a.out/'fit_diagnostics.json'))
def cal_stage(a,lock):
    assert sha(a.frozen_fit)==a.approved_fit_sha
    art=load_json(a.frozen_fit);assert art['data_lock_sha256']==sha(a.lock) and not art['calibration_accessed'] and not art['transfer_validation_accessed']
    es=[read_episode(a.data_root,q) for q in lock['pins'] if q['role']=='exploratory_cal'];assert tuple(e['id'] for e in es)==CAL
    c=fit_calibration(es,art['model']);b=fit_calibration(es,art['clock_weather_model'])
    rows={k:[] for k in ('main_uncalibrated','main_calibrated','clock_weather_uncalibrated','clock_weather_calibrated','native_like')}
    proxy=[]
    for e in es:
        for name,m,cal in [('main_uncalibrated',art['model'],None),('main_calibrated',art['model'],c),('clock_weather_uncalibrated',art['clock_weather_model'],None),('clock_weather_calibrated',art['clock_weather_model'],b)]:
            rows[name].append(metrics(e,cdf(e['F'],m,cal)))
        rows['native_like'].append(metrics(e,e['native_cdf']))
        if art['demand_proxy_model']:proxy.append(dict(id=e['id'],horizons=proxy_metrics(e,art['demand_proxy_model'])))
    art.update(calibration=c,clock_calibration=b,calibration_accessed=True,calibration_ids=list(CAL),frozen_fit_sha256=sha(a.frozen_fit),calibration_independent_event_starts=sum(len(e['actual_event_starts']) for e in es))
    write_json(a.out/'model.json',art)
    write_json(a.out/'exploratory_calibration_metrics.json',dict(scope='Calibration cohort in same research: descriptive only, not independent validation or qualification. No transfer access. Calibration is sparse and all independent starts in one climate group.',rows=rows,macro={k:macro(v) for k,v in rows.items()},flow_proxy_metrics=proxy,support=[support(e) for e in es],calibration=c,clock_calibration=b,qualified_for_control=False))
    print('CAL model SHA',sha(a.out/'model.json'),'CAL metrics SHA',sha(a.out/'exploratory_calibration_metrics.json'))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=('fit','exploratory_cal'),required=True);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--lock',type=Path,required=True);p.add_argument('--approved-lock-sha',required=True);p.add_argument('--frozen-fit',type=Path);p.add_argument('--approved-fit-sha');p.add_argument('--out',type=Path,required=True);p.add_argument('--root-approved-stage',action='store_true',required=True);a=p.parse_args()
 d=check_lock(a);assert not a.out.exists();a.out.mkdir()
 if a.stage=='fit':fit_stage(a,d)
 else:assert a.frozen_fit and a.approved_fit_sha;cal_stage(a,d)
