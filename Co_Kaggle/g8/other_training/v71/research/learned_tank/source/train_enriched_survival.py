"""Fixed supplemental FIT-only V71 native-request forecasting experiment.
Compare low-dimensional ridge logistic and small histogram GBT in held
building/weather-strip folds, choose on FIT-only standby hazard Brier.
Fresh CAL and independent manifests/labels intentionally no loader here.
"""
from pathlib import Path
import argparse,hashlib,json,math
import numpy as np
from sklearn.linear_model import LogisticRegression,PoissonRegressor
from sklearn.ensemble import HistGradientBoostingClassifier
from tank_enriched_dataset import IDS,dataset_case,support_summary
from tank_enriched_survival import FORMAT,MAIN_FEATURES,CLOCK_ONLY_NAMES,ENRICHED_FEATURE_NAMES,H,START,DEMAND_ENDS,DEMAND_STARTS,bin_design,cdf,demand_curve,tree_value
from tank_dataset import sha,load_json,write_json
from train_tank_survival import risk_rows,metrics,macro,weight_group
BLOCKED_FOLDS=(('tank-fit01','tank-fit04','tank-fit07','tank-fit10'),('tank-fit02','tank-fit05','tank-fit08','tank-fit11'),('tank-fit03','tank-fit06','tank-fit09'))
CI=('fairbanks','phoenix','singapore')
HAZARD_C=.025
DEMAND_ALPHA=.5
TREE_PARAMS=dict(max_iter=50,max_leaf_nodes=7,learning_rate=.05,l2_regularization=1.,max_bins=63,min_samples_leaf=65,early_stopping=False,random_state=20261224)
# Research support thresholds fixed before model fitting; not controller
# constants or a claim of statistical independence.
PRIMARY_SUPPORT=dict(separated_30min_starts_min=30,groups_with_starts_min=4,distinct_climates_with_starts_min=2)
PRECHARGE_DIAGNOSTIC_SUPPORT=dict(distinct_rises_min=10,distinct_groups_min=3)
RETENTION_REQUIRED=dict(useful_complete_spells_min=8,useful_groups_min=3,total_eligible_spells_min=20)
def encoder(es,names,mask='idle'):
    ids=[ENRICHED_FEATURE_NAMES.index(k) for k in names];x=np.concatenate([e['F'][e[mask]][:,ids] for e in es],axis=0);med=[];scale=[]
    for j in range(len(ids)):
        v=x[:,j];v=v[np.isfinite(v)];m=float(np.median(v)) if len(v) else 0.;s=float(np.std(v)) if len(v) else 1.;med.append(m);scale.append(s if s>1.e-6 else 1.)
    return dict(feature_names=list(names),indices=ids,median=med,scale=scale)
def export_tree(pred):
    z=pred.nodes
    assert not np.any(z['is_categorical'])
    return {k:z[k].tolist() for k in ('feature_idx','value','left','right','is_leaf','missing_go_to_left')}|{'threshold':z['num_threshold'].tolist()}
def hazard_fit(es,names,kind):
    enc=encoder(es,names);Z=[];Y=[]
    for e in es:
        q,y=risk_rows(e);F=bin_design(e['F'],enc);Z.append(F[q]);Y.append(y[q].astype(int))
    z=np.concatenate(Z);y=np.concatenate(Y);w=weight_group(Y)
    r=dict(encoder=enc,risk_rows=len(y),positive_risk_rows=int(y.sum()),trained_on_groups=[e['id'] for e in es])
    if len(set(y.tolist()))<2:
        rate=(int(y.sum())+1)/(len(y)+2);return dict(**r,kind='logistic',coef=np.zeros(z.shape[-1]).tolist(),intercept=float(np.log(rate/(1-rate))),constant_due_missing_class=True)
    if kind=='logistic':
        m=LogisticRegression(C=HAZARD_C,solver='lbfgs',max_iter=1000,tol=1.e-6).fit(z,y,sample_weight=w)
        return dict(**r,kind='logistic',coef=m.coef_[0].tolist(),intercept=float(m.intercept_[0]),iterations=int(m.n_iter_[0]),iteration_limit_reached=bool(m.n_iter_[0]>=1000),constant_due_missing_class=False,C=HAZARD_C)
    m=HistGradientBoostingClassifier(**TREE_PARAMS).fit(z,y,sample_weight=w)
    out=dict(**r,kind='small_hist_gradient_boost',trees=[export_tree(x[0]) for x in m._predictors],intercept=float(m._baseline_prediction[0,0]),params=TREE_PARAMS,constant_due_missing_class=False)
    # Exact exported pure NumPy inference parity (no deployment sklearn).
    sample=z[np.linspace(0,len(z)-1,min(2048,len(z))).astype(int)];raw=np.full(len(sample),out['intercept'])
    for tree in out['trees']:raw+=tree_value(sample,tree)
    err=float(np.max(abs(raw-m.decision_function(sample))))
    assert err<1.e-9,err
    out['fit_sample_export_logit_max_abs_error']=err;return out
def demand_fit(es,m,field,units):
    enc=m['encoder'];rows=[];ys=[]
    for e in es:
        q=e[field];F=bin_design(e['F'],enc,DEMAND_ENDS,DEMAND_STARTS);inc=[]
        for hi,lo in zip(DEMAND_ENDS,DEMAND_STARTS):
            upper=q[:,list(H).index(int(hi))]
            lower=q[:,list(H).index(int(lo))] if lo else 0.
            inc.append(upper-lower)
        Y=np.stack(inc,axis=1);keep=e['idle'][:,None]&np.isfinite(Y)
        rows.append(F[keep]);ys.append(np.maximum(0.,Y[keep]))
    X=np.concatenate(rows);y=np.concatenate(ys);w=weight_group(ys)
    if not len(y) or not np.any(y>0):return None
    d=PoissonRegressor(alpha=DEMAND_ALPHA,max_iter=400,tol=1.e-6).fit(X,y,sample_weight=w)
    return dict(encoder=enc,coef=d.coef_.tolist(),intercept=float(d.intercept_),alpha=DEMAND_ALPHA,iterations=int(d.n_iter_),rows=len(y),positive_rows=int((y>0).sum()),units=units)
def demand_metrics(e,m,field,train):
    P=demand_curve(e['F'],m);out={}
    for j,h in enumerate(DEMAND_ENDS):
        a=e[field][:,list(H).index(int(h))];keep=e['idle']&np.isfinite(a);y=a[keep];p=P[keep,j]
        mean_train=[]
        for z in train:
            zz=z[field][:,list(H).index(int(h))];m0=z['idle']&np.isfinite(zz)
            if np.any(m0):mean_train.append(float(zz[m0].mean()))
        prior=float(np.mean(mean_train)) if mean_train else 0.
        out[str(h)]=dict(scored=int(keep.sum()),mae_model=float(np.mean(abs(p-y))) if len(y) else None,mae_zero=float(np.mean(abs(y))) if len(y) else None,mae_pooled_group_train_mean=float(np.mean(abs(prior-y))) if len(y) else None,mean_model=float(p.mean()) if len(y) else None,mean_observed=float(y.mean()) if len(y) else None)
    return out
def score(r):
    # Equal trajectory then equal horizon, specifically public empty/off-schedule
    # (storage-relevant) with all-idle metrics kept separately.
    m=macro(r);v=[m[str(h)]['public_empty_offschedule']['macro_brier'] for h in H]
    return float(np.mean([x for x in v if x is not None]))
def compare_gate(blocked,outer,chosen):
    # Qualification gate for whether to even request fresh calibration:
    # strict Brier improvement vs both simple baselines on known-climate
    # grouped FIT and leave-climate-held FIT, plus no additional failures of
    # exact-lead events at a prespecified weak .10 early risk threshold.
    def early_misses(rows):
        v=macro(rows)
        return sum(v[str(h)]['all_idle']['threshold_counts']['0.1']['missed_distinct_exact_lead_events'] for h in (1,3,6))
    b=dict(selected=score(blocked[chosen]),clock_weather=score(blocked['clock_weather']),native_like=score(blocked['native_like']))
    c=dict(selected=score(outer['selected']),clock_weather=score(outer['clock_weather']),native_like=score(outer['native_like']))
    bm=dict(selected=early_misses(blocked[chosen]),clock_weather=early_misses(blocked['clock_weather']),native_like=early_misses(blocked['native_like']))
    cm=dict(selected=early_misses(outer['selected']),clock_weather=early_misses(outer['clock_weather']),native_like=early_misses(outer['native_like']))
    passes=(b['selected']<min(b['clock_weather'],b['native_like']) and c['selected']<min(c['clock_weather'],c['native_like']) and bm['selected']<=min(bm['clock_weather'],bm['native_like']) and cm['selected']<=min(cm['clock_weather'],cm['native_like']))
    return dict(blocked_standby_macro_mean_brier=b,leave_climate_standby_macro_mean_brier=c,blocked_early_exact_lead_misses=bm,leave_climate_early_exact_lead_misses=cm,predictor_FIT_gate=bool(passes))

def precharge_episode(e):
    m=e['precharge_mask'];p=dict(e)
    p.update(idle=m,standby=e['standby']&m,duration=e['precharge_duration'],event=e['precharge_event'],event_index=e['precharge_event_index'])
    p['actual_event_starts']=np.asarray(sorted(set(p['event_index'][m&p['event']].tolist())),int)
    return p
def run(a,lock,support):
    es=[dataset_case(a.data_root,lock,q,include_aux=False) for q in IDS]
    assert tuple(e['id'] for e in es)==IDS and set(k['climate'] for k in es)==set(CI)
    # FIT metadata-defined support, not inferred number of independent people.
    t=support['totals'];p=support['precharge_summary']
    primary_ok=t['native_30min_separated_starts']>=PRIMARY_SUPPORT['separated_30min_starts_min'] and sum(x['native_30min_separated_starts']>0 for x in support['case_support'])>=PRIMARY_SUPPORT['groups_with_starts_min'] and len({x['climate'] for x in support['case_support'] if x['native_30min_separated_starts']>0})>=PRIMARY_SUPPORT['distinct_climates_with_starts_min']
    pre_diag=p['distinct_future_target_rises']>=PRECHARGE_DIAGNOSTIC_SUPPORT['distinct_rises_min'] and p['groups_with_rises']>=PRECHARGE_DIAGNOSTIC_SUPPORT['distinct_groups_min']
    # Scalar reuse has zero useful completed spells; do NOT fit an optimizer
    # utility or gap-risk model from censored negatives and declare safe.
    aux=support['auxiliary_by_delta']['0.025']
    retention_support=aux['distinct_spells']>=RETENTION_REQUIRED['total_eligible_spells_min'] and aux['useful_completed_spells']>=RETENTION_REQUIRED['useful_complete_spells_min'] and aux['groups_with_useful']>=RETENTION_REQUIRED['useful_groups_min']
    assert not retention_support,'new support requires separate reviewed retention model protocol'
    tables={k:[] for k in ('main_logistic','main_tree','clock_weather','native_like')}
    cv=[]
    for fold in BLOCKED_FOLDS:
        tr=[e for e in es if e['id'] not in fold];te=[e for e in es if e['id'] in fold]
        models={'main_logistic':hazard_fit(tr,MAIN_FEATURES,'logistic'),'main_tree':hazard_fit(tr,MAIN_FEATURES,'tree'),'clock_weather':hazard_fit(tr,CLOCK_ONLY_NAMES,'logistic')}
        for e in te:
            for k,m in models.items():tables[k].append(metrics(e,cdf(e['F'],m)))
            tables['native_like'].append(metrics(e,e['native_cdf']))
        cv.append(dict(held_ids=list(fold),fit_ids=[e['id'] for e in tr],models=models));print('blocked FIT fold',','.join(fold),'complete',flush=True)
    chosen=min(('main_logistic','main_tree'),key=lambda k:(score(tables[k]),k!='main_logistic'))
    kind='tree' if chosen=='main_tree' else 'logistic'
    outer={k:[] for k in ('selected','clock_weather','native_like')};leave=[];dem_rows=[];pre_rows=[]
    for climate in CI:
        tr=[e for e in es if e['climate']!=climate];te=[e for e in es if e['climate']==climate]
        m=hazard_fit(tr,MAIN_FEATURES,kind);b=hazard_fit(tr,CLOCK_ONLY_NAMES,'logistic');leave.append(m)
        heat=demand_fit(tr,m,'delivered_positive_heat_target','actual positive delivered reheat coil kWh (under factual e119 actions)')
        flow=demand_fit(tr,m,'target_proxy','normalized fully-open valve-flow hours')
        pre=hazard_fit([precharge_episode(e) for e in tr],MAIN_FEATURES,'logistic') if pre_diag else None
        for e in te:
            outer['selected'].append(metrics(e,cdf(e['F'],m)));outer['clock_weather'].append(metrics(e,cdf(e['F'],b)));outer['native_like'].append(metrics(e,e['native_cdf']))
            dem_rows.append(dict(id=e['id'],climate=e['climate'],delivered_heat=demand_metrics(e,heat,'delivered_positive_heat_target',tr) if heat else None,requested_flow=demand_metrics(e,flow,'target_proxy',tr) if flow else None))
            if pre:
                q=precharge_episode(e);pre_rows.append(metrics(q,cdf(q['F'],pre)))
        print('held climate',climate,'complete',flush=True)
    gate=compare_gate(tables,outer,chosen)
    final=hazard_fit(es,MAIN_FEATURES,kind);clock=hazard_fit(es,CLOCK_ONLY_NAMES,'logistic')
    hm=demand_fit(es,final,'delivered_positive_heat_target','factual e119 actual positive delivered room coil reheat kWh')
    fm=demand_fit(es,final,'target_proxy','factual selected native normalized fully-open valve-flow hours')
    pm=hazard_fit([precharge_episode(e) for e in es],MAIN_FEATURES,'logistic') if pre_diag else None
    art=dict(format=FORMAT,scope='Supplemental factual V71 native request and physical heat forecast, uncalibrated FIT only; no control qualification. Requests depend on e119 planner.',reference_notebook_sha256=lock['reference_notebook_sha256'],data_lock_sha256=sha(a.fit_lock),feature_names=list(ENRICHED_FEATURE_NAMES),horizons_ticks=list(map(int,H)),fit_ids=list(IDS),selected_family=chosen,selected_model=final,clock_model=clock,leave_climate_models=leave,delivered_heat_model=hm,requested_flow_model=fm,precharge_diagnostic_model=pm,retention_utility_model=None,active_gap_risk_model=None,
             primary_support_gate=primary_ok,predictor_FIT_gate=gate,precharge_diag_support_gate=pre_diag,retention_support_gate=retention_support,qualified_for_control=False,calibration_accessed=False,independent_accessed=False,
             fit_selection_rule='Fixed blocked building/weather groups; min equal-trajectory mean public empty/off-schedule Brier over all nine horizons; exact tie prefer logistic, no CAL. Leave-one-climate held diagnostics separate.',
             support_gate_protocol=dict(primary=PRIMARY_SUPPORT,precharge_diagnostic=PRECHARGE_DIAGNOSTIC_SUPPORT,retention=RETENTION_REQUIRED))
    write_json(a.out/'fit_model_uncalibrated.json',art)
    write_json(a.out/'fit_diagnostics.json',dict(scope='FIT only group-held diagnostics; native request events, overlapping anchors, and actual delivered coil heat distinguish. No independent CAL acceptance, no optimizer expansion.',blocked_fold_table={k:dict(rows=v,macro=macro(v),selection_score=score(v)) for k,v in tables.items()},blocked_folds=cv,selected_family=chosen,leave_climate_rows=outer,leave_climate_macro={k:macro(v) for k,v in outer.items()},demand_metric_rows=dem_rows,precharge_diagnostic_rows=pre_rows,precharge_diagnostic_macro=macro(pre_rows) if pre_rows else None,training_support=support['totals'],precharge_support=support['precharge_summary'],retention_support=support['auxiliary_by_delta'],predictor_FIT_gate=gate))
    print('FIT model SHA',sha(a.out/'fit_model_uncalibrated.json'),'FIT diagnostics SHA',sha(a.out/'fit_diagnostics.json'),'selected',chosen,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,required=True);p.add_argument('--collection-lock',type=Path,required=True);p.add_argument('--support',type=Path,required=True);p.add_argument('--fit-lock',type=Path,required=True);p.add_argument('--approved-fit-lock-sha',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--root-approved-fit',action='store_true',required=True);a=p.parse_args()
 assert sha(a.fit_lock)==a.approved_fit_lock_sha
 lock=load_json(a.collection_lock);support=load_json(a.support);f=load_json(a.fit_lock)
 assert sha(a.collection_lock)==f['collection_lock_sha256'] and sha(a.support)==f['fit_label_support_sha256'] and tuple(f['fit_ids'])==IDS
 assert set(f['data_pins'])==set(IDS)
 for ident in IDS:
    d=a.data_root/'episodes'/ident;pin=f['data_pins'][ident]
    assert sha(d/'receipt.json')==pin['receipt_sha256'] and sha(d/'data.npz')==pin['data_sha256'],ident
 here=Path(__file__).resolve().parent
 for k,h in f['sources'].items():assert sha(here/k)==h,k
 assert not a.out.exists();a.out.mkdir();run(a,lock,support)
