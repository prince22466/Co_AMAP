"""Preregistered nine-FIT observational model; no simulator/controller modification."""
from pathlib import Path
import math
import hashlib
import json
import argparse
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
PROTO='40c634eb88c3a00a587bc0d30121bb8af75548a030cea32d118062e866f7d8a4'
PARENT='6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456'
V72_MODEL='22c4b3e989f5c241383fc8adc2d956dbd6c487bc50e29d707c64f649dd082938'
FIT_IDS=tuple(f'tr-count{i:02}' for i in range(1,10))
HORIZONS=np.asarray([30.,60.,90.,120.,150.,180.,240.,300.,360.,420.])
BASIC=('current_relative','outside_relative','comfort_width','cold_deficit','hot_excess',
       'sin_hour','cos_hour','weekday_sin','weekday_cos','offset_min')
THERMAL=('delta_measured_K','gain_K_per_kW','thermal_memory','prediction_sigma_K',
         'slab_gap_K','ua_env','slab_coupling','innovation_centered_kW','stable',
         'area_cells','wall_exposure','ahu_area_fraction','response_last_power_kW',
         'observed_intercept_kW','observed_conductance_kW_per_K','observed_net_kW',
         'pending_intercept_kW','pending_conductance_kW_per_K','pending_net_kW',
         'previous1_damper_cmd','previous1_valve_cmd','previous1_ahu_run',
         'previous1_ahu_sat_cmd','previous1_ahu_pressure_cmd','previous1_ahu_recirc_cmd',
         'previous1_water_run','previous1_water_temp_cmd','previous1_water_pressure_cmd')
PHYSICS=BASIC+THERMAL+('native_current_relative','native_idle_relative','thermal_tank_K',
                      'measured_15min_slope','measured_60min_slope',
                      'outdoor_60min_delta','native_clock_until_comfort',
                      'local_recovery_rate_proxy')
HISTORY=PHYSICS+('past_prob_occupied_90_180','past_expected_count_90_180',
                 'past_expected_count_sd','past_mean_variance','past_matching_days')
MODELS={'prior':(), 'calendar_current':BASIC,'physics':PHYSICS,'physics_history':HISTORY}

def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
    return h.hexdigest()
def load(p):return json.loads(Path(p).read_text())
def store(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')

def contiguous(t,a,b):
    return 0<=a<=b<len(t) and (b==a or bool(np.all(np.diff(t[a:b+1])==np.timedelta64(5,'m'))))

def classify_opening(clock,agg,a):
    """First distinct actual aggregate opening within 6h and same local day."""
    max_end=a+72
    for t in range(a+1,min(len(clock),max_end+1)):
        if not contiguous(clock,t-1,t):
            return 'incomplete',None,None
        if clock[t].astype('datetime64[D]')!=clock[a].astype('datetime64[D]'):
            return 'incomplete',None,None
        if t>=12 and agg[t]>0 and np.all(agg[t-12:t]==0):
            end=t+11
            if end>=len(clock) or not contiguous(clock,a,end):
                return 'incomplete',None,None
            return 'opening',t,end
    if max_end<len(clock) and contiguous(clock,a,max_end):
        return 'no_arrival',None,None
    return 'incomplete',None,None

def eta_completion(in_band,valid,occupied,anchor,opening,end):
    """Label retrospective sustained readiness only; missing outcomes unknown."""
    if not np.all(valid[anchor:end+1]):
        return None,None
    violation=np.flatnonzero(occupied[opening:end+1] & ~in_band[opening:end+1])
    earliest=opening+int(violation[-1])+1 if len(violation) else anchor
    for t in range(earliest+2,end+1):
        if np.all(in_band[t-2:t+1]):
            return float(5*(t-anchor)),float(5*(end-anchor))
    return None,float(5*(end-anchor))

def historical_cache(clock,p,supported,expected,a,room):
    """At anchor, summarize posterior estimates at same past clock +90–180min.
    Every referenced slot belongs to a completed local day strictly before a.
    This is new causal history engineering, not canonical V72 future output.
    """
    day=clock.astype('datetime64[D]'); cur_day=day[a]
    minute=(clock.astype('datetime64[m]')-day.astype('datetime64[m]')).astype(int)
    # Monday=0: Unix epoch 1970-01-01 was Thursday.
    weekday=(day.astype(int)+3)%7
    is_weekend=weekday[a]>=5
    estimates=[]
    for d in np.unique(day[:a])[::-1]:
        if d>=cur_day:continue
        ix=np.flatnonzero(day==d)
        if len(ix)!=288:continue
        if bool(weekday[ix[0]]>=5)!=bool(is_weekend):continue
        if not contiguous(clock,int(ix[0]),int(ix[-1])):continue
        ix=ix[(minute[ix]>=minute[a]+90)&(minute[ix]<=minute[a]+180)]
        if len(ix)!=19 or np.any(ix>=a) or not np.all(supported[ix,room]):continue
        pr=p[ix,room,:]
        ex=expected[ix,room]
        if (not np.isfinite(pr).all() or not np.isfinite(ex).all() or np.any(pr<0.)
                or not np.allclose(pr.sum(axis=1),1.,atol=1e-6,rtol=0.)):continue
        vals=np.arange(pr.shape[1],dtype=float)
        var=np.maximum(0.,pr@(vals*vals)-ex*ex)
        estimates.append((float(np.mean(1.-pr[:,0])),float(np.mean(ex)),float(np.mean(var))))
        if len(estimates)==10:break
    if not estimates:return (np.nan,np.nan,np.nan,np.nan,0.)
    A=np.asarray(estimates)
    return float(A[:,0].mean()),float(A[:,1].mean()),float(A[:,1].std()),float(A[:,2].mean()),float(len(A))

def features(X,G,ix,jx,m_valid,g_valid,clock,a,r,offset,p,supported,expected):
    def room(t,name):
        if t<0 or t>a or not m_valid[t,r,ix[name]]:return np.nan
        return float(X[t,r,ix[name]])
    def globalv(t,name):
        if t<0 or t>a or not g_valid[t,jx[name]]:return np.nan
        return float(G[t,jx[name]])
    lo,hi=globalv(a,'comfort_low_K'),globalv(a,'comfort_high_K')
    temp,outside=room(a,'measured_K'),room(a,'outdoor_K')
    if not all(map(math.isfinite,(lo,hi,temp,outside))) or hi<=lo:return None
    d=(clock[a].astype('datetime64[D]').astype(int)+3)%7
    hour=float((clock[a].astype('datetime64[m]')-clock[a].astype('datetime64[D]').astype('datetime64[m]')).astype(int))/60.
    middle=.5*(lo+hi); half=.5*(hi-lo)
    edge=lambda v:max(0.,v)
    B=[(temp-middle)/half,(outside-middle)/half,hi-lo,edge(lo-temp),edge(temp-hi),
       math.sin(hour*math.tau/24.),math.cos(hour*math.tau/24.),
       math.sin(float(d)*math.tau/7.),math.cos(float(d)*math.tau/7.),float(offset)]
    B.extend(room(a,name) for name in THERMAL)
    idle=room(a,'idle_pred_K')
    gain=room(a,'gain_K_per_kW')
    prev3=room(a-3,'measured_K') if contiguous(clock,a-3,a) else np.nan
    prev12=room(a-12,'measured_K') if contiguous(clock,a-12,a) else np.nan
    prevout=room(a-12,'outdoor_K') if contiguous(clock,a-12,a) else np.nan
    # Simple native-response-based recoverability feature, not exact V71
    # dispatch ETA (full candidate/steps_needed state not archived).
    # Observed idle drift toward true band, with learned gain as capacity proxy.
    direction=1. if temp<lo else (-1. if temp>hi else 0.)
    drift=(idle-temp)*direction
    positive_gain=max(gain,0.) if math.isfinite(gain) else np.nan
    proxy=5.*max(lo-temp,temp-hi,0.)/max(.05,drift+.25*positive_gain) if math.isfinite(drift+positive_gain) else np.nan
    B.extend(((room(a,'current_pred_K')-middle)/half,(idle-middle)/half,
              globalv(a,'measured_tank_K'),(temp-prev3)/15.,(temp-prev12)/60.,
              outside-prevout,globalv(a,'hours_until_next_occupancy'),proxy))
    B.extend(historical_cache(clock,p,supported,expected,a,r))
    require(len(B)==len(HISTORY),'feature shape')
    return np.asarray(B,dtype=float)

def collect(index,cache_dir):
    records=load(index)['records'];by_id={z['scenario']['id']:z for z in records}
    require(len(records)==9 and set(by_id)==set(FIT_IDS),'requires exact FIT-only index')
    all_rows=[];source_pins={}
    for case in FIT_IDS:
        reg=by_id[case];meta=reg['scenario']
        require(meta['split']=='train' and meta['steps']==6048 and reg['notebook_sha256']==PARENT,'wrong role/parent')
        npz=index.parent/reg['relative_npz'];cp=cache_dir/f'{case}.npz';side=load(cache_dir/f'{case}.json')
        require(sha(npz)==reg['data_sha256']==side['data_sha256'],'source hash differs')
        require(sha(cp)==side['cache_sha256'] and side['model_sha256']==V72_MODEL,'cache hash differs')
        with np.load(npz,allow_pickle=False) as f,np.load(cp,allow_pickle=False) as c:
            X=f['X'];G=f['global_X'];clock=f['decision_time'].astype('datetime64[m]');m_valid=f['X_valid'];g_valid=f['global_valid']
            ix={k:i for i,k in enumerate(f['feature_names'])};jx={k:i for i,k in enumerate(f['global_feature_names'])}
            require(len(clock)==6048 and len(c['decision_time'])==6048 and np.array_equal(c['decision_time'],f['decision_time']) and
                    np.array_equal(c['room_names'],f['room_names']) and str(c['source_data_sha'])==reg['data_sha256'] and
                    str(c['model_sha'])==V72_MODEL,'cache alignment differs')
            occ=f['count_now'];agg=occ.sum(axis=1);head=G[:,jx['headcount_gateway']]
            require(np.array_equal(occ[2:],f['count_action'][:-2]) and np.isfinite(occ).all() and
                    np.all(occ>=0.) and np.all(occ==np.rint(occ)) and np.array_equal(agg,head),'actual label timing or gateway total differs')
            require(np.array_equal(c['head'],head),'cache causal aggregate differs')
            p=c['p'];supported=c['supported'];expected=c['expected_count']
            lo=G[:,jx['comfort_low_K']];hi=G[:,jx['comfort_high_K']];temp=X[:,:,ix['measured_K']]
            valid=m_valid[:,:,ix['measured_K']] & np.isfinite(temp) & np.isfinite(lo[:,None]) & np.isfinite(hi[:,None]) & (lo[:,None]<hi[:,None])
            in_band=valid & (temp>=lo[:,None]) & (temp<=hi[:,None])
            sched=f['raw_schedule'];soon=(sched[:,0]==0.) & (sched[:,1]==1.)
            rise=np.flatnonzero(soon & ~np.r_[False,soon[:-1]])
            prior_days=set()
            for base in rise:
                day=clock[base].astype('datetime64[D]')
                if (base==0 or not contiguous(clock,base-1,base) or day in prior_days):continue
                prior_days.add(day)
                if head[base]!=0.:continue
                for off in (0,30,60):
                    a=int(base+off//5)
                    if (a>=len(clock) or not contiguous(clock,base,a) or
                            not (sched[a,0]==1. or sched[a,1]==1.) or head[a]!=0.):continue
                    status,start,end=classify_opening(clock,agg,a)
                    for r in range(temp.shape[1]):
                        design=features(X,G,ix,jx,m_valid,g_valid,clock,a,r,off,p,supported,expected)
                        if design is None:continue
                        app=None; risk=None; eta=None; censor=None
                        if status=='no_arrival':app=0
                        elif status=='opening':
                            occupied=occ[:,r]>0.
                            app=int(np.any(occupied[start:end+1]))
                            if not app:risk=None
                            elif np.all(valid[start:end+1,r] | ~occupied[start:end+1]):
                                risk=int(np.any(occupied[start:end+1] & ~in_band[start:end+1,r]))
                                eta,censor=eta_completion(in_band[:,r],valid[:,r],occupied,a,start,end)
                        all_rows.append(dict(case=case,climate=meta['climate_group'],base=int(base),anchor=a,
                                             offset=off,room=r,features=design,status=status,app=app,risk=risk,
                                             eta=eta,censor=censor))
        source_pins[case]={'capture_sha256':reg['data_sha256'],'cache_sha256':side['cache_sha256'],
                           'source_model_sha256':V72_MODEL,'climate':meta['climate_group'],
                           'geometry_hash':meta['geometry_hash'],'weather_group':meta['weather_group']}
    return all_rows,source_pins

def fit(X,y,Z,label,variant,cols):
    require(len(y)>0,'no training label support')
    p=float((np.sum(y)+.5)/(len(y)+1.))
    if variant=='prior' or np.min(y)==np.max(y):
        return np.full(len(Z),p),dict(kind='constant_smoothed',p=p,n=len(y),positive=int(np.sum(y)))
    im=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
    XX=im.fit_transform(X);ZZ=im.transform(Z)
    st=StandardScaler().fit(XX);XX=st.transform(XX)
    lr=LogisticRegression(C=.25,max_iter=1000,solver='lbfgs').fit(XX,y)
    require(int(lr.n_iter_[0])<1000,'nonconverged prereg logistic')
    return lr.predict_proba(st.transform(ZZ))[:,1],dict(kind='ridge_logistic',label=label,
        features=list(cols),n=len(y),positive=int(np.sum(y)),imputation_medians=im.statistics_.tolist(),
        missing_indices=im.indicator_.features_.tolist(),scaled_mean=st.mean_.tolist(),
        scaled_scale=st.scale_.tolist(),coefficients=lr.coef_[0].tolist(),intercept=float(lr.intercept_[0]))

def forecast(rows):
    a=np.asarray([np.nan if r['app'] is None else r['app'] for r in rows])
    risk=np.asarray([np.nan if r['risk'] is None else r['risk'] for r in rows])
    eta=np.asarray([np.nan if r['eta'] is None else r['eta'] for r in rows])
    censor=np.asarray([np.nan if r['censor'] is None else r['censor'] for r in rows])
    X=np.stack([r['features'] for r in rows]);group=np.asarray([r['climate'] for r in rows])
    require(len(set(group))==3,'expected climate groups')
    pred={};weights={}
    for variant,cols in MODELS.items():
        P=np.full((len(rows),3+len(HORIZONS)),np.nan);weights[variant]={}
        D=X[:,[HISTORY.index(k) for k in cols]]
        for g in sorted(set(group)):
            it=group!=g;iv=group==g
            require(not (set(np.asarray([r['case'] for r in rows])[it]) & set(np.asarray([r['case'] for r in rows])[iv])),'building split leakage')
            def F(y,mask,label):
                yhat,w=fit(D[it&mask],y[it&mask],D[iv],label,variant,cols)
                weights[variant][g][label]=w
                return yhat
            weights[variant][g]={}
            P[iv,0]=F(a,np.isfinite(a),'applicability')
            P[iv,1]=F(risk,np.isfinite(risk),'risk_given_applicable')
            P[iv,2]=P[iv,0]*P[iv,1]
            for j,h in enumerate(HORIZONS):
                known=np.isfinite(eta) | (np.isfinite(censor)&(censor>=h))
                y=(np.isfinite(eta)&(eta<=h)).astype(float)
                P[iv,3+j]=F(y,known,f'eta_by_{int(h)}min')
            P[iv,3:]=np.maximum.accumulate(P[iv,3:],axis=1)
        require(np.isfinite(P).all(),'OOF prediction missing')
        pred[variant]=P
    return pred,weights

def metrics(y,p):
    ok=np.isfinite(y)
    if not np.any(ok):return {'n':0}
    y=y[ok];p=p[ok];q=np.clip(p,1e-12,1.-1e-12)
    return dict(n=int(len(y)),positive=int(np.sum(y)),brier=float(np.mean((p-y)**2)),
                mae=float(np.mean(np.abs(p-y))),log_loss=float(np.mean(-(y*np.log(q)+(1.-y)*np.log(1.-q)))),
                auc=float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,
                mean_prediction=float(np.mean(p)),event_rate=float(np.mean(y)))

def report(rows,pred,pins):
    a=np.asarray([np.nan if r['app'] is None else r['app'] for r in rows]);risk=np.asarray([np.nan if r['risk'] is None else r['risk'] for r in rows]);joint=np.where(a==0.,0.,risk)
    eta=np.asarray([np.nan if r['eta'] is None else r['eta'] for r in rows]);censor=np.asarray([np.nan if r['censor'] is None else r['censor'] for r in rows])
    cases=np.asarray([r['case'] for r in rows]);climates=np.asarray([r['climate'] for r in rows]);offset=np.asarray([r['offset'] for r in rows])
    R={'source_pins':pins,'groups':{}}
    groups={'ALL':np.ones(len(rows),bool),**{c:cases==c for c in sorted(set(cases))},**{g:climates==g for g in sorted(set(climates))}}
    for name,I in groups.items():
        ri=[r for r,z in zip(rows,I) if z]
        z=dict(n_rows=int(I.sum()),distinct_morning_anchors=len({(r['case'],r['base']) for r in ri}),
          opening_anchor_count=len({(r['case'],r['anchor']) for r in ri if r['status']=='opening'}),
          no_arrival_anchor_count=len({(r['case'],r['anchor']) for r in ri if r['status']=='no_arrival'}),
          incomplete_anchor_count=len({(r['case'],r['anchor']) for r in ri if r['status']=='incomplete'}),
          applicable_rows=int(np.sum(a[I]==1.)),right_censored_eta_rows=int(np.sum(np.isfinite(censor[I]) & ~np.isfinite(eta[I]))),
          observed_eta_rows=int(np.sum(np.isfinite(eta[I]))),
          applicability_known_rows=int(np.sum(np.isfinite(a[I]))),risk_known_rows=int(np.sum(np.isfinite(risk[I]))),
          optional_history_supported_rows=int(sum(r['features'][-1]>0 for r in ri)),models={})
        for v,P in pred.items():
            Q=P[I]
            s={'applicability':metrics(a[I],Q[:,0]),'conditional_risk':metrics(risk[I],Q[:,1]),'joint_risk':metrics(joint[I],Q[:,2])}
            horizon=[];b=[];count=0
            for j,h in enumerate(HORIZONS):
                known=np.isfinite(eta[I]) | (np.isfinite(censor[I])&(censor[I]>=h))
                y=(np.isfinite(eta[I])&(eta[I]<=h)).astype(float)
                m=metrics(np.where(known,y,np.nan),Q[:,3+j]);horizon.append(dict(horizon_min=int(h),**m))
                if m['n']:b.append(m['brier']*m['n']);count+=m['n']
            s['eta_horizon_brier']=float(sum(b)/count) if count else None;s['eta_horizons']=horizon
            median=np.full(len(Q),HORIZONS[-1])
            for j in range(len(HORIZONS)-1,-1,-1):median[Q[:,3+j]>=.5]=HORIZONS[j]
            ok=np.isfinite(eta[I]);error=median[ok]-eta[I][ok]
            s['observed_eta']={'n':int(len(error)), 'mae_min':float(np.mean(np.abs(error))) if len(error) else None,
                'p90_absolute_error_min':float(np.quantile(np.abs(error),.9)) if len(error) else None,
                'predictions_late_over_60min':int(np.sum(error>60.)), 'predictions_early_over_60min':int(np.sum(error<-60.)),
                'fraction_median_not_reached_by_420min':float(np.mean(Q[:,-1]<.5))}
            z['models'][v]=s
        R['groups'][name]=z
    return R

def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('index',type=Path);q.add_argument('cache',type=Path);a=q.parse_args()
    require(sha(HERE/'protocol.json')==PROTO,'protocol changed')
    rows,pins=collect(a.index,a.cache)
    pred,weights=forecast(rows)
    result=report(rows,pred,pins)
    result.update(protocol_sha256=PROTO,source_sha256=sha(__file__),sklearn_version=__import__('sklearn').__version__,
                  scope='Exploratory whole-climate OOF known FIT observational prediction only, no action-value/controller/score/independent generalization claim')
    store(HERE/'oof_metrics.json',result)
    store(HERE/'oof_model_checkpoints.json',weights)
    print(json.dumps({k:{'n':v['n_rows'],'models':{m:{'brier_joint':s['joint_risk'].get('brier'),
                'brier_eta':s['eta_horizon_brier'],'eta_mae':s['observed_eta']['mae_min']} for m,s in v['models'].items()}}
                      for k,v in result['groups'].items() if k=='ALL' or k in ('fairbanks','phoenix','singapore')},indent=2))

if __name__=='__main__':main()
