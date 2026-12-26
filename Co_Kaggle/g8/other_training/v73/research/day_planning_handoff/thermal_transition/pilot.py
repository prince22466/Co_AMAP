"""Known FIT action-conditioned delayed VAV temperature predictor (observational)."""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='3'
import argparse
import hashlib
import json
import math
import re
import time
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
import sklearn
import joblib

HERE=Path(__file__).resolve().parent
PROTO='180f5d28ed0b25296ff1d14d7c2c3a7ff1a7d6a429af6000f8c038a6b3019730'
PARENT='6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456'
V72_MODEL='22c4b3e989f5c241383fc8adc2d956dbd6c487bc50e29d707c64f649dd082938'
FIT_IDS=tuple(f'tr-count{i:02}' for i in range(1,10))
THERMAL=('delta_measured_K','innovation_kW','innovation_centered_kW','stable',
 'gain_K_per_kW','thermal_memory','prediction_sigma_K','slab_coupling','ua_env','slab_gap_K',
 'response_last_power_kW','observed_intercept_kW','observed_conductance_kW_per_K',
 'observed_net_kW','pending_intercept_kW','pending_conductance_kW_per_K','pending_net_kW',
 'area_cells','wall_exposure','ahu_area_fraction')
CAND=('damper','valve','ahu_run','ahu_sat','ahu_pressure','ahu_recirc','water_run','water_temp','water_pressure')
FEATURES=('measured_relative_K','native_current_delta_K','native_idle_delta_K',
 'outside_relative_K','current_minus_outside_K','comfort_low_relative_K','comfort_high_relative_K',
 'sin_hour','cos_hour','sin_weekday','cos_weekday','public_head_per_room','schedule_now','schedule_soon',
 'measured_tank_K')+THERMAL+tuple('prev'+str(j)+'_'+x for j in (1,2) for x in CAND)+tuple('candidate_'+x for x in CAND)+(
 'ahu_return_relative_K','ahu_air_sum_kw_per_K','ahu_mean_candidate_valve','ahu_room_count',
 'mixed_air_relative_K','supply_air_relative_K','candidate_air_kw_per_K','candidate_effective_water',
 'modeled_reheat_kW','modeled_native_response_K','phys_baseline_delta_from_idle_K')
OCC=('v72_expected_count','v72_occupied_mass','v72_count_variance','v72_supported')
ALL_FEATURES=FEATURES+OCC
VARIANTS=('linear','linear_occ','hgb_occ')
AIR=1.2*1.006*2.*math.sqrt(200./2000.)
WATER=1000.*4.18*.108*math.sqrt(20.)/3600.
DISCHARGE=308.15
AIR_CAP=20.*1.2*1.006
def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
    return h.hexdigest()
def load(p):return json.loads(Path(p).read_text())
def store(p,x):Path(p).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')

def build_design(state,glob,action,idx,gidx,ahu,posterior,expected,supported):
    """Build feature vectors from state at t, explicit action proposal at t.
    Every input here is predecision causal or the supplied candidate command.
    Unit order is fixed by public metadata; no future temperatures/occupancy.
    Stock configuration verified independently before calling.
    """
    t,n,_=state.shape
    get=lambda k:state[:,:,idx[k]].astype(float)
    GG=lambda k:np.broadcast_to(glob[:,gidx[k],None],(t,n)).astype(float)
    temperature=get('measured_K');current=get('current_pred_K');idle=get('idle_pred_K')
    outside=get('outdoor_K');gain=get('gain_K_per_kW')
    lo=GG('comfort_low_K');hi=GG('comfort_high_K');tank=GG('measured_tank_K')
    hour=GG('clock_hour');weekday=GG('weekday')
    mid=.5*(lo+hi)
    # All per-room commands with shared variables duplicated by collector.
    damp,valve,run,sat_n,press,recirc_n,w_run,w_temp,w_press=map(lambda k:action[:,:,k].astype(float),range(9))
    peak=np.maximum(1.,np.sqrt(np.maximum(0.,5.*(press+1.))))
    damper=np.maximum(.10,.5*(damp+1.))
    air=AIR*peak*damper*run
    recirc=np.minimum(.70,.5*(recirc_n+1.))
    sat=295.+10.*sat_n
    water=.5*(valve+1.)*np.sqrt(np.maximum(0.,.5*(w_press+1.)))*w_run
    ret=np.empty_like(air);ahu_sum=np.empty_like(air);ahu_valve=np.empty_like(air);ahu_n=np.empty_like(air)
    for k in np.unique(ahu):
        group=ahu==k;ww=get('ahu_area_fraction')[:,group]
        good=np.isfinite(ww).all(axis=1)&(ww>=0.).all(axis=1)&(ww.sum(axis=1)>0.)
        ww=np.where(good[:,None],ww,1.)
        ww=ww/ww.sum(axis=1,keepdims=True)
        ret[:,group]=np.sum(current[:,group]*ww,axis=1)[:,None]
        raw=air[:,group].sum(axis=1)
        scale=np.minimum(1.,AIR_CAP/np.maximum(raw,1.e-12))
        air[:,group]*=scale[:,None]
        ahu_sum[:,group]=air[:,group].sum(axis=1)[:,None]
        ahu_valve[:,group]=water[:,group].mean(axis=1)[:,None]
        ahu_n[:,group]=int(group.sum())
    mixed=recirc*ret+(1.-recirc)*outside
    supply=np.minimum(sat,mixed)
    # Conservative approximate plant model. No exact native action-specific
    # forecast is archived, and the sensor tank is not a future actual tank.
    reheat=np.minimum(np.minimum(WATER*water,air)*np.maximum(0.,tank-supply),air*np.maximum(0.,DISCHARGE-supply))
    phys=(idle+gain*(air*supply+reheat))/(1.+gain*air)
    response=phys-idle
    features=[temperature-mid,current-temperature,idle-current,outside-mid,current-outside,
        lo-mid,hi-mid,np.sin(hour*math.tau/24.),np.cos(hour*math.tau/24.),
        np.sin(weekday*math.tau/7.),np.cos(weekday*math.tau/7.),
        GG('headcount_gateway')/n,GG('schedule_now'),GG('schedule_soon'),tank]
    features.extend(get(k) for k in THERMAL)
    features.extend(state[:,:,k].astype(float) for k in range(25,43))
    features.extend(action[:,:,k].astype(float) for k in range(9))
    features.extend([ret-mid,ahu_sum,ahu_valve,ahu_n,mixed-mid,supply-mid,air,water,reheat,phys-temperature,response])
    support=supported & np.isfinite(expected)&np.isfinite(posterior).all(axis=2)&(posterior>=0.).all(axis=2)
    support &= (np.abs(posterior.sum(axis=2)-1.)<1.e-6)
    count=np.arange(posterior.shape[2],dtype=float)
    var=np.maximum(0.,posterior@(count*count)-expected*expected)
    features.extend([np.where(support,expected,np.nan),np.where(support,1.-posterior[:,:,0],np.nan),
                     np.where(support,var,np.nan),support.astype(float)])
    D=np.stack(features,axis=2).astype(np.float32)
    require(D.shape==(t,n,len(ALL_FEATURES)),'feature contract changed')
    return D,dict(temp=temperature,current=current,idle=idle,lo=lo,hi=hi,phys=phys,outside=outside,
                  gain=gain,run=run,air=air,water=water,valve=valve,supply=supply,mixed=mixed,
                  sigma=get('prediction_sigma_K'),previous_run=state[:,:,27],previous_valve=state[:,:,26],
                  public=GG('headcount_gateway'),occ_supported=support)

def source_config(meta):
    path=Path(meta['config_path']);require(sha(path)==meta['config_sha256'],'FIT config changed')
    s=path.read_text()
    expected={'vav_max_air_flowrate':2.,'vav_reheat_water_flowrate':.108,'min_damper_setting':.1,
              'min_static_pressure':200.,'max_recirculation':.7}
    for k,v in expected.items():
        hit=re.findall(r'^'+re.escape(k)+r'\s*=\s*(\S+)',s,re.M)
        require(len(hit)==1 and float(hit[0])==v,'not exact stock floor/config')
    require(re.search(r'^\s*max_air_flow_rate\s*=\s*20\.0\s*$',s,re.M) is not None,'AHU cap changed')

def collect(index,cache_dir):
    records=load(index)['records'];by_id={z['scenario']['id']:z for z in records}
    require(len(records)==9 and set(by_id)==set(FIT_IDS),'exact FIT-only index required')
    pieces=[];pins={};retention=[]
    for case in FIT_IDS:
        reg=by_id[case];meta=reg['scenario']
        require(meta['split']=='train' and meta['steps']==6048 and reg['notebook_sha256']==PARENT,'wrong role/parent')
        source_config(meta)
        p=index.parent/reg['relative_npz'];cp=cache_dir/f'{case}.npz';side=load(cache_dir/f'{case}.json')
        require(sha(p)==reg['data_sha256']==side['data_sha256'],'source hash differs')
        require(sha(cp)==side['cache_sha256'] and side['model_sha256']==V72_MODEL,'cache hash differs')
        receipt=load(p.parent/'receipt.json')
        require(receipt['notebook_sha256']==PARENT and receipt['data_sha256']==reg['data_sha256']
                and receipt['all_actual_prior_emitted_command_checks']==2*6048,'collector action receipt invalid')
        with np.load(p,allow_pickle=False) as f,np.load(cp,allow_pickle=False) as c:
            X=f['X'];G=f['global_X'];clock=f['decision_time'].astype('datetime64[m]')
            ix={k:i for i,k in enumerate(f['feature_names'])};gx={k:i for i,k in enumerate(f['global_feature_names'])}
            require(len(clock)==6048 and np.all(np.diff(clock)==np.timedelta64(5,'m')),'wrong time alignment')
            require(np.array_equal(c['decision_time'],f['decision_time']) and np.array_equal(c['room_names'],f['room_names'])
                    and str(c['source_data_sha'])==reg['data_sha256'] and str(c['model_sha'])==V72_MODEL,'causal cache alignment')
            require(np.array_equal(c['head'],G[:,gx['headcount_gateway']]),'cache public aggregate mismatch')
            require(np.array_equal(X[1:-1,:,25:34],X[2:,:,34:43],equal_nan=True),'actual action t slot mismatch')
            all_action=X[1:-1,:,25:34]
            require(np.isfinite(all_action).all() and np.all(np.abs(all_action)<=1.) and
                    np.all((all_action[:,:,[2,6]]==0.)|(all_action[:,:,[2,6]]==1.)),'illegal actual action record')
            # The only future-row inputs used here: prior command slots to
            # reconstruct candidate t, and labels for supervised loss/diagnosis.
            D,F=build_design(X[:-2],G[:-2],all_action,ix,gx,f['ahu_index'],c['p'][:-2],
                c['expected_count'][:-2],c['supported'][:-2]&c['room_supported'][:-2])
            y=X[2:,:,ix['measured_K']].astype(float)
            now_true=X[1:-1,:,ix['measured_K']].astype(float) # offline retention outcome ONLY
            mask=np.isfinite(y)
            for k in ('temp','current','idle','lo','hi','phys','gain','sigma','outside'):
                mask&=np.isfinite(F[k])
            mask&=(F['gain']>0.)&(F['sigma']>=0.)&(F['hi']>F['lo'])
            def take(z):return np.asarray(z)[mask]
            off=(F['run']==0.)&(F['valve']==-1.)
            active=F['run']==1.
            reheat=F['water']>1.e-8
            risk=(F['current']<F['lo'])|(F['current']>F['hi'])|(F['idle']<F['lo'])|(F['idle']>F['hi'])
            severe=(F['current']<F['lo']-2.)|(F['current']>F['hi']+2.)
            cold=F['outside']<F['lo']-5.;hot=F['outside']>F['hi']+5.
            flags=dict(unforced=off,active_airflow=active,effective_reheat=reheat&active,
                       cooling_no_reheat=active&~reheat&(F['supply']<F['mixed']-1.e-6),
                       current_or_idle_risk=risk,current_severe_risk=severe,cold_ambient=cold,hot_ambient=hot,
                       occupancy_model_supported=F['occ_supported'])
            pieces.append(dict(X=D[mask],y=take(y),base=take(F['phys']),temp=take(F['temp']),idle=take(F['idle']),
                    case=case,climate=meta['climate_group'],flags={k:take(x) for k,x in flags.items()}))
            rr=off&mask&np.isfinite(now_true);delta=y-now_true;gap=F['current']-F['outside']
            prev_off=(F['previous_run']==0.)&(F['previous_valve']==-1.)
            buckets={'outdoor_hotter_gt10K':gap<-10.,'outdoor_hotter_2_10K':(gap>=-10.)&(gap<-2.),
                     'near_2K':np.abs(gap)<=2.,'outdoor_cooler_2_10K':(gap>2.)&(gap<=10.),
                     'outdoor_cooler_gt10K':gap>10.}
            for k,b in buckets.items():
                for label,subset in [('all_off',rr&b),('prior_off_public_empty',rr&b&prev_off&(F['public']==0.)),
                                      ('prior_off_public_positive',rr&b&prev_off&(F['public']>0.))]:
                    values=delta[subset]
                    if len(values):
                        retention.append(dict(case=case,climate=meta['climate_group'],ambient_gap=k,subset=label,
                            n=len(values),mean_delta_K=float(values.mean()),median_delta_K=float(np.median(values)),
                            p90_abs_delta_K=float(np.quantile(np.abs(values),.90)),
                            fraction_toward_ambient=float(np.mean(values*gap[subset]<0.))))
        pins[case]={'capture_sha256':reg['data_sha256'],'cache_sha256':side['cache_sha256'],
                    'model_sha256':V72_MODEL,'config_sha256':meta['config_sha256'],'climate':meta['climate_group'],
                    'geometry_hash':meta['geometry_hash'],'valid_rows':len(pieces[-1]['y']),'possible_rows':int((len(X)-2)*X.shape[1])}
    D=np.concatenate([x['X'] for x in pieces]);y=np.concatenate([x['y'] for x in pieces])
    base=np.concatenate([x['base'] for x in pieces]);temp=np.concatenate([x['temp'] for x in pieces]);idle=np.concatenate([x['idle'] for x in pieces])
    case=np.concatenate([np.repeat(x['case'],len(x['y'])) for x in pieces]);climate=np.concatenate([np.repeat(x['climate'],len(x['y'])) for x in pieces])
    flags={k:np.concatenate([x['flags'][k] for x in pieces]) for k in pieces[0]['flags']}
    return dict(X=D,y=y,base=base,temp=temp,idle=idle,case=case,climate=climate,flags=flags,pins=pins,retention=retention)

def columns(v):
    return len(FEATURES) if v=='linear' else len(ALL_FEATURES)

def train(v,X,y):
    # Residual models always use native-inspired off reference.
    if v=='hgb_occ':
        n=min(len(y),120000)
        ix=np.floor(np.arange(n)*len(y)/n).astype(np.int64)
        m=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=31,learning_rate=.08,min_samples_leaf=100,
           l2_regularization=2.,max_bins=64,early_stopping=False,random_state=2601)
        m.fit(X[ix,:columns(v)],y[ix])
        return m,n
    model=Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)),
                    ('scale',StandardScaler()),('ridge',Ridge(alpha=10.))])
    model.fit(X[:,:columns(v)],y)
    return model,len(y)

def predict(model,v,X):return model.predict(X[:,:columns(v)])

def errors(pred,y):
    e=pred-y;q=np.abs(e)
    if not len(q):return {'n':0}
    return dict(n=int(len(q)),mae_K=float(q.mean()),p90_K=float(np.quantile(q,.9)),p95_K=float(np.quantile(q,.95)),
                p99_K=float(np.quantile(q,.99)),max_K=float(q.max()),bias_K=float(e.mean()),
                over_0p5_K=int(np.sum(q>.5)),over_1_K=int(np.sum(q>1.)),over_2_K=int(np.sum(q>2.)))

def run(data):
    X=data['X'];y=data['y'];base=data['base'];group=data['climate'];case=data['case'];res=y-base
    variants={"persistence":data['temp'],"idle":data['idle'],"physics_approx":base,
              **{v:np.full(len(y),np.nan) for v in VARIANTS}}
    interval={v:np.full(len(y),np.nan) for v in VARIANTS}
    folds={}
    require(len(set(group))==3,'expected climate groups')
    for g in sorted(set(group)):
        test=group==g
        c_names=[max(set(case[group==r])) for r in sorted(set(group)-{g})]
        cal=np.isin(case,c_names)
        fit=(group!=g)&~cal
        require(not np.any(test&cal) and not np.any(test&fit) and not np.any(cal&fit),'case overlap')
        desc={'train_cases':sorted(set(case[fit])),'interval_cases':sorted(set(case[cal])),'outer_cases':sorted(set(case[test])),
              'train_n':int(fit.sum()),'interval_n':int(cal.sum()),'outer_n':int(test.sum()),'models':{}}
        for v in VARIANTS:
            tic=time.monotonic();m,n=train(v,X[fit],res[fit])
            q=float(np.quantile(np.abs(predict(m,v,X[cal])+base[cal]-y[cal]),.90))
            variants[v][test]=predict(m,v,X[test])+base[test];interval[v][test]=q
            ck=HERE/f'oof-{g}-{v}.joblib';joblib.dump({'predictor':m,'features':ALL_FEATURES[:columns(v)],'fit_cases':desc['train_cases'],
                      'reference':'native-inspired approximate t+2 temperature','protocol_sha256':PROTO},ck,compress=3)
            desc['models'][v]={'fit_n':n,'q90_K':q,'model_sha256':sha(ck),'checkpoint':ck.name,'elapsed_s':time.monotonic()-tic}
            print(g,v,desc['models'][v],flush=True)
        folds[g]=desc
    scopes={'ALL':np.ones(len(y),bool),**{str(k):case==k for k in sorted(set(case))},
            **{str(k):group==k for k in sorted(set(group))},**{k:v for k,v in data['flags'].items()}}
    for g in sorted(set(group)):
        for k in ('unforced','active_airflow','effective_reheat','cooling_no_reheat','current_or_idle_risk','cold_ambient','hot_ambient'):
            scopes[f'{g}/{k}']=(group==g)&data['flags'][k]
    metrics={}
    for s,I in scopes.items():
        row={}
        for v,p in variants.items():
            require(np.isfinite(p).all(),'OOF prediction missing')
            row[v]=errors(p[I],y[I])
            if v=='idle':row[v]['interpretation']='Native idle is actual comparable only on explicitly unforced subset; otherwise counterfactual reference, not current-action forecast.'
            if v in interval and I.any():
                widths=interval[v][I]
                row[v]['interval_coverage_90_nominal']=float(np.mean(np.abs(p[I]-y[I])<=widths))
                row[v]['interval_mean_halfwidth_K']=float(np.mean(widths))
        metrics[s]=row
    def qualifies(v):
        return (metrics['ALL'][v]['mae_K']<=.9*metrics['ALL']['physics_approx']['mae_K']
                and all(metrics[g][v]['p90_K']<=metrics[g]['physics_approx']['p90_K'] for g in sorted(set(group)))
                and metrics['current_or_idle_risk'][v]['mae_K']<=metrics['current_or_idle_risk']['physics_approx']['mae_K']
                and metrics['active_airflow'][v]['mae_K']<metrics['active_airflow']['physics_approx']['mae_K'])
    verdict={v:qualifies(v) for v in VARIANTS}
    chosen=min([v for v in VARIANTS if verdict[v]],key=lambda v:metrics['ALL'][v]['mae_K'],default=None)
    development=None
    if chosen:
        # Explicitly preregistered final development-only refit on all known FIT;
        # no independent evaluation and no policy integration.
        m,n=train(chosen,X,res)
        p=HERE/'development-checkpoint.joblib';joblib.dump({'predictor':m,'features':ALL_FEATURES[:columns(chosen)],
            'fit_cases':list(FIT_IDS),'reference':'native-inspired approximate t+2 temperature','protocol_sha256':PROTO,
            'scope':'Development only; no action intervention or validated counterfactual support'},p,compress=3)
        development=dict(model=chosen,fit_n=n,checkpoint=p.name,sha256=sha(p),scope='Refit selected fixed form on all nine known FIT. No independent score or prediction, controller not integrated.')
    return dict(folds=folds,metrics=metrics,qualification=verdict,development=development)

def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('index',type=Path);q.add_argument('cache',type=Path);a=q.parse_args()
    require(sha(HERE/'protocol.json')==PROTO,'protocol changed')
    data=collect(a.index,a.cache)
    store(HERE/'retention_aggregate.json',dict(records=data['retention'],
        scope='Actual off observation: delayed sensor t+2 minus t+1, stratified by causal estimated current-minus-ambient at t, preceding actual command and observed aggregate. Future t+1 used only as offline endpoint, not model input; no randomized action/counterfactual claim.'))
    result=run(data)
    result.update(source_pins=data['pins'],source_sha256=sha(__file__),protocol_sha256=PROTO,feature_names=ALL_FEATURES,
        sklearn_version=sklearn.__version__,
        scope='Known FIT whole-climate OOF observational prediction; not a new controller, no exact native active action reference, no CAL/final independent score.')
    store(HERE/'oof_metrics.json',result)
    print(json.dumps({k:{v:{'mae_K':z['mae_K'],'p90_K':z['p90_K']} for v,z in x.items() if z['n']}
          for k,x in result['metrics'].items() if k in ('ALL','unforced','active_airflow','effective_reheat','current_or_idle_risk','fairbanks','phoenix','singapore')},indent=2))
    print(result['qualification'],result['development'])
if __name__=='__main__':main()
