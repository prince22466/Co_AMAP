"""Read only preregistered exploratory FIT and calibration e119 public features.
No per-room truth arrays, V72 CAL, V72/V73 acceptance, or transfer validation load.
Heating event is factual *issued* positive valve×sqrt(shared pressure) with
water_run; no actual metered useful heat label. Last issued action unobserved.
"""
import argparse,json,hashlib,math
from pathlib import Path
import numpy as np
from tank_features import CausalTankFeatures,FEATURE_NAMES,CLOCK_ONLY_NAMES,HORIZONS,decode_issued_snapshot,EPS
CORPUS_SHA='3ee0f1cbfc6d34f26cb28eb816092526936a650cefca679e8e567c4126ca8df5'
PARENT='e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23'
FEATURE_SOURCE='4318204ad0ffa12773335c63d53ef9e2222797d4d3ab18b79bcf596f79ff8178'
PRIMARY_COLLECTOR='f2a002b8f713bc4baa5abd06e117ad682177fb41d6ba444419382f7a8715c942'
TRAIN=(tuple(f'tr{i:02}' for i in range(1,7)))
CAL=(tuple(f'tr{i:02}' for i in range(7,10)))
RESERVED=tuple(f'tr-transfer{i:02}' for i in range(1,4))
PINNED_VIEW='8c237172e2ef97a152a056d726df6c7d295a07fa45d5f13569d351dd0b1f8d69'
FIT_GROUPS=(('fairbanks',('tr01','tr04')),('phoenix',('tr02','tr05')),('singapore',('tr03','tr06')))
DATA_FIELDS=('X','global_X','raw_schedule','ahu_index','feature_names','global_feature_names','action_sha','decision_time','v71_storage_modified','v71_storage_issued_K','selected_virtual_tank_K')

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load_json(p):return json.loads(Path(p).read_text())
def write_json(p,x):
 Path(p).write_text(json.dumps(x,indent=2,allow_nan=False))

def metadata_lock(root,train_view,notebook):
 """Hash known bytes only; only approved FIT/cal receipts. Reserved transfer
    IDs represented by approved corpus receipt hashes, no raw files read.
 """
 root=Path(root);train_view=Path(train_view);assert sha(notebook)==PARENT and sha(train_view)==PINNED_VIEW
 source=root/'revised_corpus_lock.json';assert sha(source)==CORPUS_SHA
 corpus=load_json(source);v=load_json(train_view);p={q['id']:q for q in v['plans']}
 assert v['split']=='train' and set(p)==set(TRAIN)|set(CAL)
 c={q['id']:q for q in corpus['cases']};pins=[]
 for id in TRAIN+CAL:
    d=root/'episodes'/id;q=p[id];rec=load_json(d/'receipt.json')
    assert q['split']=='train' and q['steps']==1152 and q['id']==id and rec['plan']==q
    assert sha(d/'receipt.json')==c[id]['receipt_sha256'] and sha(d/'data.npz')==rec['data_sha256']==c[id]['data_sha256']
    assert sha(d/'config.gin')==rec['actual_config_sha256']==q['config_sha256']
    assert rec['notebook_sha256']==PARENT and rec['source_code_sha256']==PRIMARY_COLLECTOR and rec['registered_view_sha256']==PINNED_VIEW and rec['feature_source_sha256']['features_physical.py']==FEATURE_SOURCE
    assert rec['all_selected_actor_response_checks']==rec['all_physical_tank_sensor_checks']==rec['v71_storage_issued_command_checks']==q['steps'] and rec['all_actual_prior_emitted_command_checks']==2*q['steps']
    assert rec['v71_active_compensation_steps']==0
    import re
    gin=(d/'config.gin').read_text();morning=float(re.search(r'^morning_start_hour\s*=\s*(\d+(?:\.\d+)?)',gin,re.M)[1]);evening=float(re.search(r'^evening_start_hour\s*=\s*(\d+(?:\.\d+)?)',gin,re.M)[1])
    pins.append(dict(id=id,role='fit' if id in TRAIN else 'exploratory_cal',weather_strip=q['weather_strip'],climate=q['climate'],building_group=q['building_group'],steps=q['steps'],num_rooms=q['num_rooms'],num_ahus=q['num_ahus'],public_morning=morning,public_evening=evening,config_sha256=q['config_sha256'],data_sha256=c[id]['data_sha256'],receipt_sha256=c[id]['receipt_sha256']))
 assert len({q['building_group'] for q in pins})==len({q['weather_strip'] for q in pins})==len(pins)
 for climate,ids in FIT_GROUPS:
    assert all(next(q for q in pins if q['id']==i)['climate']==climate for i in ids)
 return dict(scope='Exploratory V71 e119 original synthetic FIT only, purpose-specific grouped train6 and exploratory cal3; old transfer validation sealed; no new model promotion or external test.',corpus_sha256=CORPUS_SHA,reference_notebook_sha256=PARENT,train_view_sha256=PINNED_VIEW,fit_ids=list(TRAIN),cal_ids=list(CAL),reserved_ids=list(RESERVED),reserved_corpus_receipt_hashes={i:c[i]['receipt_sha256'] for i in RESERVED},pins=pins,horizons_ticks=list(HORIZONS),feature_names=list(FEATURE_NAMES),clock_weather_baseline_features=list(CLOCK_ONLY_NAMES))

def native_like(days,active,now,soon,people,hour,dow,legacy_until,morning,evening,t):
    """Native e119 recurrence/clock comparator, not a native probabilistic
    prediction API. Replicate observed in-service day history and use a
    step-CDF at native calendar/closure next opening, with beta(1,1) frequency.
    V71 actual hold requires >=2 positive days and physical conditions.
    """
    day=int(t//288) # corrected below by caller absolute day index, not scenario ID
    for k in list(days):
        if k<day-6:del days[k]
    d=days.setdefault(day,[False,False,False])
    if soon and not now:d[0]=True
    if active and (now or soon):d[1]=True
    if d[0] and hour>=evening and not now and not soon:d[2]=True
    pos=sum(int(z[1]) for z in days.values());neg=sum(int(z[0] and z[2] and not z[1]) for z in days.values())
    ahead=0 if dow<5 and hour<morning else 1
    while (dow+ahead)%7>=5:ahead+=1
    h=morning+24*ahead-hour
    if math.isfinite(legacy_until):h=max(h,legacy_until)
    prob=(1.+pos)/(2.+pos+neg)
    return np.array([prob if k>=math.ceil(12*h-1.e-6) else 0. for k in HORIZONS]),pos>=2

def read_episode(root,pin):
    id=pin['id'];assert id in TRAIN+CAL and id not in RESERVED
    d=Path(root)/'episodes'/id
    assert all(sha(d/f)==pin[p] for f,p in [('data.npz','data_sha256'),('receipt.json','receipt_sha256'),('config.gin','config_sha256')])
    rec=load_json(d/'receipt.json');assert rec['notebook_sha256']==PARENT
    with np.load(d/'data.npz',allow_pickle=False) as z:
        Z={k:np.asarray(z[k]) for k in DATA_FIELDS}
        # do not import per-room actual occupancy/count labels
    X,G,raw=Z['X'],Z['global_X'],Z['raw_schedule'];T,R,D=X.shape
    assert T==pin['steps']==1152 and R==pin['num_rooms'] and D==43 and G.shape==(T,18) and raw.shape==(T,2)
    rf=list(Z['feature_names']);gf=list(Z['global_feature_names']);r={k:i for i,k in enumerate(rf)};g={k:i for i,k in enumerate(gf)}
    assert len(set(Z['ahu_index']))==pin['num_ahus']
    # X[t+1] holds final emitted action t, verified against X[t+2] lag2 and V71 issued command register.
    p1=np.array([r[f'previous1_{k}'] for k in ('damper_cmd','valve_cmd','ahu_run','ahu_sat_cmd','ahu_pressure_cmd','ahu_recirc_cmd','water_run','water_temp_cmd','water_pressure_cmd')])
    p2=np.array([r[f'previous2_{k}'] for k in ('damper_cmd','valve_cmd','ahu_run','ahu_sat_cmd','ahu_pressure_cmd','ahu_recirc_cmd','water_run','water_temp_cmd','water_pressure_cmd')])
    assert np.array_equal(X[1:-1,:,p1],X[2:,:,p2],equal_nan=True)
    observed=T-1;flow=np.zeros(observed);target=np.zeros(observed);active=np.zeros(observed,bool)
    for t in range(observed):
        z=decode_issued_snapshot(X[t+1],r,1);assert z is not None
        flow[t]=z['flow_sum'];target[t]=z['target_K'];active[t]=z['active']
        assert math.isfinite(float(Z['v71_storage_issued_K'][t])) and abs(target[t]-float(Z['v71_storage_issued_K'][t]))<1e-4
        # Factual command positive flow implies water-run and an actually
        # running associated AHU on every positive room in these traces.
        assert not np.any((z['flow']>0)&(X[t+1,:,r['previous1_ahu_run']]==0))
    assert np.array_equal(active,flow>0)
    modified=np.asarray(Z['v71_storage_modified'][:observed],bool)
    # Process causal frame rows in order. Never use future action labels
    # until after building the whole causal feature matrix at each t.
    f=CausalTankFeatures(rf,gf);F=[];valid=[];baseline=[];eligible=[];days={}
    hour=G[:observed,g['clock_hour']];dow=G[:observed,g['weekday']]
    day_start=int(round(float(hour[0])*12.))
    for t in range(observed):
        v=f.step(X[t],G[t],raw[t],pin['num_ahus'])
        valid.append(v is not None);F.append(v if v is not None else np.full(len(FEATURE_NAMES),np.nan,np.float32))
        c,ok=native_like(days,bool(active[t]),bool(raw[t,0]),bool(raw[t,1]),float(G[t,g['headcount_gateway']]),float(hour[t]),int(dow[t]),float(G[t,g['hours_until_next_occupancy']]),pin['public_morning'],pin['public_evening'],t+day_start)
        baseline.append(c);eligible.append(ok)
    F=np.array(F,np.float32);valid=np.array(valid,bool);baseline=np.array(baseline)
    idle=(~active)&valid;standby=(~active)&(G[:observed,g['headcount_gateway']]==0)&(raw[:observed,0]==0)&(raw[:observed,1]==0)&valid
    # Every idle anchor's time-to-next observed positive issued flow, or right-censor at final known action.
    end=observed-1;duration=np.zeros(observed,int);hit=np.zeros(observed,bool);event_index=np.full(observed,-1,int)
    nxt=None
    for t in range(observed-1,-1,-1):
        if nxt is not None:duration[t]=nxt-t;hit[t]=True;event_index[t]=nxt
        else:duration[t]=end-t
        if active[t]:nxt=t
    # Precharge proxy audit only. Exclude current modified and censor any future modified.
    pre_obs=0;pre_anchors=0;pre_events=set();unmodified=~modified;starts=np.flatnonzero(active & ~np.r_[False,active[:-1]])
    for t in np.flatnonzero(idle & unmodified & (target<=310.+EPS)):
        pre_anchors+=1
        for j in range(t+1,observed):
            if modified[j]:break
            if target[j]>310.+EPS:
                pre_obs+=1;pre_events.add(int(j));break
    flow_hours=[]
    for h in HORIZONS:
        cum=np.r_[0.,np.cumsum(flow)]/12.;v=np.full(observed,np.nan)
        J=np.arange(observed-h);v[J]=cum[J+h+1]-cum[J+1]
        flow_hours.append(v)
    return dict(id=id,climate=pin['climate'],pin=pin,F=F,active=active,flow=flow,issued_target_K=target,idle=idle,standby=standby,duration=duration,event=hit,event_index=event_index,actual_event_starts=starts[starts>0],native_cdf=baseline,native_recurrence_supported=np.asarray(eligible,bool),target_proxy=np.stack(flow_hours,axis=1),precharge_anchors=pre_anchors,precharge_observed_anchors=pre_obs,precharge_distinct_events=len(pre_events),modified_count=int(modified.sum()),valid_features=valid,observed_steps=observed)

def support(e):
    m=e['idle'];s=e['standby'];z={}
    for k,h in enumerate(HORIZONS):
        observed=m & ((e['event']&(e['duration']<=h))|(e['duration']>=h))
        pos=observed & e['event']&(e['duration']<=h)
        z[str(h)]=dict(scored=int(observed.sum()),positive=int(pos.sum()),censored=int((m&~observed).sum()),standby_scored=int((s&observed).sum()),standby_positive=int((s&pos).sum()),distinct_positive_event_ticks=len(set(e['event_index'][pos].tolist())))
    return dict(id=e['id'],climate=e['climate'],observed_steps=e['observed_steps'],valid_features=int(e['valid_features'].sum()),active_ticks=int(e['active'].sum()),idle_anchors=int(m.sum()),standby_anchors=int(s.sum()),independent_idle_to_active_starts=len(e['actual_event_starts']),observed_next_event_anchors=int((m&e['event']).sum()),censored_anchors=int((m&~e['event']).sum()),precharge_anchors=e['precharge_anchors'],precharge_observed_anchors=e['precharge_observed_anchors'],precharge_distinct_events=e['precharge_distinct_events'],modified_ticks=e['modified_count'],horizons=z)
