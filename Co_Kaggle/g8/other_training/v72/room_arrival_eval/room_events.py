"""Offline room-opening diagnosis. No policy inputs, fitting, or threshold tuning.
Historical one-action probabilities are not multi-horizon arrival forecasts.
"""
from __future__ import annotations
import argparse, hashlib, json
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np

STEP_MIN = 5
LOOKBACK = 12
FIRST_HOUR = 12
CASES = ('va01','va02','va03','va-transfer01','va-transfer02','va-transfer03')
PIN = {'v71':'e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23','v72':'bbdef2fa390bd8aae36049712f8d12a1057ce7fd429da914cb3e85f382ac8f2f'}
FREEZE='6b5df7e0deec8f092b91a80eb0d5721190a172775c49625cb499c3b0a1f66028'
MODEL='22c4b3e989f5c241383fc8adc2d956dbd6c487bc50e29d707c64f649dd082938'

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def require(ok,message):
    if not ok: raise ValueError(message)
def clock(values):
    dates=[datetime.fromisoformat(str(v)) for v in values]
    require(all(x.tzinfo is not None for x in dates),'timestamp must have zone offset')
    # UTC elapsed time, not local wall clock, detects gaps across DST.
    require(all((b-a)==timedelta(minutes=STEP_MIN) for a,b in zip(dates,dates[1:])),'noncontiguous clock')
    return dates

def detect_room_events(count_action, decision_time, lookback=LOOKBACK):
    """Event starts at first positive action interval after observed vacancy.
    Timestamp t labels reward interval [t+5m,t+10m); the start is t+5m,
    not the instant an individual person entered. Require full observed
    lookback for primary long-vacancy events; short/censored separately.
    Multiple rooms can open simultaneously, and midday reopenings count.
    """
    y=np.asarray(count_action,float); dates=clock(decision_time)
    require(y.ndim==2 and len(y)==len(dates) and len(y)>0 and y.shape[1]>0 and np.isfinite(y).all() and (y>=0).all(),'invalid room counts')
    require(isinstance(lookback,int) and lookback>=1,'invalid lookback')
    occupied=y>0; building=occupied.any(axis=1); dates=[d+timedelta(minutes=STEP_MIN) for d in dates]
    events=[]; left=0
    for r in range(y.shape[1]):
        run=0; last_occupied_day=None; seen_occupied=False
        for t in range(len(y)):
            if not occupied[t,r]: run+=1; continue
            if t==0: left+=1
            elif not occupied[t-1,r]:
                # A prefix with fewer than lookback vacant samples and no
                # earlier observed occupancy is left-censored, not short.
                kind='long' if run>=lookback else ('short' if seen_occupied else 'left_censored')
                same_day=last_occupied_day==dates[t].date()
                if same_day: cohort='same_day_reopening'
                elif t>=lookback and not building[t-lookback:t].any(): cohort='building_after_vacancy'
                elif building[t-1]: cohort='within_occupied_building'
                else: cohort='other_building_transition'
                events.append({'t':t,'room':r,'vacant_ticks':run,'kind':kind,'cohort':cohort})
            run=0;seen_occupied=True;last_occupied_day=dates[t].date()
    return sorted(events,key=lambda e:(e['t'],e['room'])),left

def sum_counts(items):
    out={}
    for d in items:
        for k,v in d.items():out[k]=out.get(k,0)+v
    return out

def summarize_events(x0,x1,events,left):
    """Fixed historical score; no 15/30/60-minute claims.
    p_vacant_action is supported on the actual decision, which forecasts
    occupancy of the interval starting five minutes later. 0.5 is a fixed
    diagnostic classification threshold, not the policy admission rule.
    Factual V72 shadow on x0 is compared to native and actual closed-loop.
    """
    y=np.asarray(x0['count_action']);n,r=y.shape;occupied=y>0
    def one(e):
        t,j=e['t'],e['room']; end=min(n,t+FIRST_HOUR);ix=(slice(t,end),j);mask=occupied[ix]
        d={'events':1,'first_hour_complete':int(end-t==FIRST_HOUR),'first_hour_censored':int(end-t<FIRST_HOUR),'occupied_room_ticks':int(mask.sum()),'native_widened_arrival':int(x0['applied'][t,j]),'shadow_projected_vacancy_arrival':int(x0['projected'][t,j]),'v72_widened_arrival':int(x1['applied'][t,j]),'native_widened_occupied_ticks':int((x0['applied'][ix]&mask).sum()),'shadow_projected_occupied_ticks':int((x0['projected'][ix]&mask).sum()),'v72_widened_occupied_ticks':int((x1['applied'][ix]&mask).sum()),'v72_reduced_airflow_occupied_ticks':int(((x1['modeled_zone_airflow_m3s'][ix]<x0['modeled_zone_airflow_m3s'][ix]-1e-9)&mask).sum()),'v72_widened_and_reduced_airflow_occupied_ticks':int(((x1['modeled_zone_airflow_m3s'][ix]<x0['modeled_zone_airflow_m3s'][ix]-1e-9)&x1['applied'][ix]&mask).sum())}
        for prefix,x in [('shadow',x0),('v72',x1)]:
            p=float(x['p_vacant_action'][t,j]);ok=bool(x['room_supported'][t,j]) and np.isfinite(p)
            if ok:require(0<=p<=1,'invalid vacancy probability')
            d[prefix+'_supported_arrival']=int(ok);d[prefix+'_arrival_missed_at_fixed_0_5']=int(ok and p>=.5);d[prefix+'_arrival_vacancy_brier_sum']=p*p if ok else 0.
        return d
    # Separate long and short cohorts; do not aggregate overlapping short-event windows.
    result={'initial_occupied_rooms_left_censored':left,'left_censored_transitions':sum(e['kind']=='left_censored' for e in events),'short_vacancy_transitions':sum(e['kind']=='short' for e in events),'long_events':sum_counts(one(e) for e in events if e['kind']=='long'),'by_cohort':{}}
    for cohort in ('building_after_vacancy','within_occupied_building','same_day_reopening','other_building_transition'):
        result['by_cohort'][cohort]=sum_counts(one(e) for e in events if e['kind']=='long' and e['cohort']==cohort)
    # Long-window masks cannot overlap for same room because 12 vacant ticks
    # separate events; short event metrics are arrival-only, not additive tails.
    short=[one(e) for e in events if e['kind']=='short'];result['short_arrival_only']=sum_counts({k:v for k,v in d.items() if k=='events' or 'arrival' in k} for d in short)
    return result

def load_pair(root,case):
    arrays=[]; receipts=[]; files=[]
    for v in ('v71','v72'):
        p=Path(root)/case/v; receipt=json.loads((p/'receipt.json').read_text()); f=p/'diagnostic.npz'
        require(receipt['scenario']==case and receipt['variant']==v and receipt['steps']==864 and receipt['full_episode'] is False,'unexpected historical case')
        require(receipt['freeze_sha256']==FREEZE and receipt['source_sha256']==PIN[v] and receipt['model_sha256']==MODEL,'historical pin mismatch')
        require(receipt['diagnostic_sha256']==sha(f) and receipt['actual_label_overlap_t_plus2_checks']==862,'diagnostic integrity/clock mismatch')
        with np.load(f,allow_pickle=False) as z: x={k:z[k] for k in z.files}
        require(np.array_equal(x['count_action'][:-2],x['count_now'][2:]),'t+2 mismatch');clock(x['decision_time']);require(x['count_action'].shape[0]==864,'unexpected trajectory length');arrays.append(x);receipts.append(receipt);files.append({'case':case,'variant':v,'receipt_sha256':sha(p/'receipt.json'),'diagnostic_sha256':sha(f)})
    a,b=arrays
    for k in ('count_now','count_action','decision_time','room_names','raw_schedule'):require(np.array_equal(a[k],b[k]),f'paired truth differs: {k}')
    return a,b,files

def retrospective(root):
    cases={};pins=[]
    for case in CASES:
        a,b,files=load_pair(root,case);events,left=detect_room_events(a['count_action'],a['decision_time']);cases[case]=summarize_events(a,b,events,left);pins+=files
    panels={}
    for panel,ids in [('ordinary',CASES[:3]),('synthetic_transfer',CASES[3:])]:
        z=[cases[k] for k in ids];panels[panel]={k:sum(v[k] for v in z) for k in ('initial_occupied_rooms_left_censored','left_censored_transitions','short_vacancy_transitions')};panels[panel]['long_events']=sum_counts(v['long_events'] for v in z);panels[panel]['short_arrival_only']=sum_counts(v['short_arrival_only'] for v in z);panels[panel]['by_cohort']={k:sum_counts(v['by_cohort'][k] for v in z) for k in z[0]['by_cohort']}
    return {'scope':'retrospective only, six frozen historical e119 paired 864-step prefixes; no refit/retune, new simulation, corrected-parent score, or raw labels', 'lookback_minutes':LOOKBACK*STEP_MIN,'first_hour_minutes':FIRST_HOUR*STEP_MIN,'probability_horizon':'rewarded interval [decision+5m, decision+10m), not multi-horizon arrival', 'historical_parent_sha256':PIN['v71'],'historical_v72_sha256':PIN['v72'],'historical_model_sha256':MODEL,'freeze_sha256':FREEZE,'raw_input_digests':pins,'panels':panels,'cases':cases}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--historical-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(retrospective(a.historical_root),indent=2,sort_keys=True,allow_nan=False)+'\n')
