"""Fresh Atlanta CAL exact V71 native/issued factual corpus.
CAL-only loader, no FIT or independent manifest/path. Counterfactual scalar
inventory labels are explicitly fixed recorded native command path proxies,
not realized useful heat or whole-controller causal effects.
"""
from pathlib import Path
import math,json
import numpy as np
from tank_features import HORIZONS,EPS
from tank_enriched_features import EnrichedTankFeatures,ENRICHED_FEATURE_NAMES
from tank_dataset import sha,native_like
from verify_enriched_cal import read_case,LOCK_SHA
IDS=tuple(f'tank-cal{i:02}' for i in range(1,5))
DELTAS_K=(.005,.01,.025)
AUX_HORIZON=288
# Independent days/spells, not overlapping anchors or hypothetical deltas.
# This is a fixed predeclared reporting separation, not a decision threshold.
EPISODE_SEPARATION_TICKS=(6,12)

def slew(t,command,rise,fall):
    return min(command,t+rise) if command>=t else max(command,t-fall)
def future_event(active):
    """Time to next future t+j (j>=1), right-censor at last observed tick."""
    active=np.asarray(active,bool);n=len(active);duration=np.zeros(n,int);hit=np.zeros(n,bool);index=np.full(n,-1,int);nxt=None
    for t in range(n-1,-1,-1):
        if nxt is not None:duration[t]=nxt-t;hit[t]=True;index[t]=nxt
        else:duration[t]=n-1-t
        if active[t]:nxt=t
    return duration,hit,index
def isolated_starts(active,sep):
    """Start after at least sep previously observed consecutive *idle* ticks;
    no independent start claim for first tick or a left-censored idle run."""
    a=np.asarray(active,bool);starts=np.flatnonzero(a[1:]&~a[:-1])+1
    return np.asarray([i for i in starts if i>=sep and not a[i-sep:i].any()],int)
def future_cumulative(value):
    vv=np.asarray(value,float);n=len(vv);cum=np.r_[0.,np.cumsum(vv)];out=[]
    for h in HORIZONS:
        y=np.full(n,np.nan);j=np.arange(n-h);y[j]=cum[j+h+1]-cum[j+1];out.append(y)
    return np.stack(out,axis=1)
def _candidate_scalar(t,delta,native_target,native_active,modified,replaced,ref_now,tank_now,rise,fall,rates_rise,rates_fall):
    """Fixed native command path with hypothetical post-step retained inventory.
    Eligibility and supported rates are causal at decision t. Stop/censor
    at future storage mutation, actor replacement, or unsupported changed
    physical slew. Count active pre-coil ticks while gap persists, including
    a tick on which the later native command coalesces the gap.
    """
    t0=float(ref_now);r0=slew(t0,float(native_target[t]),rise,fall);a0=r0+delta
    if not (310.-EPS<=r0<=350. and r0+delta<=min(350.,tank_now)+EPS and t0-r0>=delta+EPS):
        return None
    useful=0.;active_count=0;active_equiv=0.;shell_equiv=0.;elapsed=0;end_reason='horizon_or_sequence';coalesced=False
    n=len(native_target)
    for j in range(t+1,min(n,t+1+AUX_HORIZON)):
        # Future physical evidence only determines label censoring; nothing
        # from this loop enters the feature or real-time prediction matrix.
        if modified[j] or replaced[j]:
            end_reason='future_storage_mutation_or_rollback';break
        if not (math.isfinite(float(rates_rise[j])) and math.isfinite(float(rates_fall[j])) and
                abs(float(rates_rise[j])-rise)<=4.*EPS and abs(float(rates_fall[j])-fall)<=4.*EPS):
            end_reason='future_rate_support_lost_or_changed';break
        gap=a0-r0
        if gap<=EPS:coalesced=True;end_reason='coalesced';break
        active_count+=int(bool(native_active[j]))
        fraction=max(0.,min(1.,gap/delta))
        active_equiv+=fraction*float(bool(native_active[j]))
        shell_equiv+=fraction/12.
        rr=slew(r0,float(native_target[j]),rise,fall);aa=slew(a0,float(native_target[j]),rise,fall)
        assert aa>=rr-1.e-10 and aa-rr<=gap+1.e-10
        useful+=max(0.,max(0.,rr-r0)-max(0.,aa-a0))
        elapsed+=1;r0=rr;a0=aa
        if a0-r0<=EPS:
            coalesced=True;end_reason='coalesced';break
    residual=max(0.,a0-r0)
    fraction=max(0.,min(1.,useful/delta))
    upper=fraction if coalesced else min(1.,(useful+residual)/delta)
    # Restricted-horizon active gap risk: censor at unknown tail, don't
    # fabricate a closed-ended completion or exact transient risk.
    risk_upper=active_count if coalesced else active_count+max(0,AUX_HORIZON-elapsed)
    wait_upper=elapsed if coalesced else AUX_HORIZON
    remaining_fraction=max(0.,min(1.,residual/delta))
    tail_ticks=0 if coalesced else max(0,AUX_HORIZON-elapsed)
    return dict(wait_ticks_observed=elapsed,coalesced=bool(coalesced),end_reason=end_reason,
                useful_fraction_observed=fraction,useful_fraction_upper=upper,active_gap_steps_observed=active_count,
                restricted_active_gap_steps_upper=risk_upper,restricted_wait_ticks_upper=wait_upper,
                active_gap_equivalent_steps_observed=active_equiv,restricted_active_gap_equivalent_steps_upper=active_equiv+tail_ticks*remaining_fraction,
                shell_gap_equivalent_hours_observed=shell_equiv,restricted_shell_gap_equivalent_hours_upper=shell_equiv+tail_ticks*remaining_fraction/12.,
                gap_remaining_K=residual)

def dataset_case(root,lock,ident,*,include_aux=False):
    assert ident in IDS and not include_aux
    row=read_case(root,lock,ident) # exact provenance + physical balance verification
    d=Path(root)/'episodes'/ident;r=json.loads((d/'receipt.json').read_text());q=r['plan']
    with np.load(d/'data.npz',allow_pickle=False) as z:
        want=('X','global_X','raw_schedule','feature_names','global_feature_names','ahu_index',
              'native_continuous_action','native_discrete_action','native_action_water_indices','native_action_valve_indices',
              'native_target_low_K','native_target_high_K','native_target_K','native_active','native_flow',
              'actual_requested_active','actual_requested_flow','physical_tank_before_K','physical_tank_after_K','storage_reference_K',
              'storage_gap_K','storage_rise_K_tick','storage_fall_K_tick','storage_modified','selected_actor_replaced',
              'physical_label_physical_room_delivered_coil_W','physical_label_official_native_thermal_meter_kwh',
              'physical_label_physical_source_heat_proxy_kwh','decision_time')
        x={k:np.asarray(z[k]) for k in want}
    X,G,raw=x['X'],x['global_X'],x['raw_schedule'];n,R,D=X.shape;rf=list(x['feature_names']);gf=list(x['global_feature_names']);g={k:i for i,k in enumerate(gf)}
    m=__import__('re');gin=(d/'config.gin').read_text();morning=float(m.search(r'^morning_start_hour\s*=\s*(\d+(?:\.\d+)?)',gin,m.M)[1]);evening=float(m.search(r'^evening_start_hour\s*=\s*(\d+(?:\.\d+)?)',gin,m.M)[1])
    wr,wt,wp=x['native_action_water_indices'];valves=x['native_action_valve_indices'];f=EnrichedTankFeatures(rf,gf)
    F=[];valid=[];native_baseline=[];baseline_support=[];days={}
    hour=G[:,g['clock_hour']];dow=G[:,g['weekday']];t0=int(round(float(hour[0])*12.))
    native=x['native_active'].astype(bool);a=x['actual_requested_active'].astype(bool)
    for t in range(n):
        v=f.step(X[t],G[t],raw[t],q['num_ahus'],native_continuous=x['native_continuous_action'][t],native_discrete=x['native_discrete_action'][t],water_run_index=wr,water_target_index=wt,water_pressure_index=wp,valve_indices=valves,low_K=x['native_target_low_K'][t],high_K=x['native_target_high_K'][t],reference_K=x['storage_reference_K'][t],storage_gap_K=x['storage_gap_K'][t],supported_rise_K_tick=x['storage_rise_K_tick'][t],supported_fall_K_tick=x['storage_fall_K_tick'][t],public_morning=morning,public_evening=evening)
        valid.append(v is not None);F.append(v if v is not None else np.full(len(ENRICHED_FEATURE_NAMES),np.nan,np.float32))
        c,ok=native_like(days,bool(native[t]),bool(raw[t,0]),bool(raw[t,1]),float(G[t,g['headcount_gateway']]),float(hour[t]),int(dow[t]),float(G[t,g['hours_until_next_occupancy']]),morning,evening,t+t0)
        native_baseline.append(c);baseline_support.append(ok)
    F=np.array(F,np.float32);valid=np.array(valid,bool);native_baseline=np.array(native_baseline)
    idle=(~native)&valid;standby=idle&(G[:,g['headcount_gateway']]==0)&(raw[:,0]==0)&(raw[:,1]==0)
    dur,hit,idx=future_event(native);ad,ah,ai=future_event(a)
    starts=np.flatnonzero(native[1:]&~native[:-1])+1
    flow_target=future_cumulative(x['native_flow'].sum(1)/12.)
    # Actual physically delivered positive room reheat under observed e119
    # closed loop, distinct from official target-based boiler/pump meter.
    delivered_positive=np.maximum(x['physical_label_physical_room_delivered_coil_W'],0.).sum(1)*300./3.6e6
    heat_target=future_cumulative(delivered_positive)
    target=np.asarray(x['native_target_K']);pre_mask=idle&(target<=310.+EPS)
    # First native target > legal minimum whether precharge precedes flow or
    # same tick; exact native vector recorded even on physical storage change.
    pre_active=target>310.+EPS;p_d,p_h,p_i=future_event(pre_active)
    pre_obs=pre_mask&p_h;pre_events=set(p_i[pre_obs].tolist())
    # Quantify target-rise-before-next-flow leads, but do not assume useful
    # latent heating on an unobserved future or equate to retention reuse.
    leads=[]
    for j in sorted(pre_events):
        if native[j]:leads.append(0)
        else:
            nxt=np.flatnonzero(native[j+1:])
            if len(nxt):leads.append(int(nxt[0]+1))
    candidates=[];eligible=np.zeros(n,bool);spell_ids=np.full(n,-1,int)
    if include_aux:
        rates_r=np.asarray(x['storage_rise_K_tick']);rates_f=np.asarray(x['storage_fall_K_tick'])
        ref=np.asarray(x['storage_reference_K']);tank=np.asarray(x['physical_tank_before_K']);gap=np.asarray(x['storage_gap_K']);modified=x['storage_modified'].astype(bool);replaced=x['selected_actor_replaced'].astype(bool)
        for t in np.flatnonzero(standby&~modified&~replaced&(gap<=EPS)&np.isfinite(rates_r)&np.isfinite(rates_f)):
            rise=float(rates_r[t]);fall=float(rates_f[t])
            if not (rise>EPS and fall>EPS and 310.-EPS<=ref[t]<=350. and abs(ref[t]-tank[t])<=4.*EPS):continue
            for delta in DELTAS_K:
                z=_candidate_scalar(t,delta,target,native,modified,replaced,ref[t],tank[t],rise,fall,rates_r,rates_f)
                if z is None:continue
                eligible[t]=True;candidates.append(dict(t=int(t),delta_K=delta,**z))
        spell=-1
        for t,on in enumerate(eligible):
            if on:
                if t==0 or not eligible[t-1]:spell+=1
                spell_ids[t]=spell
        for row0 in candidates:row0['spell']=int(spell_ids[row0['t']])
    aux_spells=set(v['spell'] for v in candidates)
    aux_complete={v['spell'] for v in candidates if v['coalesced']}
    aux_useful={v['spell'] for v in candidates if v['coalesced'] and v['useful_fraction_observed']>EPS}
    pre_summary=dict(anchors=int(pre_mask.sum()),observed_anchors=int(pre_obs.sum()),distinct_future_target_rises=len(pre_events),observed_next_flow_leads=leads,distinct_rises_with_observed_next_flow=len(leads))
    return dict(id=ident,climate=q['climate'],weather_strip=q['weather_strip'],F=F,active=native,actual_active=a,idle=idle,standby=standby,duration=dur,event=hit,event_index=idx,actual_duration=ad,actual_event=ah,actual_event_index=ai,actual_event_starts=starts,native_cdf=native_baseline,native_recurrence_supported=np.asarray(baseline_support,bool),
                target_proxy=flow_target,delivered_positive_heat_target=heat_target,delivered_positive_heat_kwh=delivered_positive,precharge_mask=pre_mask,precharge_duration=p_d,precharge_event=p_h,precharge_event_index=p_i,precharge_summary=pre_summary,
                aux_labels=candidates,aux_eligible_anchor_count=int(eligible.sum()),aux_spells=len(aux_spells),aux_complete_spells=len(aux_complete),aux_useful_spells=len(aux_useful),valid_features=valid,steps=n,receipt=r)
def support_summary(e):
    m=e['idle'];s=e['standby'];z={}
    for j,h in enumerate(HORIZONS):
        q=m&((e['event']&(e['duration']<=h))|(e['duration']>=h));y=q&e['event']&(e['duration']<=h)
        z[str(h)]=dict(scored=int(q.sum()),positive=int(y.sum()),censored=int((m&~q).sum()),standby_scored=int((q&s).sum()),standby_positive=int((y&s).sum()),distinct_event_ticks=len(set(e['event_index'][y].tolist())))
    aux={}
    for delta in DELTAS_K:
        q=[v for v in e['aux_labels'] if v['delta_K']==delta]
        aux[str(delta)]=dict(labelled_anchors=len(q),distinct_spells=len({v['spell'] for v in q}),coalesced_anchors=sum(v['coalesced'] for v in q),coalesced_spells=len({v['spell'] for v in q if v['coalesced']}),censored_anchors=sum(not v['coalesced'] for v in q),useful_completed_anchors=sum(v['coalesced'] and v['useful_fraction_observed']>EPS for v in q),useful_completed_spells=len({v['spell'] for v in q if v['coalesced'] and v['useful_fraction_observed']>EPS}),maximum_observed_active_gap_steps=max((v['active_gap_steps_observed'] for v in q),default=0),censor_reasons={k:sum(v['end_reason']==k for v in q) for k in sorted({v['end_reason'] for v in q})})
    return dict(id=e['id'],climate=e['climate'],weather_strip=e['weather_strip'],steps=e['steps'],valid_features=int(e['valid_features'].sum()),native_active_ticks=int(e['active'].sum()),actual_active_ticks=int(e['actual_active'].sum()),native_idle_to_active_starts=len(e['actual_event_starts']),native_30min_separated_starts=len(isolated_starts(e['active'],6)),native_60min_separated_starts=len(isolated_starts(e['active'],12)),idle_anchors=int(m.sum()),standby_anchors=int(s.sum()),observed_next_event_anchors=int((m&e['event']).sum()),censored_anchors=int((m&~e['event']).sum()),horizons=z,
                actual_delivered_positive_heat_kwh=float(e['delivered_positive_heat_kwh'].sum()),precharge_summary=e['precharge_summary'],aux_eligible_anchors=e['aux_eligible_anchor_count'],aux_spells=e['aux_spells'],aux_complete_spells=e['aux_complete_spells'],aux_useful_spells=e['aux_useful_spells'],aux_by_delta=aux)
