"""Produce source-pinned, aggregate-only Fairbanks01 parity replay diagnosis."""
from pathlib import Path
import argparse,hashlib,json,math
import numpy as np

HERE=Path(__file__).resolve().parent
N=2592;CASE='tr-count01';METERS=('fan','compressor','gas','pump','ashp')
PHYSICAL=('boiler_flow','boiler_dissipation','tank_inventory_change','zero_floor_correction')
CMD=('AHU_on','AHU_SAT_K','AHU_pressure_norm','AHU_recirc_fraction','HWS_on','HWS_supply_K','HWS_pressure_norm')
# 12 command steps/hour (not whole-building per-room service assignments).
def ensure(v,msg):
    if not v:raise ValueError(msg)
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def s(x):return float(np.sum(x,dtype=np.float64))
def close(a,b,msg,tol=1.e-7):ensure(math.isclose(float(a),float(b),rel_tol=0.,abs_tol=tol),msg)
def clean(x):
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,(float,int,bool,str)) or x is None:return x if not isinstance(x,float) or math.isfinite(x) else None
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(z) for z in x]
    raise TypeError(type(x))
def signed(v):return dict(net=s(v),positive=s(np.maximum(v,0.)),negative=s(np.minimum(v,0.)),positive_steps=int(np.count_nonzero(v>0.)),negative_steps=int(np.count_nonzero(v<0.)))
def compare(x,y):
    return dict(v72=s(x),v73=s(y),delta=s(y-x))
def coef_decompose(B,C,coef):
    # Volume/shape decomposition holds exact, using baseline consumption-weighted
    # reference marginal coefficient (or simple all-time average when no baseline use).
    ref=float(np.dot(B,coef)/s(B)) if s(B)>0. else float(np.mean(coef))
    vol=s(C-B)*ref;time=float(np.dot(C-B,coef-ref));total=float(np.dot(C-B,coef))
    close(vol+time,total,'cost decomposition mismatch',1.e-10)
    return dict(reference_per_kwh=ref,coefficient_min=float(np.min(coef)),coefficient_max=float(np.max(coef)),
        physical_quantity_effect=vol,temporal_shape_effect=time,total=total)
def main(args):
    replay={a:read(args.directory/f'replay-{a}.json') for a in ('v72','v73')}
    R={a:read(args.receipts/f'result-{CASE}-{a}.json') for a in ('v72','v73')}
    for a in replay:
        ensure(replay[a]['exact_obs_actions_rewards_meters'] and replay[a]['steps']==N and replay[a]['actual_receipt']==sha(args.receipts/f'result-{CASE}-{a}.json') and replay[a]['reward_sha256']==R[a]['metrics']['reward_sha256'],'replay receipt invalid')
    ensure(replay['v72']['weight']==replay['v73']['weight'] and replay['v72']['source_pins']==replay['v73']['source_pins'],'reward config differs')
    with np.load(args.directory/'replay-v72.private-npz.npz',allow_pickle=False) as b,np.load(args.directory/'replay-v73.private-npz.npz',allow_pickle=False) as c:
        B={k:b[k].copy() for k in b.files};C={k:c[k].copy() for k in c.files}
    ensure(all(B[k].shape==C[k].shape and B[k].shape[0]==N for k in B),'replay arrays differ');ensure(all(np.array_equal(B[k],C[k]) for k in ('hour','day','workday','coef_e','coef_c','unit_price','unit_carbon','rooms') if k!='rooms'),'clock tariff differs');ensure(np.array_equal(B['rooms'][:,:,[0,2,3]],C['rooms'][:,:,[0,2,3]]),'actual occupancy/bounds differ')
    r0=np.array([x['observation'] for x in R['v72']['local_step_receipts']]);r1=np.array([x['observation'] for x in R['v73']['local_step_receipts']]);same_obs=r0==r1
    diff=(B['cont']!=C['cont']).any(axis=1)|(B['disc']!=C['disc']).any(axis=1);target=C['tight_target']>0
    ensure(np.count_nonzero(diff)==814 and np.count_nonzero(target)==315 and np.array_equal(diff,np.array([a['action']!=b['action'] for a,b in zip(R['v72']['local_step_receipts'],R['v73']['local_step_receipts'])])),'retained behavior mismatch')
    dgas=C['meter'][:,2]-B['meter'][:,2];dwe=C['weighted_e']-B['weighted_e'];dwc=C['weighted_c']-B['weighted_c'];delta=C['terms']-B['terms'];first=int(np.flatnonzero(diff)[0]);ensure(same_obs[first] and target[first],'first divergence not matched')
    # Flow/dissipation/storage/floor terms exactly recombine into metered boiler
    # kWh (small float32 protobuf roundoff residual is explicitly reported).
    PLB=B['plant'][:,:4]/12000.;PLC=C['plant'][:,:4]/12000.
    raw_res0=B['meter'][:,2]-PLB.sum(1);raw_res1=C['meter'][:,2]-PLC.sum(1)
    ensure(np.max(np.abs(raw_res0))<1.e-5 and np.max(np.abs(raw_res1))<1.e-5,'boiler physical decomposition mismatch')
    # Actual public simulator room-coil service, not a per-room bill. The sum
    # should reconcile official shared flow heating when thermodynamic loop is
    # tied and measured to expected tolerance. Capture imbalance explicitly.
    coilb=B['coil'][:,:,0]/12000.;coilc=C['coil'][:,:,0]/12000.
    occ=B['rooms'][:,:,0]>0.;known_empty=B['state'][:,3]==0.;public_in=B['state'][:,1]>=.5
    tight=(C['planned_low']>C['native_low'])|(C['planned_high']<C['native_high']);heating_tight=C['planned_low']>C['native_low'];cooling_tight=C['planned_high']<C['native_high'];
    cres=coilc-coilb;plan_tight_now=heating_tight|cooling_tight
    ensure(np.count_nonzero(plan_tight_now)==2123,'retained total room-target changes differs')
    first_obs_div=np.flatnonzero(~same_obs);shared_heat=(B['command'][:,4]>0)&(C['command'][:,4]>0)
    # Cost and carbon decomposition includes exact nonclipped simulator normalization.
    per_meter={}
    for i,k in enumerate(METERS):
        fuel=1 if k=='gas' else 0;ec=B['unit_price'][:,fuel]*B['coef_e'];cc=B['unit_carbon'][:,fuel]*B['coef_c']
        per_meter[k]={'kwh':compare(B['meter'][:,i],C['meter'][:,i]),'actual_usd':compare(B['usd'][:,i],C['usd'][:,i]),'actual_carbon_kg':compare(B['carbon_kg'][:,i],C['carbon_kg'][:,i]),
                      'weighted_energy_mean':{j:v/N for j,v in compare(B['weighted_e'][:,i],C['weighted_e'][:,i]).items()},
                      'weighted_carbon_mean':{j:v/N for j,v in compare(B['weighted_c'][:,i],C['weighted_c'][:,i]).items()},
                      'weighted_energy_delta_sum_timing_decomposition':coef_decompose(B['meter'][:,i],C['meter'][:,i],ec),
                      'weighted_carbon_delta_sum_timing_decomposition':coef_decompose(B['meter'][:,i],C['meter'][:,i],cc)}
    for label,key in (('energy','weighted_energy_mean'),('carbon','weighted_carbon_mean')):
        close(sum(per_meter[k][key]['delta'] for k in METERS),R['v73']['metrics'][label]-R['v72']['metrics'][label],'score attribution vs archived exact totals',2.e-8)
    chronology={}
    def cohort(mask):
        if not np.any(mask):return dict(steps=0)
        X=B['meter'][mask];Y=C['meter'][mask];D=Y-X
        return dict(steps=int(mask.sum()),target_steps=int(np.count_nonzero(target[mask])),changed_command_steps=int(np.count_nonzero(diff[mask])),exact_observation_match_steps=int(np.count_nonzero(same_obs[mask])),
            gas_kwh=signed(D[:,2]),fan_kwh=signed(D[:,0]),pump_kwh=signed(D[:,3]),
            weighted_energy_delta_sum=s(dwe[mask]),weighted_carbon_delta_sum=s(dwc[mask]),weighted_comfort_delta_sum=s(delta[mask,2]),
            gas_flow_kwh=signed((PLC-PLB)[mask,0]),gas_stored_kwh=signed((PLC-PLB)[mask,2]),boiler_dissipation_kwh=signed((PLC-PLB)[mask,1]),
            coil_reheat_kwh=signed(cres[mask]),occupied_coil_reheat_kwh=signed(cres[mask][occ[mask]]),vacant_coil_reheat_kwh=signed(cres[mask][~occ[mask]]))
    cohorts={'pre_first':np.arange(N)<first,'direct_target_tick':target,'changed_command_without_current_target':diff&~target,'same_command_after_first':~diff&(np.arange(N)>=first),'actual_reward_occupied':occ.any(1),'actual_reward_empty':~occ.any(1),'public_scheduled_comfort_at_decision':public_in,'public_out_of_schedule_at_decision':~public_in,'public_building_empty_at_decision':known_empty,'both_boiler_on_at_decision':shared_heat}
    last_target=-1000;since=[]
    for i in range(N):
        if target[i]:last_target=i
        since.append(i-last_target)
    since=np.asarray(since)
    cohorts.update({'no_current_target_within_5m':since==1,'no_current_target_10_to_60m_later':(since>=2)&(since<=12),'no_current_target_more_than_60m_later_after_first':(since>12)&(np.arange(N)>=first)})
    chronology={k:cohort(v) for k,v in cohorts.items()}
    # Keep timing aggregates compact; no raw timestamps or per-room sequences.
    def timing(mask):
        x=cohort(mask)
        if not x['steps']:return x
        keys=('steps','target_steps','changed_command_steps','weighted_energy_delta_sum','weighted_carbon_delta_sum','weighted_comfort_delta_sum')
        return {**{k:x[k] for k in keys},**{k+'_delta_kwh':x[k+'_kwh']['net'] for k in ('gas','fan','pump','occupied_coil_reheat','vacant_coil_reheat')}}
    dayrows={str(day):timing(B['day']==day) for day in np.unique(B['day'])}
    hourrows={str(hour):timing(B['hour']==hour) for hour in range(24)}
    pricegroups={str(float(p)):timing(B['unit_price'][:,0]==p) for p in np.unique(B['unit_price'][:,0])}
    cdetails={k:dict(changed_steps=int(np.count_nonzero(C['command'][:,i]!=B['command'][:,i])),changed_on_direct_target=int(np.count_nonzero((C['command'][:,i]!=B['command'][:,i])&target)),mean_absolute_difference_after_first=float(np.mean(np.abs(C['command'][first:,i]-B['command'][first:,i]))),mean_signed_difference_after_first=float(np.mean(C['command'][first:,i]-B['command'][first:,i]))) for i,k in enumerate(CMD)}
    cdetails.update({k:dict(changed_room_ticks=int(np.count_nonzero(C[k]!=B[k])),changed_room_ticks_direct_target=int(np.count_nonzero((C[k]!=B[k])&target[:,None])),mean_absolute_difference_after_first=float(np.mean(np.abs(C[k][first:]-B[k][first:]))),mean_signed_difference_after_first=float(np.mean(C[k][first:]-B[k][first:]))) for k in ('damper','valve','effective_water_cmd_proxy')})
    # Aggregate service comparisons by room and whether target narrowed at same
    # decision. This is post hoc observation with thermal carryover, not attribution
    # of the room's causal marginal cost or a policy feature.
    service={'tightened_heating_room_ticks':int(heating_tight.sum()),'tightened_cooling_room_ticks':int(cooling_tight.sum()),'mean_heating_tighten_K':float(np.mean((C['planned_low']-C['native_low'])[heating_tight])) if heating_tight.any() else None,'mean_cooling_tighten_K':float(np.mean((C['native_high']-C['planned_high'])[cooling_tight])) if cooling_tight.any() else None,
             'all_reheat_kwh':compare(coilb,coilc),'all_actual_occupied_room_reheat_kwh':compare(coilb[occ],coilc[occ]),'all_actual_vacant_room_reheat_kwh':compare(coilb[~occ],coilc[~occ]),
             'direct_narrowed_room_reheat_kwh':compare(coilb[plan_tight_now],coilc[plan_tight_now]),'other_room_reheat_same_direct_decisions_kwh':compare(coilb[target[:,None]&~plan_tight_now],coilc[target[:,None]&~plan_tight_now]),
             'direct_narrowed_room_actual_occupied_ticks':int(np.count_nonzero(plan_tight_now&occ)),'direct_narrowed_room_actual_vacant_ticks':int(np.count_nonzero(plan_tight_now&~occ)),
             'raw_actual_airflow_m3s_steps':compare(B['room_flow_m3s'],C['room_flow_m3s']),
             'storage_modified_steps_v72':int(np.count_nonzero(B['state'][:,5])), 'storage_modified_steps_v73':int(np.count_nonzero(C['state'][:,5])),
             'storage_tank_K_max_abs_delta':float(np.nanmax(np.abs(C['state'][:,0]-B['state'][:,0]))),
             'storage_tank_K_ending_observed_delta':float(C['state'][-1,0]-B['state'][-1,0]),'same_target_kwh_delta':s(dgas[~target]),
             'total_coil_flow_reconciliation_residual_kwh_v72':s(B['flow_reheat_balance_W_residual'])/12000.,'total_coil_flow_reconciliation_residual_kwh_v73':s(C['flow_reheat_balance_W_residual'])/12000.,'max_abs_coil_flow_reconciliation_residual_W_v72':float(np.max(np.abs(B['flow_reheat_balance_W_residual']))),'max_abs_coil_flow_reconciliation_residual_W_v73':float(np.max(np.abs(C['flow_reheat_balance_W_residual'])))}
    # Actual reward-time comfort coincidence: never an input or a counterfactual
    # future-utility target. Baseline's margin indicates how narrow native service
    # already is; a zero immediate penalty cannot certify future safety.
    dD=delta[:,2];both_zero=(B['terms'][:,2]==0.)&(C['terms'][:,2]==0.)
    comfort_coincidence={k:cohort(v) for k,v in {
        'direct_both_actual_discomfort_exact_zero':target&both_zero,
        'direct_actual_discomfort_decreased':target&(dD<0.),
        'direct_actual_discomfort_increased':target&(dD>0.)}.items()}
    baseline_low_margin=B['rooms'][:,:,1]-B['rooms'][:,:,2]
    baseline_high_margin=B['rooms'][:,:,3]-B['rooms'][:,:,1]
    margins={}
    for key,sel in {'all_narrowed_room_ticks':plan_tight_now,'actual_occupied_narrowed_room_ticks':plan_tight_now&occ,'actual_vacant_narrowed_room_ticks':plan_tight_now&~occ}.items():
        q=baseline_low_margin[sel];h=baseline_high_margin[sel]
        margins[key]=dict(room_ticks=int(sel.sum()),baseline_cold_violation_ticks=int(np.count_nonzero(q<0.)),baseline_hot_violation_ticks=int(np.count_nonzero(h<0.)),
            baseline_within_true_band_ticks=int(np.count_nonzero((q>=0.)&(h>=0.))),baseline_margin_quantiles_K={str(x):float(np.quantile(q,x)) for x in (0.,.1,.25,.5,.75,.9,1.)} if len(q) else {})
    # First matched state aggregate event, no raw trace slice or room identities.
    # The next 1h aggregate illustrates propagation, not a single-action treatment
    # (further planner choices may occur). Avoid publication of exact per-tick arrays.
    first_event=dict(step_index=int(first),all_room_previous_native_bounds_equal=bool(np.array_equal(B['native_low'][first],C['native_low'][first])and np.array_equal(B['native_high'][first],C['native_high'][first])),
       native_target_changed_rooms=int(plan_tight_now[first].sum()),changed_fields=[k for i,k in enumerate(CMD) if B['command'][first,i]!=C['command'][first,i]],changed_damper_rooms=int(np.count_nonzero(B['damper'][first]!=C['damper'][first])),changed_valve_rooms=int(np.count_nonzero(B['valve'][first]!=C['valve'][first])),
       gas_delta_kwh=float(dgas[first]),plant_flow_delta_kwh=float(PLC[first,0]-PLB[first,0]),fan_delta_kwh=float(C['meter'][first,0]-B['meter'][first,0]),reheat_delta_kwh=float(cres[first].sum()),
       first_observation_divergence_step=int(first_obs_div[0]) if len(first_obs_div) else None,first_hour_including_intervention=cohort((np.arange(N)>=first)&(np.arange(N)<first+12)),
       direct_target_steps_with_exact_observation=int(np.count_nonzero(target&same_obs)),all_prefix_observations_and_actions_exact=bool(same_obs[:first].all()and not diff[:first].any()))
    out=dict(scope='Known FIT only Fairbanks01 actual exact paired V72/V73 nine-day read-only replay; no new candidate/training or held-out test. Aggregate only; command coincidence and continuation strata are observational, not isolated causal savings. First matched state immediate difference directly compares interventions but continuation has additional policy actions.',source_pins=replay['v72']['source_pins'],replay_validation=replay,loss_terms={k:{'v72':R['v72']['metrics'][k],'v73':R['v73']['metrics'][k],'delta':R['v73']['metrics'][k]-R['v72']['metrics'][k]} for k in ('loss','energy','carbon','comfort')},
       meter_attribution=per_meter,boiler_components_kwh={k:compare(PLB[:,i],PLC[:,i]) for i,k in enumerate(PHYSICAL)},boiler_meter_residual_kwh=compare(raw_res0,raw_res1),
       tariff=dict(clock='actual official reward interval start UTC',electricity_unit_price_USD_per_kWh_sorted=np.unique(B['unit_price'][:,0]),gas_unit_price_USD_per_kWh_sorted=np.unique(B['unit_price'][:,1]),electricity_carbon_kg_per_kWh_min=float(np.min(B['unit_carbon'][:,0])),electricity_carbon_kg_per_kWh_max=float(np.max(B['unit_carbon'][:,0])),gas_carbon_kg_per_kWh_sorted=np.unique(B['unit_carbon'][:,1]),same_normalization_coefficients_both_arms=True,volume_timing_decomposition_units='sum of weighted step score contributions, divide by N to get mean'),cohorts=chronology,day_aggregate=dayrows,hour_aggregate=hourrows,price_group_aggregate=pricegroups,command_diagnostics=cdetails,room_service_aggregate=service,first_matched_divergence=first_event,
       retrospective_direct_target_discomfort_coincidence=comfort_coincidence,retrospective_baseline_margin_on_narrowed_rooms=margins,
       source_hashes={'replay.py':sha(args.directory/'replay.py'),'summarize.py':sha(__file__)})
    args.out.write_text(json.dumps(clean(out),indent=2,sort_keys=True,allow_nan=False)+'\n')
    for k in ('loss_terms','meter_attribution','boiler_components_kwh','tariff','room_service_aggregate','first_matched_divergence'):print(k,clean(out[k]))
    print('cohorts', {k:(v.get('steps'),v.get('gas_kwh',{}).get('net'),v.get('weighted_carbon_delta_sum')) for k,v in chronology.items()})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--directory',type=Path,default=HERE);p.add_argument('--receipts',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
