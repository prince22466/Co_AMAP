"""Final comparison of immutable independently registered full V71 runs.
Read only completed receipts; no candidate selection/tuning or partial metrics.
"""
import json,csv,gzip,hashlib,math
from pathlib import Path
HERE=Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def validate(arm, lock, expected):
    d=HERE/arm
    p=d/'receipt.json';t=d/'terminal.json'
    r=json.loads(p.read_bytes());terminal=json.loads(t.read_bytes())
    assert r['source_sha256']==expected['sha256']
    assert r['version']==expected['version'] and r['independent_arm']==arm
    assert r['execution_lock_sha256']==sha(HERE/'lock.json')
    assert r['patched_config_sha256']==lock['patched_config_sha256']
    assert r['steps']==terminal['steps']==lock['steps']==8640 and r['full_episode']
    # Organizer benchmark explicitly scores 8640 decisions; the stock
    # environment need not flag done on that exact last decision.
    proposal=json.loads((HERE/'proposal.json').read_bytes())
    assert r['start'].startswith(proposal['proposed_start'].replace(' ','T'))
    assert r['end'].startswith(proposal['end'].replace(' ','T')),r['end']
    assert r['source_sha256']==terminal['source_sha256']
    assert all(math.isfinite(r[k]) for k in ('loss','energy','carbon','comfort'))
    assert abs(r['loss']-(r['energy']+r['carbon']+r['comfort']))<1e-8
    # Trace completeness and real physical water balance across all positive flow.
    balance_max=0.;balance_total=0.;flow_steps=0;gap_targets=[];new_hold=[]
    with gzip.open(d/'physical_tank.csv.gz','rt') as f:
        n=0
        for row in csv.DictReader(f):
            assert int(row['step'])==n
            flow=float(row['water_flow_m3_s']);n+=1
            if flow>0.:
                coil=4180000.*flow*(float(row['tank_before_K'])-float(row['return_K']))/12000.
                err=coil-float(row['actual_coil_kwh'])
                balance_max=max(balance_max,abs(err));balance_total+=err;flow_steps+=1
            gap=float(row['tank_before_K'])-float(row['native_ref_before_K'])
            if flow>0. and gap>2.*3.0517578125e-5:
                gap_targets.append((n-1,float(row['command_K'])-float(row['native_command_K'])))
            if flow==0. and float(row['command_K'])!=float(row['native_command_K']):
                new_hold.append(n-1)
        assert n==8640
    return r,terminal,dict(flow_steps=flow_steps,max_balance_error_kwh=balance_max,
      sum_balance_error_kwh=balance_total,active_gap_steps=len(gap_targets),
      max_active_native_target_difference_K=max((abs(x[1]) for x in gap_targets),default=0.),
      nonactive_changed_water_targets=len(new_hold),trace_hashes={k:sha(d/k) for k in ('receipt.json','terminal.json','trace.csv.gz','room_trace.csv.gz','physical_tank.csv.gz')})

def physical_decomposition(r):
    p=r['physical_thermal_audit']
    # The per-step nonnegative boiler input floor means cooling can release
    # more inventory than measured coils and shell consume. This is an
    # unassigned cooling-release residual, NOT a measured additional sink.
    net=p['coil_kwh']+p['shell_kwh']+p['inventory_delta_kwh']
    residual=p['heat_input_floor_kwh']-net
    assert residual>=-1e-8
    endpoint=p['inventory_capacity_kwh_per_K']*(p['inventory_end_K']-p['inventory_start_K'])
    return dict(delivered_coil_kwh=p['coil_kwh'],actual_shell_kwh=p['shell_kwh'],
              signed_tank_inventory_delta_kwh=p['inventory_delta_kwh'],
              signed_endpoint_inventory_delta_kwh=endpoint,
              inventory_accounting_residual_kwh=p['inventory_delta_kwh']-endpoint,
              unassigned_cooling_release_floor_residual_kwh=residual,
              whole_run_physical_source_heat_proxy_kwh=p['heat_input_floor_kwh'],
              official_command_target_thermal_meter_kwh=p['native_thermal_meter_kwh'],
              official_minus_physical_proxy_kwh=p['billing_minus_physical_input_kwh'])


def rows(base,r,kind):
    a=base[kind];b=r[kind]
    assert set(a)==set(b)
    worse=[]
    for room in sorted(a):
        assert a[room][0]==b[room][0],room
        for idx,col in enumerate(('occupied_room_steps','cold_steps','hot_steps','worst_cold_K','worst_hot_K')):
            if idx and b[room][idx]>a[room][idx]:
                worse.append({'room':room,'metric':col,'base':a[room][idx],'candidate':b[room][idx],
                              'delta':b[room][idx]-a[room][idx]})
    return worse

def main():
    lock=json.loads((HERE/'lock.json').read_bytes())
    data={a:validate(a,lock,expected) for a,expected in lock['arms'].items()}
    b,bt,_=data['v68']
    records={}
    for arm in ('e119','cc602'):
        r,t,audit=data[arm]
        assert r['input_sha256']==b['input_sha256']
        assert r['occupancy_and_time_sha256']==b['occupancy_and_time_sha256']
        assert r['start']==b['start'] and r['end']==b['end']
        guard=r['rejoin_counters'];assert guard is not None
        pc, pb=physical_decomposition(r), physical_decomposition(b)
        physical_delta={k:pc[k]-pb[k] for k in pb}
        reconciliation_error=(physical_delta['whole_run_physical_source_heat_proxy_kwh']-
            (physical_delta['delivered_coil_kwh']+physical_delta['actual_shell_kwh']+
             physical_delta['signed_tank_inventory_delta_kwh']+
             physical_delta['unassigned_cooling_release_floor_residual_kwh']))
        assert abs(reconciliation_error)<1e-8
        rfull=rows(b,r,'by_room');ropen=rows(b,r,'by_room_opening_hour')
        term0=bt['end']['sensible_inventory_kwh_above_294K']
        term1=t['end']['sensible_inventory_kwh_above_294K']
        terminal_deltas={k:term1[k]-term0[k] for k in ('cvs','interior_mass','tank')}
        booleans={
            'loss_lower':r['loss']<b['loss'],
            'weighted_energy_lower':r['energy']<b['energy'],
            'weighted_carbon_lower':r['carbon']<b['carbon'],
            'weighted_discomfort_no_higher':r['comfort']<=b['comfort'],
            'raw_energy_no_higher':r['total_raw_kwh']<=b['total_raw_kwh'],
            'raw_electric_no_higher':r['kwh']['electric_total']<=b['kwh']['electric_total'],
            'raw_gas_lower':r['kwh']['gas_boiler']<b['kwh']['gas_boiler'],
            'physical_heat_input_lower':r['physical_thermal_audit']['heat_input_floor_kwh']<b['physical_thermal_audit']['heat_input_floor_kwh'],
            'terminal_tank_exact':t['end']['tank_K']==bt['end']['tank_K'],
            'all_room_exact_gate':not rfull,
            'opening_room_exact_gate':not ropen,
            'zero_unprotected_unverified_rejects':all(guard[k]==0 for k in ('unprotected_active_gap_steps','unverified_steps','unverified_active_steps','reference_mismatch_steps','rejected_transactions','cumulative_budget_exhaustions')),
            'active_native_water_target_exact':audit['max_active_native_target_difference_K']==0.,
            'positive_physical_hold':guard['hold_spells']>0 and guard['max_retained_inventory_kwh']>0.,
        }
        records[arm]={
            'loss_improvement_pct':100.*(1-r['loss']/b['loss']),
            'weighted_deltas':{k:r[k]-b[k] for k in ('loss','energy','carbon','comfort')},
            'raw_meter_deltas_kwh':{k:r['kwh'][k]-b['kwh'][k] for k in b['kwh']},
            'physical_thermal_deltas_kwh':{k:r['physical_thermal_audit'][k]-b['physical_thermal_audit'][k]
                for k in ('coil_kwh','shell_kwh','inventory_delta_kwh','heat_input_floor_kwh','native_thermal_meter_kwh','billing_minus_physical_input_kwh')},
            'candidate_physical_decomposition':pc,'baseline_physical_decomposition':pb,
            'physical_source_reconciliation_deltas_kwh':physical_delta,
            'decomposition_sum_residual_kwh':reconciliation_error,
            'peak_retained_inventory_Wh':1000.*guard['max_retained_inventory_kwh'],
            'sum_once_retained_inventory_Wh':1000.*guard['held_inventory_once_kwh'],
            'terminal_sensible_deltas_kwh':terminal_deltas,
            'terminal_rooms_max_abs_delta_K':max(abs(t['last_rooms'][room]['temp_K']-bt['last_rooms'][room]['temp_K']) for room in bt['last_rooms']),
            'full_room_violations':rfull,'opening_room_violations':ropen,'gates':booleans,
            'independent_joint_gate_pass':all(booleans.values()),
            'earlier_strict_exposed_gate_failed':True,'promote':False,
            'stock_storage_summary':{k:v for k,v in guard.items() if k!='events'},'physical_balance_audit':audit,
        }
    result={'lock_sha256':sha(HERE/'lock.json'),'case':b['scenario'],'scope':'one independent new stock-derived geometry/weather/date full case; no tuning, prior exposed failures still reject promotion',
        'v68_baseline':{k:b[k] for k in ('loss','energy','carbon','comfort','kwh','physical_thermal_audit','room_safety')},
        'v68_physical_balance_audit':data['v68'][2],'arms':records}
    (HERE/'comparison.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({arm:{'loss_improvement_pct':x['loss_improvement_pct'],'gates':x['gates'],
        'room_counts':[len(x['full_room_violations']),len(x['opening_room_violations'])],
        'physical_heat_input_delta_kwh':x['physical_thermal_deltas_kwh']['heat_input_floor_kwh']} for arm,x in records.items()},indent=2))
if __name__=='__main__':main()
