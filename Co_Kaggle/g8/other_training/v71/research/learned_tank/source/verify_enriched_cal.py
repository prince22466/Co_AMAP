"""Independent exact fresh ATL CAL receipt and physical-label alignment verification.
No simulator, no model fit, no FIT or heldout paths. Verify one completed case
before allowing remaining predeclared CAL; later verify all four.
"""
from pathlib import Path
import argparse,hashlib,json,math
import numpy as np
import pandas as pd
from tank_physical_capture import SCALAR_KEYS,ROOM_KEYS
LOCK_SHA='0a54ea17dcbc8c536efc20210899f2a0d599d1714dbe10530f601e2eb3cbc52d'
IDS=tuple(f'tank-cal{i:02}' for i in range(1,5))
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def diff(x):return np.max(np.abs(x))
def read_case(root,lock,ident):
 d=root/'episodes'/ident;r=json.loads((d/'receipt.json').read_text());q=r['plan'];n=q['steps'];R=q['num_rooms']
 assert ident in IDS and q['split']=='calibration' and n==1728 and q['id']==ident
 assert r['collection_lock_sha256']==LOCK_SHA and r['notebook_sha256']==lock['reference_notebook_sha256'] and r['source_code_sha256']==lock['sources']['collect_enriched_tank_cal.py'] and r['physical_source_sha256']==lock['sources']['tank_physical_capture.py']
 assert r['registered_view_sha256']==lock['view_sha256'] and r['actual_config_sha256']==q['config_sha256']==sha(d/'config.gin') and r['data_sha256']==sha(d/'data.npz')
 for k,v in (('all_selected_actor_response_checks',n),('all_actual_prior_emitted_command_checks',2*n),('all_public_physical_tank_checks',n),('all_v71_native_issued_register_checks',n),('all_reward_clock_checks',n)):assert r[k]==v,k
 with np.load(d/'data.npz',allow_pickle=False) as z:
    assert not any(k in z.files for k in ('count_now','count_action','room_occupancy','private_occupancy'))
    X=z['X'];G=z['global_X'];assert X.shape==(n,R,43) and G.shape==(n,18)
    assert np.array_equal(np.isfinite(X),z['X_valid']) and np.array_equal(np.isfinite(G),z['global_valid'])
    ts=pd.to_datetime(z['decision_time'],utc=True);post=pd.to_datetime(z['simulation_clock_after'],utc=True);rw0=pd.to_datetime(z['reward_start'],utc=True);rw1=pd.to_datetime(z['reward_end'],utc=True)
    assert np.all((ts[1:]-ts[:-1])==pd.Timedelta(minutes=5)) and np.all(post-ts==pd.Timedelta(minutes=5)) and np.all(rw0-ts==pd.Timedelta(minutes=5)) and np.all(rw1-ts==pd.Timedelta(minutes=10))
    names=list(z['feature_names']);g=list(z['global_feature_names']);idx=[names.index(f'previous1_{k}') for k in ('damper_cmd','valve_cmd','ahu_run','ahu_sat_cmd','ahu_pressure_cmd','ahu_recirc_cmd','water_run','water_temp_cmd','water_pressure_cmd')];ix2=[names.index(f'previous2_{k}') for k in ('damper_cmd','valve_cmd','ahu_run','ahu_sat_cmd','ahu_pressure_cmd','ahu_recirc_cmd','water_run','water_temp_cmd','water_pressure_cmd')]
    assert np.array_equal(X[1:-1,:,idx],X[2:,:,ix2],equal_nan=True)
    valves=z['native_action_valve_indices'];wr,wt,wp=z['native_action_water_indices']
    for pre,prefix in [('native','native'),('actual','actual')]:
        c=z[f'{prefix}_continuous_action'];a=z[f'{prefix}_discrete_action'];assert c.dtype==np.float32 and a.dtype==np.int32 and np.isfinite(c).all() and (abs(c)<=1).all() and np.all((a==0)|(a==1))
        assert np.array_equal(np.asarray([hashlib.sha256(cc.tobytes()+dd.tobytes()).hexdigest() for cc,dd in zip(c,a)]),z[f'{prefix}_action_sha'])
        pr=np.float32(((c[:,wp]-np.float32(-1.))/np.float32(2.))*np.float32(20.)).astype(float)/20.
        val=np.float32((c[:,valves]-np.float32(-1.))/np.float32(2.)).astype(float)
        flow=np.sqrt(pr[:,None])*val*a[:,wr,None]
        active=np.any(flow>0,axis=1)
        target=np.float32(((c[:,wt]-np.float32(-1.))/np.float32(2.))*np.float32(40.)+np.float32(310.)).astype(float)
        qflow=z['native_flow'] if pre=='native' else z['actual_requested_flow']
        qact=z['native_active'] if pre=='native' else z['actual_requested_active']
        qt=z['native_target_K'] if pre=='native' else z['actual_issued_target_K']
        assert np.array_equal(active,qact) and np.allclose(flow,qflow,rtol=0,atol=1.e-12) and np.array_equal(target,qt)
    # Per-tick exact public/raw physical versus measured solver state.
    P={k:z['physical_label_'+k] for k in SCALAR_KEYS+ROOM_KEYS}
    assert all(v.shape==(n,) and np.isfinite(v).all() for k,v in P.items() if k in SCALAR_KEYS)
    assert all(v.shape==(n,R) and np.isfinite(v).all() for k,v in P.items() if k in ROOM_KEYS)
    eth=2.*float(np.spacing(np.float32(350.)))
    assert diff(G[:,g.index('measured_tank_K')]-z['physical_tank_before_K'])<=eth
    assert diff(P['physical_tank_pre_K']-z['physical_tank_before_K'])<=eth
    assert diff(P['physical_tank_post_K']-z['physical_tank_after_K'])<=eth
    assert diff(P['physical_water_target_K']-z['actual_issued_target_K'])<=eth
    assert diff(P['physical_tank_pre_K'][1:]-P['physical_tank_post_K'][:-1])<=eth
    raw=P['physical_room_raw_coil_W'].sum(1);delivered=P['physical_room_delivered_coil_W'].sum(1);flow=P['physical_room_water_flow_m3_s'].sum(1)
    assert np.allclose(raw,P['physical_raw_coil_heat_W'],rtol=1e-10,atol=1e-7)
    assert np.allclose(delivered,P['physical_delivered_coil_heat_W'],rtol=1e-10,atol=1e-7)
    assert np.allclose(flow,P['physical_total_water_flow_m3_s'],rtol=1e-8,atol=1e-8)
    water=4180.*1000.*flow*(P['physical_tank_pre_K']-P['physical_water_return_K'])
    assert np.allclose(water,P['physical_water_balance_heat_W'],rtol=1e-8,atol=1e-5)
    assert np.allclose(raw*300./3.6e6,P['physical_raw_coil_kwh'],rtol=1e-10,atol=1e-10)
    assert np.allclose(delivered*300./3.6e6,P['physical_delivered_coil_kwh'],rtol=1e-10,atol=1e-10)
    assert np.allclose(P['official_native_thermal_meter_kwh'],P['official_reward_thermal_meter_kwh'],rtol=1e-5,atol=1e-7)
    native=np.asarray(z['native_active'],bool);actual=np.asarray(z['actual_requested_active'],bool)
    physical_positive=flow>0;positive_delivered=delivered>0
    events=np.flatnonzero(native[1:]&~native[:-1])+1;actual_events=np.flatnonzero(actual[1:]&~actual[:-1])+1
    assert len(events)==r['native_idle_to_active_starts']
    npre=np.asarray(z['native_target_K']);precharge=~native[1:]&(npre[1:]>310.+eth)&(npre[:-1]<=310.+eth)
    return dict(id=ident,climate=q['climate'],weather_strip=q['weather_strip'],steps=n,rooms=R,receipt_sha256=sha(d/'receipt.json'),data_sha256=r['data_sha256'],all_timing_identity_labels_pass=True,
        native_independent_starts=len(events),actual_independent_starts=len(actual_events),native_start_ticks=events.tolist(),native_active_ticks=int(native.sum()),actual_active_ticks=int(actual.sum()),physical_flow_positive_ticks=int(physical_positive.sum()),physical_delivered_positive_ticks=int(positive_delivered.sum()),native_precharge_rising_idle_ticks=int(precharge.sum()),actual_requested_vs_measured_flow_status_mismatches=int((actual!=physical_positive).sum()),native_vs_actual_active_status_changes=int((native!=actual).sum()),modified_ticks=r['storage_modified_ticks'],actor_replacement_ticks=r['actor_replacement_ticks'],
        raw_physical_delivered_coil_kWh=float(P['physical_delivered_coil_kwh'].sum()),physical_water_balance_error_max_W=diff(P['physical_water_balance_error_W']),room_flow_sum_error_max_m3_s=diff(P['physical_room_flow_sum_error_m3_s']),max_pre_coil_tank_error_K=diff(P['physical_max_coil_pre_tank_error_K']),official_thermal_meter_error_max_kWh=diff(P['official_native_thermal_meter_kwh']-P['official_reward_thermal_meter_kwh']))
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,required=True);ap.add_argument('--lock',type=Path,required=True);ap.add_argument('--case',choices=IDS);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
 assert sha(a.lock)==LOCK_SHA;lock=json.loads(a.lock.read_text());ids=[a.case] if a.case else list(IDS)
 if not a.case:assert {d.name for d in (a.root/'episodes').iterdir() if d.is_dir()}==set(IDS)
 rows=[read_case(a.root,lock,i) for i in ids];assert not a.out.exists()
 ans=dict(scope='Independent exact fresh ATL CAL physical/provenance checks only, no FIT or independent evaluation',lock_sha256=LOCK_SHA,cases=rows)
 a.out.write_text(json.dumps(ans,indent=2));print(json.dumps(ans,indent=2));print('Verification SHA',sha(a.out))
if __name__=='__main__':main()
