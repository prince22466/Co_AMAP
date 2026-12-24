"""One prelocked paired tank-research episode arm, actual closed-loop physics.

No model selection from immutable independent outcomes, no simulator labels
or meter access by the candidate controller. Requires explicit evaluator lock
approval with exact view, source notebooks, cases, seed and all input hashes.
Independent view is research prefixes, not full official acceptance. This
runner must be frozen before any independent run. Do not launch merely because
an exploratory prediction artifact exists.
"""
import argparse,csv,gzip,hashlib,json,math,os,random,sys,time
from pathlib import Path
import numpy as np
from tank_physical_capture import TankPhysicalCapture,SCALAR_KEYS,ROOM_KEYS

PARENT_SHA='e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23'
HERE=Path(__file__).resolve().parent

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def writeout(p,x):
    work=p.with_suffix(p.suffix+'.tmp')
    work.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n');work.replace(p)

def verify(lock_path,approved_sha,arm,case_id):
    assert sha(lock_path)==approved_sha,'evaluation lock approval mismatch'
    lock=json.loads(lock_path.read_bytes())
    assert lock['format']=='v71-tank-learned-paired-v1'
    assert lock['qualified_for_closed_loop'] is True,'unqualified prediction is no control experiment'
    assert lock['arm_hashes']['v71']==PARENT_SHA
    assert lock['source_hashes']['paired_tank_eval.py']==sha(Path(__file__))
    helper=Path(sys.modules['tank_physical_capture'].__file__).resolve()
    assert lock['source_hashes']['tank_physical_capture.py']==sha(helper)
    p=Path(lock['view_path']);assert sha(p)==lock['view_sha256']
    v=json.loads(p.read_bytes());assert lock['parent_manifest_lock']==v['parent_manifest_lock']
    case=next(z for z in v['plans'] if z['id']==case_id)
    assert case_id in lock['case_ids'] and case['split']==lock['split']
    assert arm in ('v71','learned') and lock['arm_hashes'][arm]
    assert case['steps']==lock['horizons'][case_id]
    for path,digest in case['input_hashes'].items():assert sha(path)==digest
    return lock,case

def metrics_template():
    return dict(occupied_room_steps=0,cold_steps=0,hot_steps=0,worst_cold_K=0.,worst_hot_K=0.)

def update_stat(out,n,temperature,low,high):
    if n<=0:return
    cold=max(0.,low-temperature);hot=max(0.,temperature-high)
    out['occupied_room_steps']+=1
    out['cold_steps']+=int(cold>0.);out['hot_steps']+=int(hot>0.)
    out['worst_cold_K']=max(out['worst_cold_K'],cold)
    out['worst_hot_K']=max(out['worst_hot_K'],hot)

def run(args):
    t0=time.monotonic();lock,case=verify(args.lock,args.approved_eval_lock_sha,args.arm,args.case_id)
    assert sha(args.notebook)==lock['arm_hashes'][args.arm]
    repo=args.repo.resolve();data=repo/'Co_Kaggle/g8/competition_material/Data'
    assert str(data.resolve())==str(Path(case['data_root']).resolve())
    core={str(p.relative_to(data)):sha(p) for p in sorted((data/'smart_buildings').rglob('*.py'))}
    assert hashlib.sha256(json.dumps(core,sort_keys=True).encode()).hexdigest()==lock['simulator_source_tree_sha256']
    for path,digest in lock['historical_helper_hashes'].items():assert sha(repo/path)==digest
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    cfg=Path(case['config_path']);run_cfg=out/'config.gin';run_cfg.write_bytes(cfg.read_bytes())
    assert sha(run_cfg)==case['config_sha256']
    if case.get('generator_module_dir') is not None:sys.path.insert(0,str(case['generator_module_dir']))
    sys.path[:0]=[str(data),str(repo)]
    from Co_Kaggle.g8.rl.common import simulator as sim
    from Co_Kaggle.g8.rl.p24.energy_meter import SimulatorEnergy
    from Co_Kaggle.g8.rl.p24.research.shared_plant.inventory import inventory_kwh
    from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
    from importlib.metadata import version
    assert all(version(k)==v for k,v in lock['versions'].items())
    np.random.seed(case['seed']);random.seed(case['seed'])
    with sim.simulator_working_directory(data):
        env=load_hybrid_environment(run_cfg);env.metrics_path=None
        meta=create_building_meta_data(env,Path(case['building_metadata_dir']))
        spec=env.action_spec();cls=sim.load_controller(71,path=args.notebook)
        policy=cls(meta,spec);b=policy.baseline
        rev={i:k for k,i in b.fields.items()}
        names=[rev[z['temperature']].split('_zone_air_temperature_sensor')[0].replace('VAV_','room_',1)
               for u in b.ahus for z in u['zones']]
        assert len(names)==case['num_rooms'] and len(set(names))==len(names)
        native=env.get_reward_info_and_response;rbuf=[]
        def record(*a,**kw):
            pair=native(*a,**kw);rbuf.append(pair);return pair
        env.get_reward_info_and_response=record
        obs,_=env.reset();rbuf.clear()
        actual_start=env.building.current_timestamp.isoformat()
        assert actual_start==case['start']
        physical=TankPhysicalCapture(env,names)
        terminal_start=inventory_kwh(env.building.simulator)
        sums=np.zeros(4,dtype=np.float64);energy=SimulatorEnergy()
        heat={k:0. for k in SCALAR_KEYS if k.endswith('_kwh') and k!='physical_inventory_capacity_kwh_per_K'}
        balance_max=0.;balance_total=0.;pre_coil_max=0.;room_flow_max=0.
        action_hash=hashlib.sha256();occupancy_hash=hashlib.sha256();reward_hash=hashlib.sha256();service_hash=hashlib.sha256()
        full={z:metrics_template() for z in names};overall=metrics_template()
        opening={z:metrics_template() for z in names};opening_overall=metrics_template()
        # Explicit per-room individual opening windows, including 1h rebound
        # after each native occupancy arrival preceded by >=1h vacancy.
        room_vacant={z:0 for z in names};room_windows={z:[] for z in names};room_active_open={z:None for z in names}
        vacant=0;opening_left=0;last_day=None;building_openings=0
        with gzip.open(out/'trace.csv.gz','wt',newline='') as f,gzip.open(out/'rooms.csv.gz','wt',newline='') as g:
            w=csv.writer(f);rw=csv.writer(g)
            w.writerow(['step','utc_end','action_sha256','reward','energy','carbon','comfort','building_opening']+list(SCALAR_KEYS))
            rw.writerow(['step','room','occupants','solved_K','low_K','high_K','building_opening','individual_opening_start_step']+list(ROOM_KEYS))
            for t in range(case['steps']):
                a=sim.validate_action(policy.get_action(obs),spec)
                raw=a['continuous_action'].astype('<f4',copy=False).tobytes()+a['discrete_action'].astype('<i4',copy=False).tobytes()
                ah=hashlib.sha256(raw);action_hash.update(ah.digest())
                # Actual public gateway tank; native V71 may virtualize only
                # its private actor input. Offline labels never become policy input.
                measured=float(b._value(obs,b.fields.get('hws_supply_water_temperature_sensor')))
                physical.before_step(physical_gateway_tank_K=measured)
                obs,reward,done,trunc,_=env.step(a)
                assert (not(done or trunc) or t+1==case['steps']) and len(rbuf)==1
                info,response=rbuf.pop();phy=physical.after_step(info)
                for k in heat:heat[k]+=phy[k]
                balance_max=max(balance_max,abs(phy['physical_water_balance_error_W']))
                balance_total+=phy['physical_water_balance_error_W']
                pre_coil_max=max(pre_coil_max,phy['physical_max_coil_pre_tank_error_K'])
                room_flow_max=max(room_flow_max,abs(phy['physical_room_flow_sum_error_m3_s']))
                parts=sim.weighted_losses(response.normalized_productivity_regret,response.normalized_energy_cost,
                     response.normalized_carbon_emission,env.reward_function.weights)
                row=[parts[k] for k in ('energy','carbon','comfort')];reward=float(reward)
                assert math.isfinite(reward) and math.isclose(sum(row),-reward,rel_tol=1e-7,abs_tol=1e-8)
                sums+=np.array([reward,*row]);reward_hash.update(repr((reward,*row)).encode()+b'\0')
                energy.update(info)
                zones=info.zone_reward_infos;assert set(zones)==set(names)
                stamp=info.end_timestamp.ToJsonString();occupancy_hash.update(stamp.encode()+b'\0')
                day=env.building.current_timestamp.date().isoformat()
                oc=[];room_rows=[]
                for i,z in enumerate(names):
                    q=zones[z];n=float(q.average_occupancy);T=float(q.zone_air_temperature)
                    lo=float(q.heating_setpoint_temperature);hi=float(q.cooling_setpoint_temperature)
                    assert all(map(math.isfinite,(n,T,lo,hi))) and n>=0 and lo<=hi
                    occupancy_hash.update(z.encode()+b'\0'+np.float64(n).tobytes())
                    if n>0:oc.append(z)
                    room_rows.append((i,z,n,T,lo,hi))
                if oc and vacant>=12 and last_day!=day:opening_left=12;last_day=day;building_openings+=1
                vacant=0 if oc else vacant+1
                w.writerow([t,stamp,ah.hexdigest(),repr(reward),*(repr(x) for x in row),int(opening_left>0)]+[phy[k] for k in SCALAR_KEYS])
                for i,z,n,T,lo,hi in room_rows:
                    if n>0 and room_vacant[z]>=12:
                        record={'start_step':t,'metrics':metrics_template()};room_windows[z].append(record);room_active_open[z]=(t+12,record)
                    room_vacant[z]=0 if n else room_vacant[z]+1
                    update_stat(full[z],n,T,lo,hi);update_stat(overall,n,T,lo,hi)
                    if opening_left:
                        update_stat(opening[z],n,T,lo,hi);update_stat(opening_overall,n,T,lo,hi)
                    ind=room_active_open[z]
                    if ind is not None:
                        if t<ind[0]:
                            update_stat(ind[1]['metrics'],n,T,lo,hi)
                        else:room_active_open[z]=None;ind=None
                    svc=[float(phy[k][i]) for k in ROOM_KEYS]
                    service_hash.update(z.encode()+b'\0'+np.asarray(svc,dtype='<f8').tobytes())
                    rw.writerow([t,z,n,T,lo,hi,int(opening_left>0),-1 if ind is None else ind[1]['start_step'],*svc])
                opening_left=max(0,opening_left-1)
                if (t+1)%144==0:
                    writeout(out/'progress.json',{'case':case['id'],'arm':args.arm,'completed_steps':t+1,'seconds':round(time.monotonic()-t0,2)})
        # Read stored state, no new physics/sensor/reward calls.
        terminal=inventory_kwh(env.building.simulator)
        actual_end=env.building.current_timestamp.isoformat()
        final_rooms={z:{'temp_K':float(zones[z].zone_air_temperature),'lo_K':float(zones[z].heating_setpoint_temperature),
                      'hi_K':float(zones[z].cooling_setpoint_temperature),'occupants':float(zones[z].average_occupancy)} for z in names}
        safety=policy.storage_safety.report()
        physical.restore();env.close()
    assert sha(args.notebook)==lock['arm_hashes'][args.arm]
    assert actual_end==case['end']
    raw_energy=energy.report();assert None not in raw_energy.values()
    receipt={'format':'v71-tank-paired-prefix-v1','case':case['id'],'arm':args.arm,'steps':case['steps'],
             'start':actual_start,'end':actual_end,'source_sha256':sha(args.notebook),'approval_lock_sha256':args.approved_eval_lock_sha,
             'loss':float(-sums[0]/case['steps']),'energy':float(sums[1]/case['steps']),'carbon':float(sums[2]/case['steps']),'comfort':float(sums[3]/case['steps']),
             'raw_kwh':raw_energy,'total_raw_kwh':float(raw_energy['gas_boiler']+raw_energy['electric_total']),
             'physical_thermal_sums':heat,'physical_balance_max_error_W':balance_max,'physical_balance_sum_error_W_step':balance_total,
             'physical_max_coil_pre_tank_error_K':pre_coil_max,'physical_max_room_flow_sum_error_m3_s':room_flow_max,
             'all_room_safety':overall,'opening_room_safety':opening_overall,'by_room':full,'by_room_opening':opening,
             'by_room_individual_opening':room_windows,'building_opening_windows':building_openings,
             'terminal_start_inventory':terminal_start,'terminal_end_inventory':terminal,'terminal_rooms':final_rooms,
             'action_sha256':action_hash.hexdigest(),'occupancy_and_time_sha256':occupancy_hash.hexdigest(),
             'reward_sha256':reward_hash.hexdigest(),'service_sha256':service_hash.hexdigest(),
             'storage_safety':safety,'seconds':round(time.monotonic()-t0,2),
             'scope':'Matched complete preregistered research prefix, not 8640-step official acceptance. True physical heat proxy uses raw coil, actual shell, signed sensible tank inventory and inferred nonnegative floor residual; official meter/cost/carbon separate.'}
    writeout(out/'receipt.json',receipt)
    print(json.dumps({k:receipt[k] for k in ('case','arm','steps','source_sha256','loss','energy','carbon','comfort')},sort_keys=True))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',required=True,type=Path);p.add_argument('--lock',required=True,type=Path)
    p.add_argument('--approved-eval-lock-sha',required=True);p.add_argument('--case-id',required=True)
    p.add_argument('--arm',required=True,choices=('v71','learned'));p.add_argument('--notebook',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
    run(a)
