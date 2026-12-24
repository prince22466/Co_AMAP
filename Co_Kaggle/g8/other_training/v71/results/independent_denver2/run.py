"""One stock common-seed V67/V68/V70 closed-loop notebook run, with paired diagnostics."""
import argparse, csv, gzip, hashlib, importlib.util, json, math, os, random, re, struct, sys, time
from pathlib import Path
from importlib.metadata import version
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[var]='1'
import numpy as np

def sha(b): return hashlib.sha256(b).hexdigest()
def file_sha(p): return sha(p.read_bytes())
def check(test,msg):
    if not test: raise ValueError(msg)
def writeout(p,x):
    work=p.with_suffix(p.suffix+'.tmp')
    work.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
    work.replace(p)

HERE=Path(__file__).resolve().parent
PINS={67:"c78c2e8ae22bc625767cd1ec65b79dff7f4de826efa63d8aa9f43ff2d09615ad",68:"88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e"}
N=8640
def run(a):
    t0=time.monotonic()
    repo=a.repo.resolve(); data=repo/'Co_Kaggle/g8/competition_material/Data'
    script=Path(__file__).resolve(); case=a.case
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    panel=json.loads((HERE/'panel.json').read_text())
    check(case in panel[a.phase],f'case not in {a.phase} manifest: {case}')
    source=(a.notebook if a.notebook else repo/f'Co_Kaggle/g8/submissions/submission-nb - Version {a.version}.ipynb').resolve()
    nbsha=file_sha(source)
    proposal=None
    if a.phase=='independent':
        check(a.lock is not None and a.steps==N and a.arm is not None,'independent requires fixed full receipt lock')
        lock=json.loads(a.lock.read_bytes())
        proposal=json.loads((HERE/'proposal.json').read_bytes())
        check(lock['panel_sha256']==file_sha(HERE/'panel.json'),'panel changed')
        check(lock['proposal_sha256']==file_sha(HERE/'proposal.json'),'proposal changed')
        check(lock['patched_config_sha256']==file_sha(HERE/'config.gin'),'patched config changed')
        check(lock['runner_sha256']==file_sha(script),'runner changed')
        check(lock['service_sha256']==file_sha(HERE/'service_capture.py'),'service instrumentation changed')
        check(lock['terminal_sha256']==file_sha(HERE/'terminal.py'),'terminal instrumentation changed')
        check(lock['arms'][a.arm]['sha256']==nbsha and lock['arms'][a.arm]['version']==a.version,'notebook differs from locked arm')
        check(case==proposal['scenario'] and a.steps==proposal['steps'],'independent case/horizon changed')
        for rel,digest in proposal['input_file_sha256'].items():
            check(file_sha(data/'smart_buildings'/rel)==digest,'stock input changed '+rel)
        check(all(version(n)==v for n,v in lock['versions'].items()),'package environment changed')
    if a.version in PINS: check(nbsha==PINS[a.version],'baseline changed: require review')
    if a.phase in ('holdout','stress'):
        if not a.lock: raise ValueError('holdout requires frozen candidate lock')
        lock=json.loads(a.lock.read_text())
        check(lock['panel_sha256']==file_sha(HERE/'panel.json'),'bad panel lock')
        check(bool(re.fullmatch(r'[0-9a-f]{64}',lock['v70_sha256'])),'invalid frozen model hash')
        if a.version==70: check(nbsha==lock['v70_sha256'],'V70 differs from freeze')
        check(a.steps==N,'holdout/stress must be a complete episode')
        check(lock['manifest_sha256']==file_sha(HERE/'manifest.json'),'fresh manifest changed')
        check(lock['environment_sha256']==file_sha(HERE/'environment.json'),'environment pin changed')
        check(lock['benchmark_sha256']==file_sha(script),'runner changed after freeze')
    spec=importlib.util.spec_from_file_location('bench_meter',repo/'Co_Kaggle/g8/rl/p24/energy_meter.py')
    meter_mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(meter_mod)
    sys.path[:0]=[str(repo),str(data)]
    from Co_Kaggle.g8.rl.common import simulator as sim
    from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
    cfg=data/'smart_buildings/training_scenarios'/case/'config.gin'
    cfgtext=cfg.read_text()
    source_cfg=cfg
    if proposal is not None:
        old=proposal['override_only']['old'];new=proposal['override_only']['new']
        check(cfgtext.count(old)==1 and cfgtext.replace(old,new).encode()==(HERE/'config.gin').read_bytes(),'config override not exact')
        cfg=HERE/'config.gin'
    weather=re.search(r"(?m)^weather_csv_path\s*=\s*['\"]([^'\"]+)['\"]",cfgtext).group(1)
    inp=[source_cfg,source_cfg.parent/'config.yaml',source_cfg.parent/'floor_plan.npy',source_cfg.parent/'zone_map.npy',data/weather]
    inputs={str(p.relative_to(data)):file_sha(p) for p in inp}
    core={str(p.relative_to(data)):file_sha(p) for p in sorted((data/'smart_buildings').rglob('*.py'))}
    if a.phase=='independent':
        check(sha(json.dumps(core,sort_keys=True).encode())==lock['simulator_source_tree_sha256'],'simulator source changed')
    if a.phase in ('holdout','stress'):
        manifest=json.loads((HERE/'manifest.json').read_text())
        record=next(x for x in manifest['primary_cases']+manifest['stress_cases'] if x['case']==case)
        check(inputs==record['input_sha256'],'input hash does not match registered stock case')
        check(sha(json.dumps(core,sort_keys=True).encode())==manifest['simulator_source_tree_sha256'],'simulator source differs from registered revision')
        check(all(lock[k]==manifest['baseline_hashes'][k] for k in ('v67_sha256','v68_sha256')),'baseline pins changed in lock')
    os.environ.setdefault('MPLBACKEND','Agg')
    np.random.seed(701613); random.seed(701613)
    nbcls=sim.load_controller(a.version,path=source)
    shadow_path=(repo/'Co_Kaggle/g8/submissions/submission-nb - Version 67.ipynb') if a.shadow67 else None
    if a.shadow67:
        check(a.version==68 and file_sha(shadow_path)==PINS[67],'shadow only applies to pinned V68/V67')
        shadowcls=sim.load_controller(67,path=shadow_path)
    else: shadowcls=None
    from service_capture import ServiceCapture,service_counters
    with sim.simulator_working_directory(data):
        env=load_hybrid_environment(cfg); env.metrics_path=None
        env._occupancy_normalization_constant=125.0
        meta=create_building_meta_data(env,source_cfg.parent); actspec=env.action_spec()
        policy=nbcls(meta,actspec); shadow=shadowcls(meta,actspec) if shadowcls else None
        native=env.get_reward_info_and_response
        rbuf=[]
        def record(*args,**kwargs):
            pair=native(*args,**kwargs); rbuf.append(pair); return pair
        env.get_reward_info_and_response=record
        obs,_=env.reset(); rbuf.clear(); service=ServiceCapture(env)
        actual_start=env.building.current_timestamp.isoformat()
        from terminal import snapshot,zone_state
        terminal_start=snapshot(env)
        if proposal is not None:
            check(actual_start.startswith(proposal['proposed_start'].replace(' ','T')[:13]),'actual independent start differs')
        plant=env.building.simulator.hvac.hot_water_system._heat_source
        check(hasattr(plant,'_current_temperature') and hasattr(plant,'_water_capacity'),'physical audit requires stock gas boiler')
        C=float(plant._water_capacity)*1000.*4180./3.6e6
        phys=dict(inventory_start_K=float(plant._current_temperature),coil_kwh=0.,shell_kwh=0.,
                  inventory_delta_kwh=0.,heat_input_floor_kwh=0.,native_thermal_meter_kwh=0.)
        thermal=[]
        old_thermal=plant.compute_thermal_energy_rate
        def capture_thermal(return_water_temp,outside_temp,total_flow_rate):
            ans=old_thermal(return_water_temp,outside_temp,total_flow_rate)
            thermal.append((float(return_water_temp),float(outside_temp),float(total_flow_rate),float(ans)))
            return ans
        plant.compute_thermal_energy_rate=capture_thermal
        sums=np.zeros(4,dtype=np.float64); energy=meter_mod.SimulatorEnergy()
        occupancy=hashlib.sha256(); actions=hashlib.sha256(); rew_hash=hashlib.sha256(); service_hash=hashlib.sha256()
        roomnames=None; first_shadow_difference=None; terms=('energy','carbon','comfort')
        periods={p:{'occupied_room_steps':0,'cold':0,'hot':0,'worst_cold_K':0.,'worst_hot_K':0.} for p in ('all','opening_hour')}
        room_stats={}; room_opening_stats={}; peaks={'all':{},'opening_hour':{}}; vacant_steps=0; opening_left=0; opened_day=None; openings=0
        zone_tags={}
        with gzip.open(out/'trace.csv.gz','wt',newline='') as fh, gzip.open(out/'room_trace.csv.gz','wt',newline='') as rh, gzip.open(out/'physical_tank.csv.gz','wt',newline='') as ph:
            writer=csv.writer(fh); writer.writerow(['step','utc_end','action_sha256','reward','energy','carbon','comfort','occupied_rooms','cold','hot','worst_cold_K','worst_hot_K','opening_hour'])
            rw=csv.writer(rh); rw.writerow(('step','utc_end','room','occupants','temp_K','heating_K','cooling_K','opening_hour','delivered_airflow_m3_s','delivered_outdoor_m3_s','delivered_reheat_W','delivered_airside_W'))
            tw=csv.writer(ph);tw.writerow(('step','tank_before_K','tank_after_K','command_K','native_ref_before_K','native_command_K','actual_coil_kwh','shell_actual_kwh','inventory_delta_kwh','physical_input_floor_kwh','official_thermal_meter_kwh','meter_difference_kwh','return_K','outdoor_K','water_flow_m3_s','active_gap_ticks','unprotected_active_gap_ticks'))
            for t in range(a.steps):
                tank_before=float(plant._current_temperature);thermal.clear()
                act=sim.validate_action(policy.get_action(obs),actspec)
                b=act['continuous_action'].astype('<f4',copy=False).tobytes()+act['discrete_action'].astype('<i4',copy=False).tobytes()
                ah=hashlib.sha256(b); actions.update(ah.digest())
                if shadow:
                    cp=sim.validate_action(shadow.get_action(obs),actspec)
                    if any(cp[k].tobytes()!=act[k].tobytes() for k in act):
                        first_shadow_difference=t; shadow=None
                service.clear(); obs,rew,done,trunc,_=env.step(act); rew=float(rew); service_data=service.snapshot()
                check((not (done or trunc) or t+1==a.steps) and len(rbuf)==1,f'incomplete or duplicate reward at {t}')
                check(bool(thermal),'missing boiler energy observation')
                # Receipt scorer invokes the same native method; use the last
                # native record for the given solved interval and preserve true
                # measured inventory and physically delivered heat. Shell uses
                # actual average tank, not the command target. No extra reads
                # of the state-mutating supply sensor.
                ret,outside,qflow,native_W=thermal[-1]
                tank_after=float(plant._current_temperature)
                q_coil=sum(v[2] for v in service_data.values())/12000.
                q_shell=float(plant.compute_thermal_dissipation_rate(.5*(tank_before+tank_after),outside))/12000.
                d_inventory=C*(tank_after-tank_before)
                phys_input=max(0.,q_coil+q_shell+d_inventory)
                official=native_W/12000.
                for k,v in zip(('coil_kwh','shell_kwh','inventory_delta_kwh','heat_input_floor_kwh','native_thermal_meter_kwh'),
                               (q_coil,q_shell,d_inventory,phys_input,official)):phys[k]+=v
                guard=getattr(policy,'storage_safety',None)
                prev={} if guard is None else guard.previous or {}
                tw.writerow((t,tank_before,tank_after,float(plant._supply_water_temperature_setpoint),prev.get('reference',tank_before),
                    prev.get('native',float(plant._supply_water_temperature_setpoint)),q_coil,q_shell,d_inventory,phys_input,official,
                    official-phys_input,ret,outside,qflow,0 if guard is None else guard.active_gap_steps,0 if guard is None else guard.unprotected_active_gap_steps))
                info,resp=rbuf.pop()
                parts=sim.weighted_losses(resp.normalized_productivity_regret,resp.normalized_energy_cost,resp.normalized_carbon_emission,env.reward_function.weights)
                row=[parts[k] for k in terms]; check(math.isfinite(rew) and rew<=1e-8 and math.isclose(sum(row),-rew,rel_tol=1e-7,abs_tol=1e-8),f'reward mismatch at {t}')
                sums += np.asarray([rew,*row]); rew_hash.update(struct.pack('!dddd',rew,*row))
                energy.update(info)
                now=env.building.current_timestamp
                stamp=info.end_timestamp.ToJsonString(); occupancy.update(stamp.encode()+b'\0')
                zones=info.zone_reward_infos; zids=sorted(zones)
                if roomnames is None:
                    roomnames=zids; zone_tags={z:z.encode()+b'\0' for z in zids}
                check(zids==roomnames and set(zids)==set(service_data),'room set changed or incomplete actual service')
                day=now.date().isoformat()
                oc=[]; entries=[]; cold=hot=0; wc=wh=0.
                for z in zids:
                    x=zones[z]; n=float(x.average_occupancy); check(n>=0 and math.isfinite(n),'missing occupancy')
                    occupancy.update(zone_tags[z]+struct.pack('!d',n))
                    v=float(x.zone_air_temperature); lo=float(x.heating_setpoint_temperature); hi=float(x.cooling_setpoint_temperature)
                    check(all(map(math.isfinite,(v,lo,hi))) and lo<=hi,'invalid occupied room temperature')
                    entries.append((z,n,v,lo,hi))
                    if n<=0: continue
                    c,h=max(0.,lo-v),max(0.,v-hi); oc.append(z)
                    cold+=c>0; hot+=h>0; wc=max(wc,c); wh=max(wh,h)
                if oc and vacant_steps>=12 and opened_day!=day:
                    opening_left=12; opened_day=day; openings+=1
                vacant_steps=0 if oc else vacant_steps+1
                for p in (['all','opening_hour'] if opening_left else ['all']):
                    d=periods[p]; d['occupied_room_steps']+=len(oc); d['cold']+=cold; d['hot']+=hot
                    d['worst_cold_K']=max(d['worst_cold_K'],wc); d['worst_hot_K']=max(d['worst_hot_K'],wh)
                for z,n,v,lo,hi in entries:
                    svc=service_data[z]; service_hash.update(z.encode()+b'\0'+struct.pack('!dddd',*svc))
                    rw.writerow([t,stamp,z,n,v,lo,hi,int(opening_left>0),*svc])
                    for period, stats in (('all',room_stats),('opening_hour',room_opening_stats)):
                        st=stats.setdefault(z,[0,0,0,0.,0.]); times=peaks[period].setdefault(z,[None,None])
                        if n<=0 or (period=='opening_hour' and not opening_left):continue
                        c,h=max(0.,lo-v),max(0.,v-hi)
                        st[0]+=1;st[1]+=c>0;st[2]+=h>0
                        if c>st[3]:st[3]=c;times[0]={'step':t,'reward_timestamp':stamp}
                        if h>st[4]:st[4]=h;times[1]={'step':t,'reward_timestamp':stamp}
                writer.writerow([t,stamp,ah.hexdigest(),repr(rew),*(repr(q) for q in row),len(oc),cold,hot,repr(wc),repr(wh),int(opening_left>0)])
                opening_left=max(0,opening_left-1)
                if (t+1)%288==0 or t in (0,11):
                    progress={'case':case,'version':a.version,'completed_steps':t+1,'mean_loss_so_far':-float(sums[0]/(t+1)),'seconds':round(time.monotonic()-t0,2)}
                    writeout(out/'progress.json',progress); print(json.dumps(progress),flush=True)
        phys['inventory_end_K']=float(plant._current_temperature)
        phys['inventory_capacity_kwh_per_K']=C
        phys['billing_minus_physical_input_kwh']=phys['native_thermal_meter_kwh']-phys['heat_input_floor_kwh']
        end=env.building.current_timestamp.isoformat()
        terminal_end=snapshot(env); last_rooms=zone_state(info)
        writeout(out/'terminal.json',{'start':terminal_start,'end':terminal_end,'last_rooms':last_rooms,
                   'steps':a.steps,'source_sha256':nbsha,'last_utc':stamp})
        env.close()
    check(file_sha(source)==nbsha,'source changed during run')
    meter=energy.report(); check(None not in meter.values(),'one or more meters missing')
    stats={'version':a.version,'scenario':case,'phase':a.phase,'steps':a.steps,'full_episode':a.steps==N,'mean_reward':float(sums[0]/a.steps),'loss':abs(float(sums[0]/a.steps)),**dict(zip(terms,(float(x/a.steps) for x in sums[1:]))),'kwh':meter,'total_raw_kwh':meter['gas_boiler']+meter['electric_total'],'room_safety':periods,'delivered_service_sha256':service_hash.hexdigest(),'physical_thermal_audit':phys,'rejoin_counters':service_counters(policy),'room_stats_columns':['occupied_room_steps','cold_steps','hot_steps','worst_cold_K','worst_hot_K'],'by_room':room_stats,'by_room_opening_hour':room_opening_stats,'per_room_peak_first_timestamp':peaks,'opening_hour_windows':openings,'action_sha256':actions.hexdigest(),'occupancy_and_time_sha256':occupancy.hexdigest(),'reward_sha256':rew_hash.hexdigest(),'source_sha256':nbsha,'independent_arm':a.arm,'execution_lock_sha256':None if proposal is None else file_sha(a.lock),'patched_config_sha256':None if proposal is None else file_sha(HERE/'config.gin'),'input_sha256':inputs,'simulator_source_tree_sha256':sha(json.dumps(core,sort_keys=True).encode()),'panel_sha256':file_sha(HERE/'panel.json'),'bench_sha256':file_sha(script),'start':actual_start,'end':end,'terminated':bool(done),'truncated':bool(trunc),'time_seconds':round(time.monotonic()-t0,3),'versions':{n:version(n) for n in ('numpy','numba','pandas','gin-config','gymnasium','protobuf','holidays','scipy')},'shadow_67':None if not a.shadow67 else {'notebook_sha256':PINS[67],'all_steps_exact':first_shadow_difference is None,'first_mismatch_zero_based':first_shadow_difference}}
    writeout(out/'receipt.json',stats)
    print(json.dumps({k:stats[k] for k in ['scenario','version','loss','energy','carbon','comfort','shadow_67']}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--case',required=True);p.add_argument('--phase',choices=['dev','holdout','stress','independent'],default='dev');p.add_argument('--version',type=int,choices=[67,68,70,71],required=True);p.add_argument('--notebook',type=Path);p.add_argument('--steps',type=int,default=N);p.add_argument('--shadow67',action='store_true');p.add_argument('--lock',type=Path);p.add_argument('--arm',choices=['v68','cc602','e119']);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); check(0<a.steps<=N,'invalid steps');run(a)
