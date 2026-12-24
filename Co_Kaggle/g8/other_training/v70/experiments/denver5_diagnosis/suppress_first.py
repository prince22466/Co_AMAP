"""Reproduce the two archived Denver5 trajectories through both peak windows.

Evaluator-only hooks capture actual VAV output (watts and supplied K), the
native and final water command, and controller observable state. No private
state is fed to the policy. Each action and native reward row must match the
frozen 8640-step archive prefix exactly.
"""
import argparse, csv, gzip, hashlib, json, math, os, random, struct, sys, time
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import numpy as np
SCENARIO="building_train_5/denver_3"
ROOMS=('room_58','room_70')
WINDOWS=((650,1200),(3950,4370))
def file_sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(act):
    b=act['continuous_action'].astype('<f4',copy=False).tobytes()+act['discrete_action'].astype('<i4',copy=False).tobytes()
    return hashlib.sha256(b).hexdigest()
def cast(x):return None if x is None or not math.isfinite(float(x)) else float(x)
def check(ok,m): 
    if not ok: raise ValueError(m)
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--repo',type=Path,required=True);p.add_argument('--notebook',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=4370);p.add_argument("--baseline",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    rec=json.loads((a.archive/'receipt.json').read_text());check(rec['scenario']==SCENARIO and rec['steps']==8640 and rec['source_sha256']==file_sha(a.notebook),'invalid source identity')
    with gzip.open(a.archive/'trace.csv.gz','rt') as f:original=list(csv.DictReader(f))
    b68=json.loads((a.baseline/'receipt.json').read_text())
    with gzip.open(a.baseline/'trace.csv.gz','rt') as f:std=list(csv.DictReader(f))
    check(rec['version']==70 and b68['version']==68 and rec['scenario']==b68['scenario'],'suppression is diagnostic V70 only')
    data=a.repo/'Co_Kaggle/g8/competition_material/Data'
    cfg=data/'smart_buildings/training_scenarios'/SCENARIO/'config.gin'
    check(rec['input_sha256'][str(cfg.relative_to(data))]==file_sha(cfg),'config mismatch')
    sys.path[:0]=[str(a.repo),str(data),str(a.repo/'Co_Kaggle/g8/rl/p24')]
    from Co_Kaggle.g8.rl.common import simulator as sim
    from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data
    from smart_buildings.smart_control.simulator.vav import Vav
    from energy_meter import SimulatorEnergy
    random.seed(701613);np.random.seed(701613)
    nbcls=sim.load_controller(rec['version'],path=a.notebook)
    with sim.simulator_working_directory(data):
        env=load_hybrid_environment(cfg);env.metrics_path=None;env._occupancy_normalization_constant=125.
        meta=create_building_meta_data(env,cfg.parent);spec=env.action_spec();policy=nbcls(meta,spec)
        hvac=env.building.simulator.hvac; hws=hvac.hot_water_system; plant=hws._heat_source
        key_to_vav={}
        for room in ROOMS:
            if room in hvac.vavs:key_to_vav[room]=hvac.vavs[room]
            else:key_to_vav[room]=hvac.vavs[room.replace('room_','VAV_')]
        room_map={k:v.air_handler.device_id() for k,v in key_to_vav.items()}
        indices=[]
        for unit in policy.baseline.ahus:
            for z in unit['zones']:
                indices.append(z['temperature'])
        actor_offsets={}
        for room,v in key_to_vav.items():
            tidx=policy.baseline.fields[v.device_id()+'_zone_air_temperature_sensor']
            actor_offsets[room]=indices.index(tidx)
        rev={i:k for k,i in policy.baseline.fields.items()}
        cfields=[];dfields=[]
        for device,name in env._device_action_tuples:
            (dfields if 'run_command' in name else cfields).append(str(device)+'_'+str(name))
        native_reward=env.get_reward_info_and_response
        rbuf=[]; vbuf={}; wbuf={};stepctx={'t':-1}; same_native={}; counters={'before_658_exact':0,'after_658_action_exact68':0,'after_658_reward_exact68':0,'overrides_suppressed':0}; first_after=None
        def reward(*args,**kwargs):
            rr=native_reward(*args,**kwargs);rbuf.append(rr);return rr
        env.get_reward_info_and_response=reward
        for room,v in key_to_vav.items():
            fn=v.compute_reheat_energy_rate
            def output(*args,_fn=fn,_room=room,_v=v,**kwargs):
                supply,water = args[:2] if len(args)>=2 else (kwargs['supply_air_temp'],kwargs['input_water_temp'])
                ans=_fn(*args,**kwargs)
                vbuf[_room]={'solver_input_zone_K':float(_v.zone_air_temperature),'actual_supply_K':float(supply),'actual_input_coil_water_K':float(water),'reheat_W':float(ans),'plant_current_K_after_output':float(plant._current_temperature),'air_m3_s':float(_v.flow_rate_demand), 'water_m3_s':float(_v._reheat_flow_rate()),'damper_setting':float(_v.damper_setting),'valve_setting':float(_v.reheat_valve_setting)}
                return ans
            v.compute_reheat_energy_rate=output
        simulator=env.building.simulator
        solver_native=simulator.finite_differences_timestep
        # The flexible solver determines delivered airside energy after its
        # implicit thermal solve and before convection; reproduce that very
        # diagnostic dot product from the settled arrays once, without another
        # simulator call or any write to those arrays.
        def solver(*args,**kw):
            ans=solver_native(*args,**kw)
            c,tin=kw.get('air_side_conductance'),kw.get('supply_temperature')
            if c is not None and tin is not None:
                q=c*(tin-simulator._air_side_sensed.T @ simulator.building.temp.reshape(-1))
                for room,v in key_to_vav.items():
                    col=simulator._coupled_vavs.index(v.device_id())
                    vbuf[room]['delivered_air_W']=float(q[col])
                    vbuf[room]['delivered_zone_W']=float(q[col])+ (vbuf[room]['reheat_W'] if vbuf[room]['damper_setting']>0 else 0.)
            return ans
        simulator.finite_differences_timestep=solver
        # The two original method implementations run exactly once; record
        # the same-state V68 answer inside the V70 override when available.
        ac=policy.actor
        owners=[k for k in type(ac).mro() if '_water_supply_command' in k.__dict__]
        for j,owner in enumerate(owners):
            old=owner.__dict__['_water_supply_command']
            def hook(*arg,_old=old,_j=j,**kw):
                result=_old(*arg,**kw)
                self,b,peak,outdoor,temp,tank,now,soon=arg
                if _j==1:same_native['result']=result
                if _j==0 and 658<=stepctx['t']<=851 and 'result' in same_native and result!=same_native['result']:
                    counters['overrides_suppressed']+=1
                    self.tank_hold_steps-=1
                    result=same_native['result']
                wbuf[str(_j)]={'returned_K':330.+20.*result,'sensed_tank_K':float(tank),'peak_effective_valve':float(peak),'now':bool(now),'soon':bool(soon),'hod':cast(self.ctx_hod),'empty':bool(self.ctx_empty),'eod_off':bool(self.ctx_eod_off),'schedule_hours':cast(self.hours_until_next_occupancy),'heated_steps_ago':self.heated_steps_ago,'previous_tank_K':cast(self.previous_tank),'previous_cmd_K':cast(self.last_tank_cmd),'boiler_armed':bool(self.boiler_armed),'min_outdoor_K':float(min(outdoor)),'min_room_K':float(min(temp))}
                return result
            setattr(owner,'_water_supply_command',hook)
        mapping={'ahu_rooms':meta['ahu_zone_assignments'],'room_map':room_map,'actor_offsets':actor_offsets,'cfields':cfields,'dfields':dfields,'water_override_classes':[k.__name__ for k in owners]}
        (a.out/'mapping.json').write_text(json.dumps(mapping,indent=2,sort_keys=True))
        obs,_=env.reset();rbuf.clear(); vbuf.clear();wbuf.clear()
        check(rec['start']==env.building.current_timestamp.isoformat(),'start mismatch')
        meter=SimulatorEnergy(); t0=time.monotonic()
        with (a.out/'rows.jsonl').open('x') as out:
            for t,prev in enumerate(original[:a.steps]):
                old_tank=float(plant._current_temperature);old_decisions=dict(ac.decisions)
                vbuf.clear();wbuf.clear()
                stepctx['t']=t; same_native.clear()
                act=sim.validate_action(policy.get_action(obs),spec)
                ad=digest(act); same70=ad==prev['action_sha256'];same68=ad==std[t]['action_sha256']
                check(t>=658 or same70,f'pre-intervention action mismatch step{t}')
                if t>=658:
                    counters['after_658_action_exact68']+=same68
                    if not same68 and first_after is None:first_after=t
                state=obs.copy()
                obs,rew,done,trunc,_=env.step(act);check(not done and not trunc and len(rbuf)==1,f'step mismatch at {t}')
                info,resp=rbuf.pop()
                losses=sim.weighted_losses(resp.normalized_productivity_regret,resp.normalized_energy_cost,resp.normalized_carbon_emission,env.reward_function.weights)
                s70=float(rew)==float(prev['reward']) and all(float(prev[k])==losses[k] for k in ('energy','carbon','comfort'))
                s68=float(rew)==float(std[t]['reward']) and all(float(std[t][k])==losses[k] for k in ('energy','carbon','comfort'))
                check(info.end_timestamp.ToJsonString()==prev['utc_end'] and (t>=658 or s70),f'reward/time mismatch at {t}')
                if t<658:counters['before_658_exact']+=1
                else:counters['after_658_reward_exact68']+=s68
                meter.update(info)
                # small always-on tank and target-room traces, full action/state
                # only in predefined windows. No additional policy calls.
                row={'step':t,'end':prev['utc_end'],'native_clock':env.building.current_timestamp.isoformat(),'action_digest':ad,'matches_action68':same68,'matches_action70':same70,'matches_reward68':s68,'matches_reward70':s70,'loss':-float(rew),'parts':losses,
                     'water':wbuf,'tank_before_K':old_tank,'tank_after_K':float(plant._current_temperature),'tank_delta_model_K':float(plant._step_tank_temperature_change),
                     'actual_water_setpoint_K':float(plant._supply_water_temperature_setpoint),'actual_total_water_flow_m3_s':float(hws.total_flow_rate),
                     'actor_hold_steps':int(getattr(ac,'tank_hold_steps',0)),
                     'actual_room':{r:{'K':float(info.zone_reward_infos[r].zone_air_temperature),'n':float(info.zone_reward_infos[r].average_occupancy),'lo':float(info.zone_reward_infos[r].heating_setpoint_temperature),'hi':float(info.zone_reward_infos[r].cooling_setpoint_temperature),'ahu':room_map[r],**vbuf.get(r,{})} for r in ROOMS}}
                if any(lo<=t<hi for lo,hi in WINDOWS):
                    row.update(cmd_continuous=act['continuous_action'].tolist(),cmd_discrete=act['discrete_action'].tolist(),actor_state={r:{k:cast(getattr(ac.response,k)[idx]) for k in ('gain','memory','last_delta') if hasattr(ac.response,k) and np.ndim(getattr(ac.response,k))>0} for r,idx in actor_offsets.items()},
                                actor_pending={r:[float(ac.response.pending[0][idx]),float(ac.response.pending[1][idx])] for r,idx in actor_offsets.items()},
                                new_decisions={k:int(n-old_decisions.get(k,0)) for k,n in ac.decisions.items() if n!=old_decisions.get(k,0)},
                                gateway_context={k:float(state[i]) for k,i in policy.baseline.fields.items() if i is not None and (k in ('comfort_mode_now','comfort_mode_soon','num_occupants') or 'timestamp' in k)},
                                all_room_temps={r:float(z.zone_air_temperature) for r,z in info.zone_reward_infos.items()})
                out.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
                if (t+1)%144==0 or t+1==a.steps:out.flush();print(json.dumps({'step':t+1,'version':rec['version'],'elapsed':round(time.monotonic()-t0,2),'counts':counters}),flush=True)
        env.close()
        (a.out/'receipt.json').write_text(json.dumps({'scenario':SCENARIO,'version':rec['version'],'steps':a.steps,'diagnostic_intervention':'V70 water command returns native same-state result ONLY at t658–851, all other decisions unmodified; never evaluate as a real controller', 'counters':counters,'first_post_suppression_action_diff_vs68':first_after,'archive_receipt_sha256':file_sha(a.archive/'receipt.json'),'archive_trace_sha256':file_sha(a.archive/'trace.csv.gz'),'notebook_sha256':file_sha(a.notebook),'source_sha256':file_sha(Path(__file__)),'raw_meter':meter.report(),'windows':WINDOWS,'room_map':room_map,'note':'No private diagnostic information is used by controller; evaluation prefix only.'},indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
