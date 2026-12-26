"""Read-only exact replay with metering side channels, known FIT only; no policy edits.
Raw receipts intentionally local. Score/action/observation parity is mandatory.
"""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import argparse,hashlib,math,random,sys,struct,time
from datetime import timedelta
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
PINS={'v72':'0c0436e791a7d23452d10090f223e0c682b53b0923854032c5e9419dbbd69df5',
      'v73':'41093e61a6dc723dc0411dc8e23f5ef6dbe6904d361aa27de71f34a40773140b'}
N=2592;CASE='tr-count01';METERS=('fan','compressor','gas','pump','ashp')
PHYSICAL=('raw_kwh','raw_usd','raw_carbon_kg','weighted_energy','weighted_carbon','gas_flow_kwh','gas_tank_loss_kwh','gas_stored_kwh','gas_floor_kwh')
# 12 action-decoder categories, kept normalized where physical scales are not guaranteed.
COMMAND=('AHU_on','AHU_SAT_K','AHU_pressure_norm','AHU_recirc_fraction','HWS_on','HWS_supply_K','HWS_pressure_norm')
STATE=('tank_K','public_now','public_soon','public_headcount','outside_K','storage_modified','native_reference_K','native_target_K','storage_gap_K','storage_fault','outstanding')

def main(args):
    sys.path.insert(0,str(args.prior_source))
    from benchmark import inputs,meter
    from v73_eval import actual_room_names,capture_reward,actual_command_hash,stamp,storage_snapshot
    import v73_metrics as M
    meta,ref,pins=inputs(args.fit_index,CASE)
    old=M.read(args.receipts/f'result-{CASE}-{args.arm}.json');M.ensure(old['source_pins']==pins and old['steps']==N,'retained FIT receipt mismatch')
    oldrows=old['local_step_receipts']
    data=(args.repo/'Co_Kaggle/g8/competition_material/Data').resolve()
    M.ensure(Path(meta['data_root']).resolve()==data,'data root mismatch')
    sys.path[:0]=[str(data),str(args.repo.resolve())]
    if meta['generator_module_dir']:sys.path.insert(0,meta['generator_module_dir'])
    from Co_Kaggle.g8.rl.common import simulator as sim
    from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
    from smart_buildings.smart_control.utils import conversion_utils,constants
    from smart_buildings.smart_control.simulator.boiler import Boiler
    from smart_buildings.smart_control.simulator.vav import Vav
    source=args.v72 if args.arm=='v72' else args.v73
    M.ensure(M.sha(source)==PINS[args.arm]==old['notebook_sha256'],'exact notebook source mismatch')
    cls=sim.load_controller(71,path=source)
    # Use class methods with original arguments and exact original return. Read only
    # side channels; target wrappers record in external lists, never actor state.
    leaf=cls.get_action.__globals__['AdaptiveBuildingActor'];target_events=[];plant_events=[];coil_events=[]
    orig_targets=leaf.targets
    def recorded_targets(self,*aa,**kw):
        x=orig_targets(self,*aa,**kw);target_events.append((id(self),'native',np.array(x[0],copy=True),np.array(x[1],copy=True),None,None));return x
    leaf.targets=recorded_targets
    original_plan=getattr(leaf,'_v73_plan_targets',None)
    if original_plan:
        def recorded_plan(self,b,now,soon,people,lo,hi,current,idle):
            x=original_plan(self,b,now,soon,people,lo,hi,current,idle)
            target_events.append((id(self),'plan',np.array(x[0],copy=True),np.array(x[1],copy=True),np.array(lo,copy=True),np.array(hi,copy=True)))
            return x
        leaf._v73_plan_targets=recorded_plan
    original_boiler=Boiler.compute_thermal_energy_rate
    def recorded_boiler(self,return_water_temp,outside_temp,total_flow_rate):
        p=original_boiler(self,return_water_temp,outside_temp,total_flow_rate)
        supply=max(self._supply_water_temperature_setpoint,return_water_temp)
        flow=constants.WATER_HEAT_CAPACITY*constants.WATER_DENSITY*total_flow_rate*(supply-return_water_temp)
        tankloss=self.compute_thermal_dissipation_rate(supply,outside_temp)
        stored=(constants.WATER_HEAT_CAPACITY*constants.WATER_DENSITY*self._water_capacity*self._step_tank_temperature_change/self._last_step_duration.total_seconds()) if self._last_step_duration.total_seconds()>0 else 0.
        floor=max(0.,-(flow+tankloss+stored));M.ensure(math.isclose(float(p),flow+tankloss+stored+floor,abs_tol=1.e-7,rel_tol=0.),'boiler decomposition differs')
        plant_events.append((float(p),float(flow),float(tankloss),float(stored),float(floor),float(supply),float(return_water_temp),float(total_flow_rate)))
        return p
    Boiler.compute_thermal_energy_rate=recorded_boiler
    original_coil=Vav.compute_reheat_energy_rate
    def recorded_coil(self,supply_air_temp,input_water_temp):
        p=original_coil(self,supply_air_temp,input_water_temp)
        coil_events.append((str(self.device_id()),float(p),float(self.flow_rate_demand),float(supply_air_temp),float(input_water_temp)))
        return p
    Vav.compute_reheat_energy_rate=recorded_coil
    random.seed(meta['seed']);np.random.seed(meta['seed']);stats=M.TrajectoryMetrics();buffer=[];ar={};start=time.monotonic()
    def add(k,v):ar.setdefault(k,[]).append(v)
    with sim.simulator_working_directory(data):
        env=load_hybrid_environment(meta['config_path']);env.metrics_path=None
        try:
            bm=create_building_meta_data(env,Path(meta['building_metadata_dir']));spec=env.action_spec();policy=cls(bm,spec);b,names=actual_room_names(policy,meta)
            M.ensure(names==ref['rooms'] and b.ahu_count==1 and len(b.ahus)==1,'unsupported geometry mapping')
            ah=b.ahus[0];zones=ah['zones'];vc=[z['valve'] for z in zones];dc=[z['damper'] for z in zones]
            rev={i:k for k,i in b.fields.items()};device_names=[rev[z['temperature']].split('_zone_air_temperature_sensor')[0] for z in zones]
            env.get_reward_info_and_response=capture_reward(env.get_reward_info_and_response,buffer)
            obs,_=env.reset();buffer.clear();rf=env.reward_function;weights=rf.weights;w=math.fsum(weights.values());ce=rf._electricity_energy_cost;cg=rf._natural_gas_energy_cost
            metadata=dict(weight=weights,max_normalization_electricity_W=float(rf._max_electricity_rate),max_normalization_gas_W=float(rf._max_natural_gas_rate),command_names=list(COMMAND),state_names=list(STATE),meter_names=list(METERS),source_pins=pins)
            for t in range(N):
                clock=stamp(env.building.current_timestamp);M.ensure(clock==stamp(meta['start'])+timedelta(minutes=5*t),'true step mismatch')
                M.ensure(M.sha_bytes(np.asarray(obs).tobytes())==oldrows[t]['observation'],'replay observation mismatch')
                target_events.clear();plant_events.clear();coil_events.clear()
                a=sim.validate_action(policy.get_action(obs),spec);h=actual_command_hash(a);M.ensure(h==oldrows[t]['action'],'replay action mismatch')
                actor=policy.actor;c=a['continuous_action'];d=a['discrete_action'];snap=storage_snapshot(policy,b,obs,a);s=policy.storage_safety
                native=[e for e in target_events if e[0]==id(actor) and e[1]=='native'];plan=[e for e in target_events if e[0]==id(actor) and e[1]=='plan'];nan=np.full(len(names),np.nan)
                nl,nh=(native[-1][2:4] if native else (nan,nan));pl,ph=plan[-1][2:4] if plan else (nl,nh)
                if plan:M.ensure(np.array_equal(nl,plan[-1][4]) and np.array_equal(nh,plan[-1][5]),'selected native target mismatch')
                M.ensure((int(np.count_nonzero(((pl!=nl)|(ph!=nh))&np.isfinite(nl)&np.isfinite(nh)))==oldrows[t]['planner_targets'] or oldrows[t]['planner_targets']==0 and not plan),'planned target scope differs')
                dd=getattr(policy.actor,'_v73_planner_diag',{});M.ensure(int(dd.get('recovery_target_rooms',0))==0,'unexpected pre-recovery target change')
                read=lambda k:float(b._value(obs,b.fields.get(k)))
                now,soon,people=(read(k) for k in ('comfort_mode_now','comfort_mode_soon','num_occupants'))
                outside=float(b._value(obs,ah['outdoor']));
                q=policy.get_planning_intent() if args.arm=='v73' else None
                command=(int(d[ah['run']]),295.+10.*float(c[ah['supply']]),float(c[ah['pressure']]),.5*(float(c[ah['recirc']])+1.),int(d[b.water_run]),330.+20.*float(c[b.water_supply]),float(c[b.water_pressure]))
                state=(snap['physical_tank_K'],now,soon,people,outside,float(snap['modified']),snap.get('reference_K'),snap['native_target_K'],snap['actual_reference_gap_K'],float(s.fault_latched),float(s.outstanding_unverified))
                add('cont',c.copy());add('disc',d.copy());add('command',command);add('state',state);add('native_low',nl);add('native_high',nh);add('planned_low',pl);add('planned_high',ph);add('tight_target',oldrows[t]['planner_targets']);add('urgency',q['urgency'] if q else nan)
                add('damper',(c[dc]+1.)*.5);add('valve',(c[vc]+1.)*.5);add('effective_water_cmd_proxy',((c[vc]+1.)*.5)*math.sqrt(max(0.,(command[6]+1.)*.5))*command[4]);
                obs,reward,terminated,truncated,_=env.step(a);M.ensure(len(buffer)==1 and not (terminated or truncated),'unexpected official reward')
                info,rs=buffer.pop();M.ensure(stamp(info.start_timestamp.ToJsonString())==clock+timedelta(minutes=5) and stamp(info.end_timestamp.ToJsonString())==clock+timedelta(minutes=10),'official reward interval mismatch')
                zones_reward={k:(float(v.average_occupancy),float(v.zone_air_temperature),float(v.heating_setpoint_temperature),float(v.cooling_setpoint_temperature)) for k,v in info.zone_reward_infos.items()};actual=np.array([zones_reward[z][0] for z in names])
                M.ensure(np.array_equal(actual,ref['reward_count'][t]) and people==float(ref['aggregate'][t]),'actual evaluation occupancy timeline diverged')
                st=conversion_utils.proto_to_pandas_timestamp(info.start_timestamp);et=conversion_utils.proto_to_pandas_timestamp(info.end_timestamp)
                terms=sim.weighted_losses(rs.normalized_productivity_regret,rs.normalized_energy_cost,rs.normalized_carbon_emission,weights);stats.update(t,str(env.building.current_timestamp.date()),info.end_timestamp.ToJsonString(),h,float(reward),terms,zones_reward)
                kwh=meter(info);m=np.array([kwh[k] for k in METERS],float);power=m*12000.
                maxcost=ce.cost(st,et,rf._max_electricity_rate)+cg.cost(st,et,rf._max_natural_gas_rate)
                maxcarbon=ce.carbon(st,et,rf._max_electricity_rate)+cg.carbon(st,et,rf._max_natural_gas_rate)
                usd=np.array([(cg if k=='gas' else ce).cost(st,et,p) for k,p in zip(METERS,power)],float)
                carbon=np.array([(cg if k=='gas' else ce).carbon(st,et,p) for k,p in zip(METERS,power)],float)
                ecoef=weights['energy_cost_weight']/w/maxcost;ccoef=weights['carbon_emission_weight']/w/maxcarbon
                M.ensure(math.isclose(math.fsum(usd)*ecoef,terms['energy'],abs_tol=2.e-8,rel_tol=2.e-7) and math.isclose(math.fsum(carbon)*ccoef,terms['carbon'],abs_tol=2.e-8,rel_tol=2.e-7),'weighted by-meter scoring decomposition differs')
                gasW=float(power[2]);matching=[x for x in plant_events if math.isclose(x[0],gasW,abs_tol=.012,rel_tol=3.e-7)];M.ensure(len(matching)>=1,'boiler physical meter capture not matched')
                plant=np.array(matching[-1][1:],float);add('plant',plant);add('plant_calls',len(plant_events));
                # Coils called as inputs to the solver, each actual room in the reward map.
                # Multiple calls with different inputs are rejected rather than conflating heat.
                cevents={r:[] for r in device_names}
                for x in coil_events:
                    if x[0] in cevents:cevents[x[0]].append(x[1:])
                M.ensure(all(len(x)==1 for x in cevents.values()),'unique per-room physical coil side channel missing/multiple')
                coils=np.array([cevents[r][0] for r in device_names],float);add('coil',coils)
                add('meter',m);add('usd',usd);add('carbon_kg',carbon);add('weighted_e',usd*ecoef);add('weighted_c',carbon*ccoef);add('coef_e',ecoef);add('coef_c',ccoef)
                add('unit_price',np.array([ce.cost(st,et,12000.),cg.cost(st,et,12000.)]));add('unit_carbon',np.array([ce.carbon(st,et,12000.),cg.carbon(st,et,12000.)]));
                add('terms',np.array([terms[k] for k in ('energy','carbon','comfort')]));add('hour',st.hour);add('day',str(st.date()));add('workday',bool(conversion_utils.is_work_day(st)));add('rooms',np.array([zones_reward[r] for r in names]));
                add('room_flow_m3s',np.array([info.zone_reward_infos[r].air_flow_rate for r in names]));add('flow_reheat_balance_W_residual',float(plant[0]-coils[:,0].sum()));
                if (t+1)%864==0:print(args.arm,t+1,flush=True)
            re=stats.report(N);M.ensure(re==old['metrics'],'original full reward and actual comfort receipt mismatch')
            M.ensure(all(math.isclose(math.fsum(np.asarray(ar['meter'])[:,i]),old['meters'][k],rel_tol=0.,abs_tol=1.e-8) for i,k in enumerate(METERS)),'actual meter sum mismatch')
            metadata.update(source=PINS[args.arm],arm=args.arm,actual_receipt=M.sha(args.receipts/f'result-{CASE}-{args.arm}.json'),action_sha256=re['action_sha256'],reward_sha256=re['reward_sha256'],exact_obs_actions_rewards_meters=True,configuration_case=CASE,steps=N,elapsed_s=time.monotonic()-start)
        finally:env.close()
    # Raw side channels not publishable, only aggregate produced by a separate script.
    np.savez_compressed(args.out.with_suffix('.private-npz.npz'),**{k:np.asarray(v,dtype=float) if k=='state' else np.asarray(v) for k,v in ar.items()})
    M.write(args.out,metadata);print('exact replay complete',args.arm,metadata['elapsed_s'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('repo','prior-source','fit-index','receipts','v72','v73','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--arm',choices=tuple(PINS),required=True);main(p.parse_args())
