"""Known FIT exact-occupancy oracle day with real matched simulator continuation."""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import argparse
import hashlib
import json
import math
import random
import sys
import time
from datetime import timedelta
import numpy as np
# Parent's exact PR #309 scorer math and env helpers, not its e119 evaluator.
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from v73_eval import actual_room_names,capture_reward,actual_command_hash,safe_json,stamp
import v73_metrics as M
HERE=Path(__file__).resolve().parent
PROTO='6f6e36522be8d9951b644e1cddf28017c272ccfbee41b5fef40c4fda41f1097d'
PARENT='6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456'
CASES=('tr-count01','tr-count04','tr-count05','tr-count07')
ARMS=('native','disabled','oracle-mask','oracle-lead60','oracle-lead120')
N=1152

def make_plan(index,case):
    rows=M.read(index)['records']
    found=[z for z in rows if z['scenario']['id']==case]
    M.ensure(len(found)==1,'case missing/duplicate')
    reg=found[0];meta=reg['scenario']
    M.ensure(case in CASES and meta['split']=='train' and reg['notebook_sha256']==PARENT,'wrong role/parent')
    path=index.parent/reg['relative_npz']
    M.ensure(M.sha(path)==reg['data_sha256'],'capture hash mismatch')
    M.ensure(N<=meta['steps'] and M.sha(meta['config_path'])==meta['config_sha256']
             and all(M.sha(k)==v for k,v in meta['input_hashes'].items()),'FIT assets changed')
    with np.load(path,allow_pickle=False) as f:
        clock=f['decision_time'].astype('datetime64[m]')
        M.ensure(np.all(np.diff(clock)==np.timedelta64(5,'m')),'archive clock mismatch')
        days=clock.astype('datetime64[D]');start=None
        for d in np.unique(days[1:]):
            if d==days[0] or (d.astype(int)+3)%7>=5:continue
            ix=np.flatnonzero(days==d)
            if len(ix)!=288:continue
            start=int(ix[0]);break
        M.ensure(start is not None and start>0 and start+288+288<N,'need later full continuation day')
        end=start+288
        oracle=f['count_now'][start+1:end+1]
        M.ensure(oracle.shape==(288,len(f['room_names'])) and np.isfinite(oracle).all()
                 and np.all(oracle>=0.) and np.all(oracle==np.rint(oracle)),'invalid day occupancy')
        M.ensure(np.array_equal(oracle,f['count_action'][start-1:end-1]),'oracle interval alignment')
        plan=dict(start=start,end=end,day=str(days[start]),room_names=f['room_names'].tolist(),
                  bins=oracle.astype(int).tolist())
        # Actual full timeline retained in evaluator only. No controller can
        # access these preceding/later labels except explicit same-day plan.
        reference=dict(actual_now=f['count_now'][:N].copy(),actual_action=f['count_action'][:N].copy(),
                       clocks=clock[:N].copy(),action_hashes=f['action_sha'][:N].copy())
    summary=dict(start=start,end=end,weekday=plan['day'],n_bins=288,room_count=len(plan['room_names']),
                day_plan_sha256=M.sha_bytes(json.dumps(plan,sort_keys=True).encode()),
                capture_sha256=reg['data_sha256'],config_sha256=meta['config_sha256'])
    return meta,plan,reference,summary

def render(parent,arm,plan,out):
    M.ensure(M.sha(parent)==PARENT,'wrong corrected parent')
    nb=json.loads(parent.read_bytes());src=''.join(nb['cells'][1]['source'])
    vacancy='''        else:
            self.departures = None
            vacant = np.zeros(n_z, dtype=bool)

        self.ctx_now = bool(now)'''
    vacancy_new='''        else:
            self.departures = None
            vacant = np.zeros(n_z, dtype=bool)
        if hasattr(self, "_oracle_vacant"):
            vacant = self._oracle_vacant(baseline, now, soon, people, empty, eod_off, vacant)

        self.ctx_now = bool(now)'''
    targets='''        low, high = self.targets(baseline, now, soon, readings[2])

        continuous, discrete = baseline._make_idle_actions()'''
    targets_new='''        low, high = self.targets(baseline, now, soon, readings[2])
        if hasattr(self, "_oracle_day_targets"):
            low,high,now,soon=self._oracle_day_targets(baseline,now,soon,readings[2],low,high,current,idle)

        continuous, discrete = baseline._make_idle_actions()'''
    M.ensure(src.count(vacancy)==1 and src.count(targets)==1,'native source anchors changed')
    src=src.replace(vacancy,vacancy_new).replace(targets,targets_new)
    src+='\n\n'+(HERE/'oracle_overlay.py').read_text()
    # The only oracle data given to the policy is the specific fixed-day plan.
    src+=f'\n_ORACLE_ARM = {arm!r}\n_ORACLE_PLAN = {None if arm=="disabled" else plan!r}\n'
    compile(src,'<oracle-day-local>','exec')
    nb['cells'][1]['source']=src.splitlines(keepends=True)
    out.write_text(json.dumps(nb))
    return out

def meter(info):
    dt=(info.end_timestamp.ToDatetime()-info.start_timestamp.ToDatetime()).total_seconds()
    M.ensure(dt==300.,'invalid official meter interval')
    w=dict(fan=sum(float(x.blower_electrical_energy_rate) for x in info.air_handler_reward_infos.values()),
        compressor=sum(abs(float(x.air_conditioning_electrical_energy_rate)) for x in info.air_handler_reward_infos.values()),
        gas=sum(float(x.natural_gas_heating_energy_rate) for x in info.boiler_reward_infos.values()),
        pump=sum(float(x.pump_electrical_energy_rate) for x in info.boiler_reward_infos.values())+
             sum(abs(float(x.pump_electrical_energy_rate)) for x in info.heat_pump_reward_infos.values()),
        ashp=sum(abs(float(x.electricity_heating_energy_rate)) for x in info.heat_pump_reward_infos.values()))
    M.ensure(all(math.isfinite(x) and x>=0. for x in w.values()),'unsupported meter')
    return {k:x*dt/3_600_000. for k,x in w.items()}

def main(args):
    M.ensure(M.sha(HERE/'protocol.json')==PROTO,'protocol changed')
    meta,plan,reference,plan_summary=make_plan(args.fit_index,args.case)
    data=(args.repo/'Co_Kaggle/g8/competition_material/Data').resolve()
    M.ensure(Path(meta['data_root']).resolve()==data,'data root mismatch')
    sys.path[:0]=[str(data),str(args.repo.resolve())]
    if meta['generator_module_dir']:sys.path.insert(0,meta['generator_module_dir'])
    from Co_Kaggle.g8.rl.common import simulator as sim
    from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
    args.out.parent.mkdir(parents=True,exist_ok=True)
    source=args.parent if args.arm=='native' else render(args.parent,args.arm,plan,args.out.with_suffix('.ipynb'))
    M.ensure(M.sha(args.parent)==PARENT,'corrected parent differs')
    cls=sim.load_controller(71,path=source)
    random.seed(meta['seed']);np.random.seed(meta['seed'])
    stats=M.TrajectoryMetrics();segments={s:M.TrajectoryMetrics() for s in ('pre','day','rebound')}
    meters={s:{k:0. for k in ('fan','compressor','gas','pump','ashp')} for s in segments}
    step_receipts=[];room_rows=[];buffer=[];prefix=hashlib.sha256();obsh=hashlib.sha256()
    plan_count_checks=0;action_hash_checks=0;fault_steps=0;outstanding_steps=0;issued_tank_checks=0
    start=time.monotonic()
    with sim.simulator_working_directory(data):
        env=load_hybrid_environment(meta['config_path']);env.metrics_path=None
        try:
            bm=create_building_meta_data(env,Path(meta['building_metadata_dir']));spec=env.action_spec()
            policy=cls(bm,spec);b,names=actual_room_names(policy,meta)
            M.ensure(names==plan['room_names'],'public room order mismatch with plan')
            env.get_reward_info_and_response=capture_reward(env.get_reward_info_and_response,buffer)
            obs,_=env.reset();buffer.clear()
            for t in range(N):
                clock=stamp(env.building.current_timestamp)
                M.ensure(clock==stamp(meta['start'])+timedelta(minutes=5*t),'true step clock mismatch')
                public=b._value(obs,b.fields.get('num_occupants'))
                M.ensure(float(public)==float(reference['actual_now'][t].sum()),'actual public count differs')
                osha=M.sha_bytes(np.asarray(obs).tobytes());obsh.update(bytes.fromhex(osha))
                a=sim.validate_action(policy.get_action(obs),spec)
                ah=actual_command_hash(a)
                if args.arm=='native':
                    M.ensure(ah==reference['action_hashes'][t],'native actuator archive differs')
                    action_hash_checks+=1
                s=policy.storage_safety
                fault_steps+=int(s.fault_latched);outstanding_steps+=int(s.outstanding_unverified)
                if s.previous is not None:
                    measured=float(b._value(obs,b.fields.get('hws_supply_water_temperature_sensor')))
                    command=float(310.+40.*(.5+.5*float(a['continuous_action'][b.water_supply])))
                    M.ensure(abs(float(s.previous['actual'])-measured)<1.e-4 and abs(float(s.previous['issued'])-command)<1.e-4,
                        'actual V71 tank transaction differs from emitted command')
                    issued_tank_checks+=1
                obs,reward,terminated,truncated,_=env.step(a)
                M.ensure(len(buffer)==1 and not (terminated or truncated),'unexpected official reward/termination')
                info,rs=buffer.pop()
                M.ensure(stamp(info.start_timestamp.ToJsonString())==clock+timedelta(minutes=5)
                         and stamp(info.end_timestamp.ToJsonString())==clock+timedelta(minutes=10),'official reward interval mismatch')
                zones={k:(float(v.average_occupancy),float(v.zone_air_temperature),float(v.heating_setpoint_temperature),float(v.cooling_setpoint_temperature)) for k,v in info.zone_reward_infos.items()}
                M.ensure(set(zones)==set(names),'room reward map differs')
                actual=np.array([zones[z][0] for z in names])
                room_rows.append(np.array([zones[z] for z in names],dtype=float))
                M.ensure(np.array_equal(actual,reference['actual_action'][t]),'actual occupancy timeline diverged')
                if plan['start']-1<=t<plan['end']-1:
                    k=t-plan['start']+1
                    M.ensure(np.array_equal(actual,plan['bins'][k]),'actual oracle plan bin differs')
                    plan_count_checks+=1
                terms=sim.weighted_losses(rs.normalized_productivity_regret,rs.normalized_energy_cost,rs.normalized_carbon_emission,env.reward_function.weights)
                M.ensure(math.isclose(float(reward),-M.fsum(terms.values()),abs_tol=1.e-8,rel_tol=1.e-7),'reward formula diverged')
                d=str(env.building.current_timestamp.date());ts=info.end_timestamp.ToJsonString()
                stats.update(t,d,ts,ah,float(reward),terms,zones)
                seg='pre' if t<plan['start'] else ('day' if t<plan['end'] else 'rebound')
                segments[seg].update(t,d,ts,ah,float(reward),terms,zones)
                m=meter(info)
                for k,v in m.items():meters[seg][k]+=v
                if seg=='pre':
                    prefix.update(bytes.fromhex(osha)+bytes.fromhex(ah))
                    prefix.update(np.array([reward]+[terms[k] for k in M.METRIC_KEYS],dtype='<f8').tobytes())
                step_receipts.append(dict(action=ah,observation=osha,
                    storage_fault=bool(s.fault_latched),outstanding=bool(s.outstanding_unverified)))
            M.ensure(plan_count_checks==288,'not all oracle bins verified')
            s=policy.storage_safety;actor=policy.actor
            r=getattr(actor,'response',None);slab=getattr(r,'slab_temp',None)
            terminal=dict(room_min_K=min(v[1] for v in zones.values()),room_max_K=max(v[1] for v in zones.values()),
                room_mean_K=float(np.mean([v[1] for v in zones.values()])),
                slab_mean_K=float(np.mean(slab)) if slab is not None and np.isfinite(slab).all() else None,
                tank_K=b._value(obs,b.fields.get('hws_supply_water_temperature_sensor')),
                scope='Thermal inventory proxy; no marginal energy conversion.')
            diag=getattr(policy,'oracle_statistics',{})
            storage=safe_json(s.report())
        finally:env.close()
    np.savez_compressed(args.out.with_suffix('.private-npz'),rooms=np.stack(room_rows),room_names=np.asarray(names))
    lens={'pre':plan['start'],'day':288,'rebound':N-plan['end']}
    report=stats.report(N)
    segments_out={k:segments[k].report(lens[k]) for k in segments}
    M.write(args.out,safe_json(dict(case=args.case,arm=args.arm,steps=N,prereg_sha256=PROTO,plan=plan_summary,
        notebook_sha256=M.sha(source),prefix_sha256=prefix.hexdigest(),observation_sha256=obsh.hexdigest(),
        actual_plan_count_checks=plan_count_checks,native_archive_action_checks=action_hash_checks,
        actual_label_timeline_verified=True,steps_with_storage_fault=fault_steps,steps_with_outstanding=outstanding_steps,
        issued_tank_checks=issued_tank_checks,oracle_diagnostics=diag,terminal=terminal,
        storage_report=storage,metrics=report,segments=segments_out,meters=meters,
        local_step_receipts=step_receipts,elapsed_s=time.monotonic()-start,
        scope='Actual matched FIT simulator, research-only exact same-day future occupancy. Raw bins, action rows and room data local only.')))
    print(args.case,args.arm,report['loss'],diag,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True);p.add_argument('--fit-index',type=Path,required=True)
    p.add_argument('--parent',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--case',choices=CASES,required=True);p.add_argument('--arm',choices=ARMS,required=True)
    main(p.parse_args())
