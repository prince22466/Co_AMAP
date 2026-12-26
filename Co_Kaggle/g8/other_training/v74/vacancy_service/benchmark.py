"""Known FIT paired engineering benchmark for causal V73, no runtime oracle."""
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
from v73_eval import actual_room_names,capture_reward,actual_command_hash,safe_json,stamp
import v73_metrics as M
HERE=Path(__file__).resolve().parent
PROTO='e5382204dc64450a56b93bfe015286189b962ba8c11b2a6b62392d8b8c31687b'
SOFT='4fcb00bdb3277d3efac42848b49a3fd27f2d34ca32125049903348a416db6d5b'
V71='6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456'
V72='0c0436e791a7d23452d10090f223e0c682b53b0923854032c5e9419dbbd69df5'
CASES=tuple('tr-count%02d'%i for i in range(1,10))
ARMS=('v71','v72','v73','disabled','vacancy','physical')
N=2592
def inputs(index,case):
    rows=M.read(index)['records'];r=next(x for x in rows if x['scenario']['id']==case);meta=r['scenario']
    M.ensure(case in CASES and meta['split']=='train' and r['notebook_sha256']==V71,'wrong role/parent')
    path=index.parent/r['relative_npz']
    M.ensure(M.sha(path)==r['data_sha256'] and N<=meta['steps'] and M.sha(meta['config_path'])==meta['config_sha256']
             and all(M.sha(k)==v for k,v in meta['input_hashes'].items()),'FIT assets changed')
    # Stored room truth is held outside agent/policy, strictly evaluation
    # after choosing each actual legal action. No notebook oracle data.
    with np.load(path,allow_pickle=False) as f:
        clk=f['decision_time'][:N].astype('datetime64[m]')
        M.ensure(np.all(np.diff(clk)==np.timedelta64(5,'m')),'archive clock mismatch')
        ref=dict(aggregate=f['count_now'][:N].sum(axis=1).copy(),reward_count=f['count_action'][:N].copy(),current_count=f['count_now'][:N].copy(),
                 rooms=f['room_names'].tolist(),native_action=f['action_sha'][:N].copy())
    return meta,ref,dict(capture_sha256=r['data_sha256'],config_sha256=meta['config_sha256'])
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
def occupancy_record(actor,b,ref,t):
    # Evaluator only: factual archived occupancy labels joined after choosing action.
    diag=getattr(actor,'_v72_last',None)
    if not diag:return None
    d=diag.get('prediction')
    n=len(ref['rooms'])
    def v(x,default=np.nan):
        y=np.asarray(x,float)
        return y if y.shape==(n,) else np.full(n,default)
    raw=v(diag.get('v74_original_vacant',diag.get('vacant')),0.)
    actual=v(diag.get('vacant'),0.)
    d=d if isinstance(d,dict) else {}
    pmin=np.minimum(v(d.get('vacancy_now')),v(d.get('vacancy_action')))
    cp=d.get('count_prediction')
    c=cp.get('current') if isinstance(cp,dict) else None
    dist=np.asarray(c.get('distribution'),float) if isinstance(c,dict) and c.get('supported') else np.empty((0,0))
    pcount=dist[:,0] if dist.ndim==2 and dist.shape[0]==n and dist.shape[1]>=1 else np.full(n,np.nan)
    r=actor.response
    ct=getattr(r,'_v72_predict_contract',None) or {}
    y=np.asarray(ref['reward_count'][t])
    # "count_now" actual per room is attached by inputs below, not fed to policy.
    y0=np.asarray(ref['current_count'][t])
    lo,hi=b.comfort
    cur=v(ct.get('cur'));idle=v(ct.get('idle'));meas=v(getattr(r,'last',None))
    mem=v(getattr(r,'memory',None));sig=v(getattr(r,'sigma',None));nxt=idle+mem*(idle-cur)
    low_margin=np.minimum.reduce([meas,cur,idle,nxt])-lo-2*sig
    high_margin=hi-np.maximum.reduce([meas,cur,idle,nxt])-2*sig
    return np.stack([np.full(n,t),raw,actual,pmin,pcount,y0,y,low_margin,high_margin,v(d.get('admission_score')),cur,idle,meas],axis=1)
def main(args):
    M.ensure(M.sha(HERE/'protocol.json')==PROTO and M.sha(HERE/'soft_protocol.json')==SOFT,'registration differs')
    M.ensure(M.sha(HERE/'protocol_vacancy.json')=='075dfb23a436bd28f7efa4cf2e75c1bfbf39ef63a7796c416eeff77f33531a64','vacancy preregistration differs')
    meta,ref,pins=inputs(args.fit_index,args.case)
    data=(args.repo/'Co_Kaggle/g8/competition_material/Data').resolve()
    M.ensure(Path(meta['data_root']).resolve()==data,'data root mismatch')
    sys.path[:0]=[str(data),str(args.repo.resolve())]
    if meta['generator_module_dir']:sys.path.insert(0,meta['generator_module_dir'])
    from Co_Kaggle.g8.rl.common import simulator as sim
    from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
    source=args.v71 if args.arm=='v71' else args.v72 if args.arm=='v72' else HERE/'disabled.ipynb' if args.arm=='disabled' else HERE/'submission-nb - Version 73.ipynb' if args.arm=='v73' else HERE/(args.arm+'.ipynb')
    pin=V71 if args.arm=='v71' else V72 if args.arm=='v72' else M.read(source.with_suffix('.build.json'))['notebook_sha256']
    M.ensure(M.sha(source)==pin,'controller hash differs')
    cls=sim.load_controller(71,path=source)
    if args.matched_from is not None:
        assert args.arm=='physical' and args.case=='tr-count04' and args.matched_from==2328
        ns=cls.get_action.__globals__; A=ns['AdaptiveBuildingActor']; vacancy=A._v72_predict_vacant
        def shadow(self,*a,**kw):
            result=vacancy(self,*a,**kw)
            if self._v74_diagnostic_shadow:
                q=self._v72_last; raw=q['v74_original_vacant']; q['vacant']=raw.copy(); q['reason']='learned_direct' if np.any(raw!=result) else q['reason']; return raw
            return result
        A._v72_predict_vacant=shadow
        if args.matched_reference is None:raise ValueError('matched diagnostic requires exact V73 receipt')
        prior=M.read(args.matched_reference)
    random.seed(meta['seed']);np.random.seed(meta['seed'])
    stats=M.TrajectoryMetrics()
    meters={k:0. for k in ('fan','compressor','gas','pump','ashp')}
    step_receipts=[];room_rows=[];risk_rows=[];buffer=[];obsh=hashlib.sha256();action_history=[]
    action_hash_checks=0;fault_steps=0;outstanding_steps=0;issued_tank_checks=0;history_checks=0;history_previous_checks=0
    intent_supported=0;intent_positive=0;intent_days=0;active_target_steps=0;first_intent=None
    start=time.monotonic()
    with sim.simulator_working_directory(data):
        env=load_hybrid_environment(meta['config_path']);env.metrics_path=None
        try:
            bm=create_building_meta_data(env,Path(meta['building_metadata_dir']));spec=env.action_spec()
            policy=cls(bm,spec);b,names=actual_room_names(policy,meta)
            M.ensure(names==ref['rooms'],'public room order mismatch with evaluator')
            env.get_reward_info_and_response=capture_reward(env.get_reward_info_and_response,buffer)
            obs,_=env.reset();buffer.clear()
            for t in range(N):
                clock=stamp(env.building.current_timestamp)
                M.ensure(clock==stamp(meta['start'])+timedelta(minutes=5*t),'true step clock mismatch')
                osha=M.sha_bytes(np.asarray(obs).tobytes());obsh.update(bytes.fromhex(osha))
                if args.matched_from is not None:policy.actor._v74_diagnostic_shadow=t<args.matched_from
                a=sim.validate_action(policy.get_action(obs),spec)
                ah=actual_command_hash(a)
                if args.matched_from is not None and t<args.matched_from:
                    M.ensure(ah==prior['local_step_receipts'][t]['action'] and osha==prior['local_step_receipts'][t]['observation'],'matched-state prefix diverged');action_hash_checks+=1
                if args.arm=='v71':
                    M.ensure(ah==ref['native_action'][t],'native actuator archive differs');action_hash_checks+=1
                chosen=policy.actor
                action_history.append((a['continuous_action'].copy(),a['discrete_action'].copy()));action_history=action_history[-2:]
                if args.arm!='v71':
                    h=getattr(chosen,'_v72_history',[])
                    if h:
                        M.ensure(all(np.array_equal(x,y) for x,y in zip(h[-1],action_history[-1])),
                                 'selected actor history current emitted action differs')
                        history_checks+=1
                        if len(h)>=2:
                            M.ensure(len(action_history)==2 and all(np.array_equal(x,y) for x,y in zip(h[-2],action_history[-2])),
                                     'selected actor history prior emitted action differs')
                            history_previous_checks+=1
                intent=policy.get_planning_intent() if args.arm in ('v73','disabled','vacancy','physical') else None
                if intent is not None:
                    M.ensure(args.arm in ('v73','vacancy','physical') and int(intent['matching_complete_days'])>=3,'invalid supported planner mode')
                    M.ensure(intent['forecast_slot']==chosen._v72_call_tick%288,'stale planning diagnostics')
                    intent_supported+=1;intent_positive+=int(np.count_nonzero(intent['urgency']>0.))
                    intent_days=max(intent_days,int(intent['matching_complete_days']))
                    if first_intent is None:first_intent=t
                dd=getattr(chosen,'_v73_planner_diag',{})
                active=int(dd.get('active_target_rooms',0)+dd.get('recovery_target_rooms',0))
                active_target_steps+=int(active>0)
                s=policy.storage_safety
                fault_steps+=int(s.fault_latched);outstanding_steps+=int(s.outstanding_unverified)
                if s.previous is not None:
                    measured=float(b._value(obs,b.fields.get('hws_supply_water_temperature_sensor')))
                    command=float(310.+40.*(.5+.5*float(a['continuous_action'][b.water_supply])))
                    M.ensure(abs(float(s.previous['actual'])-measured)<1.e-4 and abs(float(s.previous['issued'])-command)<1.e-4,
                        'actual V71 tank transaction differs from emitted command')
                    issued_tank_checks+=1
                # Evaluation reads archived public/actual count only after action.
                risk_record = occupancy_record(chosen,b,ref,t)
                if risk_record is not None:risk_rows.append(risk_record)
                public=b._value(obs,b.fields.get('num_occupants'))
                M.ensure(float(public)==float(ref['aggregate'][t]),'actual public count differs')
                obs,reward,terminated,truncated,_=env.step(a)
                M.ensure(len(buffer)==1 and not (terminated or truncated),'unexpected official reward/termination')
                info,rs=buffer.pop()
                M.ensure(stamp(info.start_timestamp.ToJsonString())==clock+timedelta(minutes=5)
                         and stamp(info.end_timestamp.ToJsonString())==clock+timedelta(minutes=10),'official reward interval mismatch')
                zones={k:(float(v.average_occupancy),float(v.zone_air_temperature),float(v.heating_setpoint_temperature),float(v.cooling_setpoint_temperature)) for k,v in info.zone_reward_infos.items()}
                M.ensure(set(zones)==set(names),'room reward map differs')
                actual=np.array([zones[z][0] for z in names])
                M.ensure(np.array_equal(actual,ref['reward_count'][t]),'actual occupancy timeline diverged')
                room_rows.append(np.array([zones[z] for z in names],dtype=float))
                terms=sim.weighted_losses(rs.normalized_productivity_regret,rs.normalized_energy_cost,rs.normalized_carbon_emission,env.reward_function.weights)
                M.ensure(math.isclose(float(reward),-M.fsum(terms.values()),abs_tol=1.e-8,rel_tol=1.e-7),'reward formula diverged')
                stats.update(t,str(env.building.current_timestamp.date()),info.end_timestamp.ToJsonString(),ah,float(reward),terms,zones)
                for k,v in meter(info).items():meters[k]+=v
                step_receipts.append(dict(action=ah,observation=osha,
                   storage_fault=bool(s.fault_latched),outstanding=bool(s.outstanding_unverified),planner_targets=int(active)))
            s=policy.storage_safety;actor=policy.actor
            r=getattr(actor,'response',None);slab=getattr(r,'slab_temp',None)
            terminal=dict(room_min_K=min(v[1] for v in zones.values()),room_max_K=max(v[1] for v in zones.values()),
                room_mean_K=float(np.mean([v[1] for v in zones.values()])),
                slab_mean_K=float(np.mean(slab)) if slab is not None and np.isfinite(slab).all() else None,
                tank_K=b._value(obs,b.fields.get('hws_supply_water_temperature_sensor')))
            diag=getattr(policy,'v73_planner_statistics',{})
            v72diag=getattr(policy,'v72_diagnostics',{})
        finally:env.close()
    report=stats.report(N)
    np.savez_compressed(args.out.with_suffix('.private-risk'),rows=np.stack(risk_rows) if risk_rows else np.empty((0,0,13)))
    np.savez_compressed(args.out.with_suffix('.private-npz'),rooms=np.stack(room_rows),room_names=np.asarray(names))
    M.write(args.out,safe_json(dict(case=args.case,arm=args.arm,steps=N,prereg_sha256=SOFT,source_pins=pins,
        notebook_sha256=pin,observation_sha256=obsh.hexdigest(),
        native_archive_action_checks=action_hash_checks,own_history_action_checks=history_checks,own_history_previous_checks=history_previous_checks,
        actual_label_timeline_verified=True,steps_with_storage_fault=fault_steps,steps_with_outstanding=outstanding_steps,
        issued_tank_checks=issued_tank_checks,planner_diagnostics=diag,v72_diagnostics=v72diag,terminal=terminal,
        intent_supported_steps=intent_supported,intent_positive_room_steps=intent_positive,maximum_complete_history_days=intent_days,
        first_intent_step=first_intent,active_target_steps=active_target_steps,metrics=report,meters=meters,
        local_step_receipts=step_receipts,elapsed_s=time.monotonic()-start,
        vacancy_gate_diagnostics=getattr(policy,'v74_vacancy_statistics',{}),
        matched_from=args.matched_from,scope='Actual matched known FIT simulation only. Runtime causal V72/plan, evaluator true room occupancy read after action. Raw outcome traces local only.')))
    print(args.case,args.arm,report['loss'],intent_supported,active_target_steps,diag,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('repo','fit-index','v71','v72','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--matched-from',type=int);p.add_argument('--matched-reference',type=Path);p.add_argument('--case',choices=CASES,required=True);p.add_argument('--arm',choices=ARMS,required=True)
    main(p.parse_args())
