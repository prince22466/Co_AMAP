"""Matched V71/optional V72 observer census. Runs only named known FIT variants."""
import argparse
from datetime import timedelta
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
from v73_eval import actual_room_names, capture_reward, actual_command_hash, safe_json, stamp
import v73_metrics as M

V71 = '6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456'
V72 = '0c0436e791a7d23452d10090f223e0c682b53b0923854032c5e9419dbbd69df5'
FIT_ONLY=('tr-count05','tr-count06','tr-count07','tr-count08')
PREREG='b94eecb6f8fdc9625f0718e7714cb93ee5b783ea39ff4718cab850158df30a9f'

def make_shadow(parent, donor, out, mode, fork):
    M.ensure(M.sha(parent)==V71 and M.sha(donor)==V72,'wrong pinned parent/observer')
    a=json.loads(parent.read_bytes());b=json.loads(donor.read_bytes())
    marker='"""Frozen room occupancy observation/label contract for learning a causal inference model."""'
    source=''.join(b['cells'][1]['source'])
    M.ensure(source.count(marker)==1,'ambiguous V72 observer location')
    addon=source[source.index(marker):]
    base=''.join(a['cells'][1]['source'])
    M.ensure(base.count('class AdaptiveSafeOccupancy:')==1 and '_v72_predict_vacant' not in base,'wrong native selector')
    extension=Path(__file__).with_name('preopen_shadow.py').read_text()
    site='        valve = valve0[best_idx]\n'
    M.ensure(base.count(site)==1,'native cooling anchor changed')
    base=base.replace(site,site+"        if hasattr(self,'_v73_cool_choice'):\n            sat = self._v73_cool_choice(sat,recirc,peak,air,valve,outside,current,idle,gain,w_area,real_low,real_high,sl,forecast_risk)\n")
    extension += '\n'+Path(__file__).with_name('cooling_overlay.py').read_text()
    extension += f'\n_V73_DISCOVER = {mode=="discover"!r}\n_V73_COOL_PLAN = {fork!r}\n'
    code=base+'\n\n_V73FitNativeActor = AdaptiveBuildingActor\n\n'+addon+'\n\n'+extension
    compile(code,'<v73-fit-shadow>','exec')
    a['cells'][1]['source']=code.splitlines(keepends=True)
    out.write_text(json.dumps(a))

def run(args):
    prereg=Path(__file__).with_name('cooling_prereg.json')
    M.ensure(M.sha(prereg)==PREREG,'cooling registration mismatch')
    idx=M.read(args.fit_index)
    matches=[z['scenario'] for z in idx['records'] if z['scenario']['id']==args.case]
    M.ensure(len(matches)==1 and matches[0]['split']=='train','unapproved non-FIT or duplicate case')
    p=matches[0]
    M.ensure(0<args.steps<=min(1152,p['steps']),'prefix budget exceeded')
    M.ensure(M.sha(p['config_path'])==p['config_sha256'] and bool(p['input_hashes']),'invalid FIT source')
    M.ensure(all(M.sha(k)==v for k,v in p['input_hashes'].items()),'FIT input changed')
    data=(args.repo/'Co_Kaggle/g8/competition_material/Data').resolve()
    M.ensure(Path(p['data_root']).resolve()==data,'wrong data root')
    sources=[str(data),str(args.repo.resolve())]
    if p['generator_module_dir']:sources.insert(0,p['generator_module_dir'])
    sys.path[:0]=sources
    from Co_Kaggle.g8.rl.common import simulator as sim
    from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
    if args.variant!='native':
        fork=None
        if args.variant in ('small','large'):
            M.ensure(args.plan is not None and M.sha(args.plan)==args.plan_sha,'unverified frozen anchor plan')
            plans=M.read(args.plan)
            M.ensure(plans['prereg_sha256']==PREREG and args.case in plans['plans'],'case lacks frozen eligible anchor')
            fork=dict(plans['plans'][args.case]['anchor'],shift=(.25 if args.variant=='small' else .50))
        make_shadow(args.parent,args.observer,args.out.with_suffix('.ipynb'),args.variant,fork)
        notebook=args.out.with_suffix('.ipynb')
    else:
        M.ensure(M.sha(args.parent)==V71,'wrong corrected parent')
        notebook=args.parent
    cls=sim.load_controller(71,path=notebook)
    random.seed(p['seed']); np.random.seed(p['seed'])
    metrics=M.TrajectoryMetrics()
    obsh=hashlib.sha256()
    timings=[];rows=[];buffer=[];step_receipts=[]
    with sim.simulator_working_directory(data):
        env=load_hybrid_environment(p['config_path']);env.metrics_path=None
        try:
            meta=create_building_meta_data(env,Path(p['building_metadata_dir']))
            spec=env.action_spec();policy=cls(meta,spec);_,names=actual_room_names(policy,p)
            env.get_reward_info_and_response=capture_reward(env.get_reward_info_and_response,buffer)
            obs,_=env.reset();buffer.clear()
            M.ensure(stamp(env.building.current_timestamp)==stamp(p['start']),'scenario start differs')
            start=time.monotonic()
            for t in range(args.steps):
                before=env.building.current_timestamp
                M.ensure(stamp(before)==stamp(p['start'])+timedelta(minutes=5*t),'true step clock mismatch')
                observed_bytes=np.asarray(obs).tobytes()
                obsh.update(observed_bytes);at=time.monotonic()
                action=sim.validate_action(policy.get_action(obs),spec)
                timings.append(time.monotonic()-at)
                contexts=getattr(policy.actor,'_v73_context_rows',())
                for row in contexts:
                    rows.append(dict(step=t,date=str(before.date()),hour=str(before.time()),**row))
                obs,reward,terminated,truncated,_=env.step(action)
                M.ensure(len(buffer)==1 and (not (terminated or truncated) or t+1==args.steps),'unexpected reward/termination')
                info,rs=buffer.pop()
                zones={k:(float(v.average_occupancy),float(v.zone_air_temperature),float(v.heating_setpoint_temperature),float(v.cooling_setpoint_temperature)) for k,v in info.zone_reward_infos.items()}
                M.ensure(set(zones)==set(names),'room ordering source differs')
                terms=sim.weighted_losses(rs.normalized_productivity_regret,rs.normalized_energy_cost,rs.normalized_carbon_emission,env.reward_function.weights)
                M.ensure(math.isclose(float(reward),-M.fsum(terms.values()),abs_tol=1e-8,rel_tol=1e-7),'reward formula differs')
                action_hash=actual_command_hash(action)
                M.ensure(stamp(info.end_timestamp.ToJsonString())==stamp(before)+timedelta(minutes=10),'delayed official reward interval mismatch')
                metrics.update(t,env.building.current_timestamp.date().isoformat(),info.end_timestamp.ToJsonString(),action_hash,float(reward),terms,zones)
                native_b=policy.baseline
                storage=policy.storage_safety
                edited=[r['first'] for r in contexts if 'applied_shift' in r]
                actual_hvac=env.building.simulator._hvac
                compressor=sum(abs(float(x.air_conditioning_electrical_energy_rate))*300./3_600_000.
                               for x in info.air_handler_reward_infos.values())
                room_oa=[];room_valve=[]
                for name in names:
                    v_ids=actual_hvac.get_vav_ids_for_zone(name)
                    M.ensure(len(v_ids)==1,'unsupported actual VAV mapping')
                    v=actual_hvac.vavs[next(iter(v_ids))]
                    room_oa.append(float(info.zone_reward_infos[name].air_flow_rate)*
                        (1.-float(v.air_handler.recirculation))*float(bool(v.air_handler.run_command)))
                    room_valve.append(float(v.reheat_valve_setting))
                step_receipts.append(dict(compressor_kwh=compressor,room_oa=room_oa,room_valve=room_valve,
                    reward_people=[zones[name][0] for name in names],
                    sat_commands=[float(action['continuous_action'][u['supply']]) for u in native_b.ahus],
                    ahu_first_room=np.cumsum([0]+[len(u['zones']) for u in native_b.ahus]).tolist(),
                    observation=M.sha_bytes(observed_bytes), action=action_hash,
                    water=float(action['continuous_action'][native_b.water_supply]),
                    fault=bool(storage.fault_latched), outstanding=bool(storage.outstanding_unverified),
                    modified=bool(storage.previous and storage.previous['modified']),
                    edits=edited,loss_terms=terms))
            report=metrics.report(args.steps)
        finally:env.close()
    active=[r for r in rows if r.get('native_active') and not r.get('flush')]
    supported=[r for r in rows if 'occupancy_mass' in r]
    admissible=[r for r in supported if r['active_target'] is not None and not r['current_risk']]
    discriminatory=[r for r in admissible if len(r['occupancy_mass'])>1 and
                    float(np.ptp(r['occupancy_mass']))>=.20]
    cold_room_conflict=[r for r in discriminatory if np.any(np.asarray(r['cold_idle'])>0.) and
                         np.argmax(r['occupancy_mass']*r['cold_idle'])!=np.argmax(r['cold_idle'])]
    opening=sum(z['loss_terms_sum']['comfort'] for z in report['opening_windows'])/args.steps
    frac_loss=opening/report['loss'] if report['loss'] else None
    # Selection is derived ONLY from actual controller pre-decision dry coverage.
    ready=[dict(step=r['step'],ahu=r['first'],shifts=r['dry_shifts'])
           for r in rows if 288<=r['step']<=820 and 'dry_shifts' in r]
    ready.sort(key=lambda r:(r['step'],r['ahu']))
    M.write(args.out,safe_json(dict(case=args.case,variant=args.variant,n=args.steps,
        prereg_sha256=PREREG,anchor=(ready[0] if ready else None),ready_ahu_ticks=len(ready),
        fit_config_sha256=p['config_sha256'],fit_inputs=p['input_hashes'],
        features_around_anchor=[r for r in rows if ready and r['step']==ready[0]['step'] and r['first']==ready[0]['ahu']],
        local_step_receipts=step_receipts,
        observation_sha256=obsh.hexdigest(), notebook_sha256=M.sha(notebook),
        native_preopening_ahu_calls=len(rows),native_active_heat_or_cool_ahu_calls=len(active),
        context_supported=len(supported),eligible_active=len(admissible),
        occupancy_mass_spread_ge_point2=len(discriminatory),cold_rank_conflicts=len(cold_room_conflict),
        opening_comfort_share_of_combined_loss=frac_loss, metrics=report,
        wall_seconds=time.monotonic()-start,median_action_ms=float(np.median(timings))*1000,
        p95_action_ms=float(np.quantile(timings,.95))*1000,
        scope='Local known FIT receipts only; no promotion or sealed access.')))

if __name__=='__main__':
    pa=argparse.ArgumentParser(description=__doc__)
    for k in ('repo','parent','observer','fit_index','out'):pa.add_argument('--'+k.replace('_','-'),type=Path,required=True)
    pa.add_argument('--case',choices=FIT_ONLY,required=True)
    pa.add_argument('--variant',choices=('native','discover','small','large'),required=True)
    pa.add_argument('--steps',type=int,default=1152)
    pa.add_argument('--plan',type=Path)
    pa.add_argument('--plan-sha')
    run(pa.parse_args())
