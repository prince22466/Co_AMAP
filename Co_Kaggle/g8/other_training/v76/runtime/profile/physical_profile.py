"""One physical episode with phase timers around the actual V76 policy.
No counterfactual branches or score interventions. Optional exact native trace
comparison exits on mismatched issued commands or subsequent observations.
"""
import argparse, collections, functools, hashlib, json, os, random, sys, time
from pathlib import Path
import numpy as np

def digest(a):
    a=np.asarray(a)
    return hashlib.sha256((a.dtype.str+repr(a.shape)).encode()+a.tobytes()).hexdigest()

def observation_digest(x):
    if isinstance(x,dict):
        return hashlib.sha256(''.join(k+observation_digest(x[k]) for k in sorted(x)).encode()).hexdigest()
    return digest(x)

def install_timers(policy_type):
    timings=collections.defaultdict(lambda:[0,0.0,0.0])
    def wrap(f,k):
        @functools.wraps(f)
        def timed(*args,**kwargs):
            t=time.perf_counter()
            try:return f(*args,**kwargs)
            finally:
                dt=time.perf_counter()-t
                v=timings[k];v[0]+=1;v[1]+=dt;v[2]=max(v[2],dt)
        return timed
    g=policy_type.get_action.__globals__
    for name in ('guarded_reliability_step','resource_envelope','_condition_nonnegative_columns',
                 'future_summary','v75_day_count_prefix','event_aligned_role','room_first_arrival_cdf',
                 'v75_stream_transition','_v75_candidate_equal','transition_joint','filter_predict'):
        if callable(g.get(name)):g[name]=wrap(g[name],name)
    # All overrides in the actor MRO are timed separately. Inclusive times
    # may overlap; never add them as independent total costs.
    for cname,names in [('AdaptiveBuildingActor', ('_build_candidates','_rollout_score','_v74_rollout_score','_v74_compare_service','_v72_predict_vacant','_v73_plan_targets')),
                        ('V75ScalingBackend',('step',)),('V72TrajectoryBackend',('step',))]:
        cl=g.get(cname)
        if not isinstance(cl,type):continue
        for method in names:
            for depth,base in enumerate(cl.__mro__):
                if method in base.__dict__ and callable(base.__dict__[method]):
                    setattr(base,method,wrap(base.__dict__[method],f'{cname}.{method}@{depth}'))
    # Storage method only: distinguish its inclusive time and number of duplicate
    # dispatches via total apply calls; actor snapshot copy is addressed by
    # dedicated wrappers on the history classes (where present).
    for cname in ('V72TrajectoryHistory','V72TrajectoryReliabilityInference'):
        cl=g.get(cname)
        if isinstance(cl,type) and '__deepcopy__' in cl.__dict__:
            cl.__deepcopy__=wrap(cl.__deepcopy__,cname+'.__deepcopy__')
    return timings

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,required=True);p.add_argument('--notebook',type=Path,required=True)
    p.add_argument('--case',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=8640);p.add_argument('--seed',type=int,default=184271)
    p.add_argument('--compare',type=Path);p.add_argument('--profile',action='store_true')
    a=p.parse_args()
    a.repo=a.repo.resolve();a.notebook=a.notebook.resolve();a.out=a.out.resolve()
    if not 0<a.steps<=8640:raise ValueError('invalid steps')
    a.out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(a.repo))
    from Co_Kaggle.g8.rl.common.simulator import load_controller,validate_action,weighted_losses
    root=a.repo/'Co_Kaggle/g8/competition_material/Data'
    sys.path.insert(0,str(root));os.chdir(root)
    from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
    cfg=root/'smart_buildings/training_scenarios'/a.case/'config.gin'
    random.seed(a.seed);np.random.seed(a.seed)
    t0=time.perf_counter()
    env=load_hybrid_environment(cfg);env.metrics_path=None;env._occupancy_normalization_constant=125.
    meta=create_building_meta_data(env,cfg.parent);spec=env.action_spec()
    pt=load_controller(76,path=a.notebook)
    timings=install_timers(pt) if a.profile else {}
    policy=pt(meta,spec);obs,_=env.reset()
    setup=time.perf_counter()-t0
    ref=json.load(open(a.compare.resolve())) if a.compare else None
    if ref and (ref['case']!=a.case or ref['seed']!=a.seed or len(ref['trace'])<a.steps):
        raise ValueError('comparison receipt mismatch')
    trace=[];ct=[];st=[];stats=np.zeros(3);maxroom=0.;mismatch=None
    for tick in range(a.steps):
        t=time.perf_counter();action=validate_action(policy.get_action(obs),spec);ct.append(time.perf_counter()-t)
        ah=hashlib.sha256((digest(action['continuous_action'])+digest(action['discrete_action'])).encode()).hexdigest()
        t=time.perf_counter();obs,reward,done,trunc,_=env.step(action);st.append(time.perf_counter()-t)
        info,r=env.get_reward_info_and_response()
        parts=weighted_losses(r.normalized_productivity_regret,r.normalized_energy_cost,r.normalized_carbon_emission,env.reward_function.weights)
        vals=np.asarray([parts[k] for k in ('energy','carbon','comfort')]);stats+=vals
        for z,room in info.zone_reward_infos.items():
            if room.average_occupancy>0:
                maxroom=max(maxroom,room.heating_setpoint_temperature-room.zone_air_temperature,room.zone_air_temperature-room.cooling_setpoint_temperature)
        row=[ah,observation_digest(obs),float(reward)]
        trace.append(row)
        if ref and row!=ref['trace'][tick] and mismatch is None:
            mismatch=tick;print('first paired trace mismatch',tick,flush=True)
        if (tick+1)%288==0:
            streak=ct[-288:];print(f'tick {tick+1} callback mean {np.mean(streak)*1e3:.3f} ms total {sum(ct):.2f}s sim {sum(st):.2f}s',flush=True)
            partial=dict(case=a.case,steps=tick+1,callback_s=sum(ct),simulation_s=sum(st),setup_s=setup,
                         elapsed_s=time.perf_counter()-t0,timers=dict(timings),first_mismatch=mismatch)
            (a.out/'progress.json').write_text(json.dumps(partial,indent=2))
        if (done or trunc) and tick+1<a.steps:raise RuntimeError('unexpected early termination')
    env.close()
    report=dict(case=a.case,seed=a.seed,notebook_sha256=hashlib.sha256(a.notebook.read_bytes()).hexdigest(),
                steps=len(trace),setup_s=setup,elapsed_s=time.perf_counter()-t0,callback_s=sum(ct),simulation_s=sum(st),
                callback_percentiles_ms={str(q):float(np.percentile(ct,q)*1e3) for q in (50,90,95,99,100)},
                simulation_percentiles_ms={str(q):float(np.percentile(st,q)*1e3) for q in (50,90,95,99,100)},
                timers=dict(timings),weighted_losses=(stats/len(trace)).tolist(),max_occupied_excursion=maxroom,
                diagnostics={k:getattr(policy,k,{}) for k in ('v72_diagnostics','v73_planner_statistics','v74_vacancy_statistics','v75_vacancy_statistics')},
                first_mismatch=mismatch,trace=trace)
    (a.out/'receipt.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='trace'},indent=2),flush=True)
if __name__=='__main__':main()
