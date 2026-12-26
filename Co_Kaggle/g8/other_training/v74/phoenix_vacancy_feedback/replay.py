"""Private matched-state diagnostic, only existing synthetic FIT Phoenix04.
Raw trace is local temporary output, not transferable to PR.
"""
from pathlib import Path
import copy,sys,os,argparse,random,json,hashlib
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from datetime import timedelta
S=Path('/tmp/v73-causal-planner')
sys.path.insert(0,str(S))
from benchmark import inputs,meter
from v73_eval import actual_room_names,capture_reward,actual_command_hash,safe_json,stamp
import v73_metrics as M
REPO=Path('/tmp/v72-adaptive-sim/repo')
INDEX=Path('/tmp/v72-count-long/development/training_data_index.json')
V72=Path('/tmp/v72-relocation-canonical.ipynb')
V73=Path('/workspace/scratch/dcd19682976a/v73-context-research/review_ready/Co_Kaggle/g8/submissions/submission-nb - Version 73.ipynb')
OLD={'v72':'0c0436e791a7d23452d10090f223e0c682b53b0923854032c5e9419dbbd69df5','v73':'fad90ee364ac35ef9a73a31cf62d03eea8a44a9da67902b1cb5e83ee34640ae2'}
WINDOW=range(2300,2337)
# instrument all actual planner steps in window as they occur; a snapshot
# from same original actor state can replay a disabled optional layer without
# perturbing the selected actor or native tank transaction.
def install(cls):
    namespace=cls.get_action.__globals__
    A=namespace['AdaptiveBuildingActor'];active=None
    hooks={}
    def setactive(d):
        nonlocal active
        active=d
    for name in ('targets','_pre_recovery_targets','_v73_plan_targets','dispatch','_dispatch_emergency','_build_candidates','_rollout_score'):
        if not hasattr(A,name):continue
        f=getattr(A,name)
        def wrapper(self,*a,__f=f,__name=name,**kw):
            if active is None:return __f(self,*a,**kw)
            d=dict(fn=__name)
            active.setdefault('calls',[]).append(d)
            if __name=='dispatch':
                sl=self.slices[id(a[0])]
                d.update(ahu=int(a[0]['run']),outside=a[1],current=a[2].copy(),demand=a[3].copy(),lower=a[4].copy(),low=a[5].copy(),high=a[6].copy(),gain=self.response.gain[sl].copy(),memory=self.response.memory[sl].copy(),sigma=self.response.sigma[sl].copy(),before=self.decisions.copy(),flush=kw.get('flush_only',False))
            elif __name=='_rollout_score':
                d.update(current=a[8],idle=a[9],gain=a[10],mem=a[11],vacant=a[17],run=a[0],sat=a[1],recirc=a[2],peak=a[3],air=a[4],valve=a[5],weights_area=a[7],min_gain_frac=self.min_gain_frac)
            elif __name=='_build_candidates':
                d.update(current=a[2],idle=a[3],gain=a[4],low=a[5],high=a[6],demand=a[9],vacant=a[11],return_air=a[1])
            elif __name=='_v73_plan_targets':
                d.update(low=a[4].copy(),high=a[5].copy())
            out=__f(self,*a,**kw)
            if __name=='dispatch':
                d.update(after=self.decisions.copy(),out=out)
            else:d['out']=out
            return out
        setattr(A,name,wrapper);hooks[name]=f
    return setactive,namespace
def main(arm,ablate_from,ablate_for,probe_vacancy_veto):
    case='tr-count04';src=V72 if arm=='v72' else V73
    assert M.sha(src)==OLD[arm]
    meta,ref,pins=inputs(INDEX,case)
    data=(REPO/'Co_Kaggle/g8/competition_material/Data').resolve()
    sys.path[:0]=[str(data),str(REPO.resolve())]
    if meta['generator_module_dir']:sys.path.insert(0,meta['generator_module_dir'])
    from Co_Kaggle.g8.rl.common import simulator as sim
    from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
    cls=sim.load_controller(71,path=src);setactive,ns=install(cls)
    random.seed(meta['seed']);np.random.seed(meta['seed'])
    prior=json.loads((S/f'result-{case}-{arm}.json').read_text())
    out=dict(arm=arm,pin=M.sha(src),ablate_from=ablate_from,ablate_for=ablate_for,probe_vacancy_veto=probe_vacancy_veto,steps=[],matched=0)
    earliest=min([i for i in [ablate_from,probe_vacancy_veto] if i>=0],default=2340)
    project=ns['project_v72_vacancies']
    def veto(*a,**kw):
        mask,reason=project(*a,**kw)
        return np.zeros_like(mask),'diagnostic_all_room_service_veto'

    with sim.simulator_working_directory(data):
      env=load_hybrid_environment(meta['config_path']);env.metrics_path=None
      try:
        bm=create_building_meta_data(env,Path(meta['building_metadata_dir']));spec=env.action_spec()
        policy=cls(bm,spec);b,names=actual_room_names(policy,meta)
        out['names']=names;out['ahus']=b.ahus;out['fields']=b.fields;out['AIR']=policy.actor.AIR;out['WATER']=policy.actor.WATER
        buffer=[];env.get_reward_info_and_response=capture_reward(env.get_reward_info_and_response,buffer)
        obs,_=env.reset();buffer.clear()
        for t in range(2340):
          setactive(None)
          h=M.sha_bytes(np.asarray(obs).tobytes())
          d=dict(t=t)
          if t in WINDOW:
            d['obs']=obs.copy()
            if arm=='v73' and ablate_from<0 and t>=2318:
                memo={id(b):b,id(policy.building_meta_data):policy.building_meta_data,id(policy.action_spec):policy.action_spec,**{id(u):u for u in b.ahus}}
                fork=copy.deepcopy(policy,memo)
                assert fork.actor.baseline is b
            else:fork=None
            setactive(d)
          else:fork=None
          if t==probe_vacancy_veto:ns['project_v72_vacancies']=veto
          if arm=='v73' and ablate_from>=0 and ablate_from<=t<ablate_from+ablate_for:
              ns['V73_PLANNER_ENABLED']=False
          a=sim.validate_action(policy.get_action(obs),spec)
          if arm=='v73':ns['V73_PLANNER_ENABLED']=True
          ns['project_v72_vacancies']=project
          ah=actual_command_hash(a)
          if t<earliest:
              assert ah==prior['local_step_receipts'][t]['action'],('action replay diverged',arm,t)
              assert h==prior['local_step_receipts'][t]['observation'],('obs replay diverged',arm,t)
              out['matched']+=1
          if t in WINDOW:
            d['action']=a; actor=policy.actor
            dq=actor._v72_last
            d['vacant']=dq['vacant'] if dq else []
            d['vr']=dq['reason'] if dq else 'none'
            d['p']=dq['prediction']['vacancy_now'] if dq and dq.get('prediction') else []
            pred=dq.get('prediction') if dq else None
            if pred:
                d['admission']={field:pred.get(field) for field in ('admission_score','vacancy_now','vacancy_action','admit_vacant','threshold','room_supported')}
                cp=pred.get('count_prediction')
                if cp and cp.get('supported'):
                    def counts(q):
                        if not q or not q.get('supported'):return None
                        qd=np.asarray(q['distribution'])
                        return dict(occ=1-qd[:,0],expected=qd@np.asarray(q['count_values']))
                    d['count_current']=counts(cp.get('current'))
                    d['count_future60']=counts(cp.get('future_60min'))
            d['intent']=policy.get_planning_intent() if arm=='v73' else None
            d['diag']=getattr(policy.actor,'_v73_planner_diag',{})
            d['now']=actor.ctx_now;d['soon']=actor.ctx_soon
            d['tank_gap']=policy.storage_safety.actual-policy.storage_safety.reference
            if fork is not None:
                ds={}
                setactive(ds);ns['V73_PLANNER_ENABLED']=False
                f=sim.validate_action(fork.get_action(obs),spec)
                ns['V73_PLANNER_ENABLED']=True
                ds['action']=f
                d['same_state_disabled']=ds
          setactive(None)
          assert float(b._value(obs,b.fields.get('num_occupants')))==float(ref['aggregate'][t])
          obs,reward,terminated,truncated,_=env.step(a)
          assert len(buffer)==1 and not (terminated or truncated)
          info,rs=buffer.pop()
          assert stamp(info.start_timestamp.ToJsonString())==stamp(meta['start'])+timedelta(minutes=5*(t+1))
          zs=np.array([[float(v.average_occupancy),float(v.zone_air_temperature),float(v.heating_setpoint_temperature),float(v.cooling_setpoint_temperature)] for k in names for v in [info.zone_reward_infos[k]]])
          assert np.array_equal(zs[:,0],ref['reward_count'][t])
          if t in WINDOW:
              d['rooms']=zs;d['reward']=float(reward);d['meter']=meter(info)
              out['steps'].append(safe_json(d))
      finally:env.close()
    print(arm,'matched',out['matched'],flush=True)
    tag=arm if ablate_from<0 else f'{arm}-disable{ablate_from}-{ablate_for}'
    if probe_vacancy_veto>=0:tag+=f'-veto{probe_vacancy_veto}'
    Path(tag+'.private.json').write_text(json.dumps(safe_json(out),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=('v72','v73'));p.add_argument('--ablate-from',type=int,default=-1);p.add_argument('--ablate-for',type=int,default=0)
    p.add_argument('--probe-vacancy-veto',type=int,default=-1,help='Diagnostic ONLY: veto all learned vacancies at a single matched-state intervention tick; not a deployable policy.')
    main(**vars(p.parse_args()))
