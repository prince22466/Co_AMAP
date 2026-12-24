"""One-worker closed-loop development replay for occupancy model only.

All decision inputs come from the public policy. Per-room actual counts are
read after env.step solely to verify matched occupancy against the collector.
Shadow mode also checks the deployed extraction arrays and native action hashes.
No V70 acceptance cases may be opened.
"""
import argparse,hashlib,json,math,os,random,sys
from pathlib import Path
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from spec import ROOM_FEATURES,GLOBAL_FEATURES
APPROVED={'building_train_1/fairbanks_1','building_train_2/phoenix_6','building_train_4/phoenix_8',
          'building_train_2/fairbanks_2','building_train_1/phoenix_5','building_train_4/fairbanks_4'}
NATIVE='88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True);p.add_argument('--episode',type=Path,required=True);p.add_argument('--notebook',type=Path,required=True);p.add_argument('--mode',choices=['native','shadow','veto'],required=True);p.add_argument('--steps',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 a.out=a.out.resolve();assert not a.out.exists()
 receipt=json.loads((a.episode/'receipt.json').read_text());plan=receipt['plan']
 assert plan['scenario'] in APPROVED and plan['split'] in ('train','validation') and 'occupancy_assignment_override' not in plan
 assert receipt['data_sha256']==sha(a.episode/'data.npz') and receipt['actual_config_sha256']==sha(a.episode/'config.gin')
 with np.load(a.episode/'data.npz',allow_pickle=False) as z:
    names=z['room_names'].tolist();n=a.steps or len(z['X']);assert 0<n<=len(z['X'])
    refX=np.array(z['X'][:n]);refG=np.array(z['global_X'][:n]);refY=np.array(z['count_action'][:n]);nowY=np.array(z['count_now'][:n]);oldact=z['action_sha'][:n].tolist()
 assert a.mode!='native' or sha(a.notebook)==NATIVE
 source=a.repo.resolve();data=source/'Co_Kaggle/g8/competition_material/Data'
 sys.path[:0]=[str(source),str(data),str(source/'Co_Kaggle/g8/rl/p24')]
 from Co_Kaggle.g8.rl.common import simulator as sim
 from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
 from energy_meter import SimulatorEnergy
 seed=plan['seed'];random.seed(seed);np.random.seed(seed);cls=sim.load_controller(68,path=a.notebook)
 cfg=(a.episode/'config.gin').resolve();original=data/'smart_buildings/training_scenarios'/plan['scenario']
 with sim.simulator_working_directory(data):
    env=load_hybrid_environment(cfg);env.metrics_path=None
    meta=create_building_meta_data(env,original);spec=env.action_spec();policy=cls(meta,spec);ac=policy.actor
    record=[];native=env.get_reward_info_and_response
    def reward(*arg,**kw):
        ans=native(*arg,**kw);record.append(ans);return ans
    env.get_reward_info_and_response=reward
    captures={}
    if a.mode!='native':
        gg=cls.__init__.__globals__;assert gg.get('OCCUPANCY_MODE')==('shadow' if a.mode=='shadow' else 'veto')
        extract=gg['features_from_actor']
        def capture(*ar,**kw):
            X,G=extract(*ar,**kw);captures['X']=X.copy();captures['G']=G.copy();return X,G
        gg['features_from_actor']=capture
    meter=SimulatorEnergy();obs,_=env.reset();record.clear()
    rows=[];action_changes=0;occ_hash=hashlib.sha256();prior_empty=0;opened=0;left=0;day=None
    diagnostics=[]
    for t in range(n):
        captures.clear();act=sim.validate_action(policy.get_action(obs),spec)
        ad=hashlib.sha256(act['continuous_action'].tobytes()+act['discrete_action'].tobytes()).hexdigest()
        action_changes+=int(ad!=oldact[t])
        if a.mode in ('native','shadow'):assert ad==oldact[t],('action parity',t)
        if a.mode=='shadow':
            assert np.array_equal(captures['X'],refX[t],equal_nan=True),('room feature parity',t)
            assert np.array_equal(captures['G'],refG[t],equal_nan=True),('global feature parity',t)
        obs,rew,done,trunc,_=env.step(act);assert not done and not trunc and len(record)==1
        info,r=record.pop();parts=sim.weighted_losses(r.normalized_productivity_regret,r.normalized_energy_cost,r.normalized_carbon_emission,env.reward_function.weights);assert math.isclose(sum(parts.values()),-rew,abs_tol=1e-8,rel_tol=1e-7)
        meter.update(info)
        actual=np.array([float(info.zone_reward_infos[k].average_occupancy) for k in names])
        assert np.array_equal(actual,refY[t]),('actual occupancy changed',t)
        occ_hash.update(actual.astype('<f8').tobytes())
        active=actual>0.;cold=hot=0;wc=wh=0.
        for k,on in zip(names,active):
            if not on:continue
            z=info.zone_reward_infos[k];c=max(0.,float(z.heating_setpoint_temperature-z.zone_air_temperature));h=max(0.,float(z.zone_air_temperature-z.cooling_setpoint_temperature))
            cold+=int(c>0);hot+=int(h>0);wc=max(wc,c);wh=max(wh,h)
        stamp=info.end_timestamp.ToJsonString();today=stamp.split('T')[0];nocc=int(active.sum())
        if nocc and prior_empty>=12 and day!=today:left=12;day=today;opened+=1
        prior_empty=0 if nocc else prior_empty+1
        row={'t':t,'end':stamp,'action_sha256':ad,'parts':parts,'occupied':nocc,'cold':cold,'hot':hot,'worst_cold_K':wc,'worst_hot_K':wh,'opening':left>0}
        left=max(0,left-1);rows.append(row)
        pred=getattr(ac,'_occ_prediction',None)
        if pred is not None:
            now,action,score=pred
            # Predictions saved after chosen action; actual labels only for
            # external scoring. Never pass them to policy.
            diagnostics.append({'t':t,'count_now_mean':(now@np.arange(now.shape[1])).tolist(),'count_action_mean':(action@np.arange(action.shape[1])).tolist(),
                'p_now_vacant':now[:,0].tolist(),'p_action_vacant':action[:,0].tolist(),'admission_score':score.tolist(),
                'now_count_label':nowY[t].tolist(),'action_count_label':actual.tolist()})
        if (t+1)%144==0 or t+1==n:print(a.mode,t+1,flush=True)
    env.close()
    def metrics(x):
        if not x:return None
        z={k:math.fsum(r['parts'][k] for r in x)/len(x) for k in ('energy','carbon','comfort')}
        z.update(loss=sum(z.values()),occupied=sum(r['occupied'] for r in x),cold=sum(r['cold'] for r in x),hot=sum(r['hot'] for r in x),worst_cold_K=max(r['worst_cold_K'] for r in x),worst_hot_K=max(r['worst_hot_K'] for r in x))
        return z
    out={'scenario':plan['scenario'],'seed':seed,'steps':n,'scope':'development only, not V70 full blind test','mode':a.mode,'notebook_sha256':sha(a.notebook),'collector_receipt_sha256':sha(a.episode/'receipt.json'),'actual_config_sha256':sha(cfg),
        'action_changes_vs_collector':action_changes,'actual_occupancy_hash':occ_hash.hexdigest(),'all_actual_room_occupancy_matches_collector':True,'exact_causal_feature_parity':a.mode=='shadow','metrics':metrics(rows),'opening_metrics':metrics([r for r in rows if r['opening']]),'opening_count':opened,'raw_meters':meter.report(),
        'veto_calls':int(getattr(ac,'_occ_veto_steps',0)),'veto_room_calls':int(getattr(ac,'_occ_veto_rooms',0)),'supported_steps':int(getattr(ac,'_occ_supported_steps',0)),'unsupported_steps':int(getattr(ac,'_occ_unsupported_steps',0))}
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'receipt.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    (a.out/'trace.json').write_text(json.dumps(rows,allow_nan=False))
    if diagnostics:(a.out/'occupancy_prediction.json').write_text(json.dumps(diagnostics,allow_nan=False))
    print(json.dumps(out,indent=2))
if __name__=='__main__':main()
