"""Read-only public archival replay; no simulator step or evaluator score inputs."""
import argparse, json, os, random, sys, time
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--repo',type=Path,required=True)
 p.add_argument('--trace',type=Path,required=True)
 p.add_argument('--base',type=Path,required=True)
 p.add_argument('--candidate',type=Path,required=True)
 p.add_argument('--steps',type=int,default=540)
 p.add_argument('--out',type=Path,required=True)
 p.add_argument('--control',action='store_true')
 a=p.parse_args()
 repo=a.repo.resolve();data=repo/'Co_Kaggle/g8/competition_material/Data'
 base=a.base.resolve();candidate=a.candidate.resolve();trace=a.trace.resolve();out=a.out.resolve()
 os.chdir(data);sys.path[:0]=[str(data),str(repo)]
 from Co_Kaggle.g8.rl.common.simulator import load_controller,validate_action
 from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
 cfg=data/'smart_buildings/training_scenarios/building_train_8/singapore_7/config.gin'
 random.seed(184271);np.random.seed(184271);env=load_hybrid_environment(cfg);env.metrics_path=None
 try:
  env._occupancy_normalization_constant=125.
  meta=create_building_meta_data(env,cfg.parent);spec=env.action_spec()
 finally:env.close()
 A=load_controller(81,path=base); B=load_controller(81,path=candidate)
 g=B.get_action.__globals__;g['V81_EXPERIENCE_CONTROL']=a.control
 p0=A(meta,spec);p1=B(meta,spec)
 qualified=[0]
 native_rank=g['_v81_rank_delta']
 def observed_rank(*args):
  result=native_rank(*args)
  qualified[0]+=int(result is not None)
  return result
 g['_v81_rank_delta']=observed_rank
 started=time.monotonic();match=arch_match=0
 first_diff=None
 for line in trace.open():
  row=json.loads(line);i=row['step']
  if i>=a.steps:break
  obs=np.asarray(row['request']['readings_normalized'],np.float32)
  z0=validate_action(p0.get_action(obs.copy()),spec)
  z1=validate_action(p1.get_action(obs.copy()),spec)
  if not all(np.array_equal(z0[k],z1[k]) for k in z0):
   first_diff=i;break
  match+=1
  if all(np.array_equal(z0[k],row['gateway_action'][k]) for k in z0):
   arch_match+=1
  else:
   # The sequence no longer follows the same emitted commands. No
   # subsequent labels should be interpreted as policy-generated outcomes.
   break
 db=p1.v81_experience
 receipt={'paired_callbacks':match,'matched_archived_actions':arch_match,'first_difference':first_diff,
          'archive_writes':None if db is None else db.writes,
          'evaluated_samples':None if db is None else int(db.eval_n.sum()),
          'evaluated_samples_by_mode':None if db is None else db.eval_n.sum(axis=1).tolist(),
          'trusted_rooms_by_mode':None if db is None else np.sum((db.eval_n>=db.EVAL_MIN)&(db.err_local<db.err_native),axis=1).tolist(),
          'qualified_rank_rollouts':qualified[0],
          'trusted_rooms':None if db is None else int(np.sum(np.any((db.eval_n>=db.EVAL_MIN)&(db.err_local<db.err_native),axis=0))),
          'max_per_room_bank_entries':None if db is None else int(np.max((db.index>=0).sum(axis=(0,2)))),
          'archive_bytes':None if db is None else db.rows.nbytes+db.cmd.nbytes+db.discrete.nbytes+db.keys.nbytes+db.observations.nbytes,
          'seconds':time.monotonic()-started,'physical_simulator_steps':0}
 out.write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
