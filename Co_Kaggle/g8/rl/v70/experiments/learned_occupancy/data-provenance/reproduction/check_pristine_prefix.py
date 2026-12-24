"""Independent native V68 no-hook replay verifies feature/label capture did not alter trajectory."""
import hashlib,json,os,random,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
W=Path(os.environ.get('OCCUPANCY_DATA_ROOT',str(HERE))).resolve()
REPO=Path(os.environ.get('CO_AMAP_REPO','')).expanduser().resolve()
if not (REPO/'Co_Kaggle/g8/competition_material/Data').is_dir():
    raise RuntimeError('Set CO_AMAP_REPO to the Co_AMAP repository checkout')
DATA=REPO/'Co_Kaggle/g8/competition_material/Data'
sys.path[:0]=[str(REPO),str(DATA)]
from Co_Kaggle.g8.rl.common import simulator as sim
from smart_buildings.evaluate import create_building_meta_data,load_hybrid_environment
def main():
 id=sys.argv[1];p=W/'episodes'/id;rec=json.load((p/'receipt.json').open());d=np.load(p/'data.npz',allow_pickle=False)
 n=min(int(sys.argv[2]) if len(sys.argv)>2 else 144,rec['steps']);q=rec['plan']
 os.chdir(DATA);np.random.seed(q['seed']);random.seed(q['seed'])
 env=load_hybrid_environment(p/'config.gin');env.metrics_path=None
 cfg=DATA/'smart_buildings/training_scenarios'/q['scenario']
 meta=create_building_meta_data(env,cfg);spec=env.action_spec();cls=sim.load_controller(68,path=REPO/'Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb')
 pol=cls(meta,spec);obs,_=env.reset();count_index=pol.baseline.fields['num_occupants'];prev=0;events=0
 for t in range(n):
  assert np.float32(obs[count_index])==d['global_X'][t,-1]
  if t and obs[count_index]!=prev:events+=1
  prev=obs[count_index]
  act=sim.validate_action(pol.get_action(obs),spec)
  a=hashlib.sha256(act['continuous_action'].tobytes()+act['discrete_action'].tobytes()).hexdigest();assert a==d['action_sha'][t],(t,a,d['action_sha'][t])
  obs,reward,terminated,truncated,_=env.step(act);assert not terminated and not truncated
 env.close();out=dict(id=id,steps=n,exact_action_hash_matches=n,exact_gateway_headcount_matches=n,observed_count_change_ticks=events,pristine_uninstrumented=True,config_sha256=rec['actual_config_sha256'])
 (W/f'pristine-{id}-prefix.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
if __name__=='__main__':main()
