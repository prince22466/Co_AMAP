"""Public observation replay. One policy process per invocation; expected
commands are evaluator-side, not provided to the controller."""
import argparse,collections,hashlib,json,os,random,socket,sys,time
from pathlib import Path
from datetime import datetime
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--trace',type=Path,required=True);p.add_argument('--notebook',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=864);p.add_argument('--profile',action='store_true');p.add_argument('--flow-audit',action='store_true');p.add_argument('--deadline',type=float,required=True);a=p.parse_args()
R=Path(__file__).parent.resolve();inv=json.loads((R/'compute.json').read_text());assert inv['date']=='2027-01-01' and inv['authorized_minutes']==60 and socket.gethostname()==inv['resources'][0]['hostname'] and time.time()<a.deadline<=datetime.fromisoformat(inv['absolute_deadline_utc']).timestamp()
a.out.mkdir(exist_ok=False,parents=True)
repo=R.parent/'repo';data=repo/'Co_Kaggle/g8/competition_material/Data'
os.chdir(data);sys.path[:0]=[str(repo),str(data)]
from Co_Kaggle.g8.rl.common.simulator import load_controller,validate_action
from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data
random.seed(184271);np.random.seed(184271)
cfg=data/'smart_buildings/training_scenarios'/a.case/'config.gin'
env=load_hybrid_environment(cfg);env.metrics_path=None;env._occupancy_normalization_constant=125.
meta=create_building_meta_data(env,cfg.parent);spec=env.action_spec()
cl=load_controller(81,path=a.notebook.resolve())
flow_records=[];flow_step=[0]
if a.flow_audit:
 from _g8v81_adaptive_flow_occupancy import FlowOccupancy
 old=FlowOccupancy._solve
 def wrap(self,*args,**kwargs):
  t=time.perf_counter();z=old(self,*args,**kwargs);flow_records.append({'step':flow_step[0],'rooms':self.n,'events':len(self.N),'ms':(time.perf_counter()-t)*1000,'success':z is not None,'solver':getattr(self,'_v82_last_solver','highs')});return z
 FlowOccupancy._solve=wrap
pol=cl(meta,spec);env.reset();env.close()
rows=0;lat=[];diff=[];h=hashlib.sha256();start=time.monotonic()
import cProfile,pstats
prof=cProfile.Profile() if a.profile else None
for line in a.trace.open():
 if rows>=a.steps or time.time()>a.deadline-30:break
 flow_step[0]=rows;r=json.loads(line);obs=np.asarray(r['public_obs'],np.float32)
 t=time.perf_counter()
 if prof is not None:prof.enable()
 action=validate_action(pol.get_action(obs.copy()),spec)
 if prof is not None:prof.disable()
 lat.append((time.perf_counter()-t)*1000)
 z={k:v.tolist()for k,v in action.items()};h.update(json.dumps(z,sort_keys=True,separators=(',',':')).encode())
 if z!=r['action']:diff.append(rows)
 rows+=1
 if rows%288==0:print(rows,len(diff),np.mean(lat),flush=True)
d=dict(case=a.case,rooms=pol.actor.total_zones,status='complete' if rows==a.steps else 'partial',steps=rows,changed_count=len(diff),first_differences=diff[:20],mean_controller_ms=float(np.mean(lat)),p50_p95_p99_max_ms=np.quantile(lat,[.5,.95,.99,1.]).tolist(),wall_seconds=time.monotonic()-start,command_digest=h.hexdigest(),notebook_sha=hashlib.sha256(a.notebook.read_bytes()).hexdigest())
(a.out/'summary.json').write_text(json.dumps(d,indent=2));print(json.dumps(d),flush=True)
if a.flow_audit:(a.out/'flow_audit.json').write_text(json.dumps(flow_records))
if prof:
 with (a.out/'profile.txt').open('w')as f:pstats.Stats(prof,stream=f).sort_stats('cumulative').print_stats(90)
