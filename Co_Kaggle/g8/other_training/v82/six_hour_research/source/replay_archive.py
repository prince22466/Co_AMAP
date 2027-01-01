"""Replay a selected archived action trajectory in the pinned stock simulator.
Features derived exclusively from observation and actual prior commands.
The archive's retrospective scores are offline training targets only.
"""
import argparse,json,os,random,sys,time,socket
from pathlib import Path
from datetime import datetime
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--index',type=int,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--deadline',type=float,required=True);a=p.parse_args()
R=Path(__file__).parent.resolve();root=R.parent;repo=root/'repo';archive=a.archive.resolve();out=a.out.resolve()
inv=json.loads((root/'attempt_5/compute.json').read_text())
assert inv['date']=='2027-01-01' and inv['authorized_minutes']==360 and inv['resources'][0]['hostname']==socket.gethostname() and time.time()<a.deadline<=datetime.fromisoformat(inv['absolute_deadline_utc']).timestamp()
data=repo/'Co_Kaggle/g8/competition_material/Data';os.chdir(data);sys.path[:0]=[str(data),str(repo),str(R),str(root/'attempt_5')]
from Co_Kaggle.g8.rl.common.simulator import load_controller,validate_action
from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data
from energy_balance import install
from teacher_features import TeacherStream,teacher_target
install('stock');random.seed(184271);np.random.seed(184271)
cfg=data/'smart_buildings/training_scenarios/building_train_8/singapore_7/config.gin'
env=load_hybrid_environment(cfg);env.metrics_path=None;env._occupancy_normalization_constant=125.
meta=create_building_meta_data(env,cfg.parent);spec=env.action_spec();cl=load_controller(81,path=repo/'Co_Kaggle/g8/submissions/submission-nb - Version 81.ipynb');pol=cl(meta,spec);stream=TeacherStream(pol.baseline,pol.actor._decode_time)
with np.load(archive,allow_pickle=False)as z:
 C=z['continuous_action'][a.index];D=z['discrete_action'][a.index];L=z['loss_components'][a.index];names=z['loss_component_names'].tolist();ident=str(z['ids'][a.index]);times=z['timestamps']
assert C.shape==(864,71)and D.shape==(864,4)
obs,_=env.reset();prev=None;X=[];G=[];Q=[];S=[];loss=[];active=[];steps=[];maxdelta=0.;store_sum=0.;actual_sum=0.;start=time.monotonic()
for i in range(len(C)):
 if time.time()>a.deadline-15:break
 f=stream.frame(obs,prev);act=validate_action({'continuous_action':C[i].copy(),'discrete_action':D[i].astype(np.int32)},spec)
 obs,rew,done,trunc,_=env.step(act);actual=-float(rew)
 assert str(env.current_simulation_timestamp)[:19]==str(times[i])[:19]
 stored=float(L[i,names.index('total')]);maxdelta=max(maxdelta,abs(actual-stored));store_sum+=stored;actual_sum+=actual
 if maxdelta>3.e-6:raise RuntimeError(('archive loss mismatch',i,actual,stored,ident))
 if f is not None:
  q,ss=teacher_target(f,pol.baseline,act)
  X.append(f['X']);G.append(f['G']);Q.append(q);S.append(ss);loss.append(actual);active.append(f['now']or f['soon']);steps.append(i)
 prev=act
env.close()
if i+1!=864:raise RuntimeError('incomplete')
mean_error=abs(actual_sum-store_sum)/864
if mean_error>1.e-7:raise RuntimeError(('mean archive loss mismatch',mean_error,ident))
np.savez_compressed(out,X=np.asarray(X,np.float32),G=np.asarray(G,np.float32),Q=np.asarray(Q,np.float32),S=np.asarray(S,np.float32),loss=np.asarray(loss,float),active=np.asarray(active,bool),steps=np.asarray(steps,int),id=np.asarray(ident),loss_error=np.asarray(maxdelta),mean_loss_error=np.asarray(mean_error))
print(json.dumps(dict(id=ident,steps=len(steps),mean_loss=float(np.mean(loss)),max_archive_loss_error=maxdelta,mean_archive_loss_error=mean_error,seconds=time.monotonic()-start)),flush=True)
