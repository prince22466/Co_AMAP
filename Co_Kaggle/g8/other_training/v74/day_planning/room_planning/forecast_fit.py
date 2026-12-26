"""Known FIT head-to-head of clock-only and prefix-conditioned forecasts; no policy training.
Only AFTER recording forecasts at a decision do we calculate metrics on real
per-room counts including building open, opener identification and return windows."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np,json,hashlib,sys
from datetime import datetime

def slotstamp(q):
 d=datetime.fromisoformat(np.datetime_as_string(q.astype('datetime64[m]'),unit='m'))
 return d.hour+d.minute/60.,d.weekday()
def measure_forecast(case,stop,cache,episodes,notebook,overlay):
 cc=cache/(case+'.npz')
 src=episodes/case/'data.npz'
 with np.load(cc,allow_pickle=False) as x:
  pin=json.loads(cc.with_suffix('.json').read_text());assert hashlib.sha256(cc.read_bytes()).hexdigest()==pin['cache_sha256']
  assert str(x['model_sha'])==pin['model_sha256']=='22c4b3e989f5c241383fc8adc2d956dbd6c487bc50e29d707c64f649dd082938'
  assert str(x['source_data_sha'])==hashlib.sha256(src.read_bytes()).hexdigest()
  posterior=x['p'][:stop];head=x['head'][:stop];supported=x['supported'][:stop].all(axis=1);clock=x['decision_time'][:stop].astype('datetime64[m]')
 n=posterior.shape[1]; H=(3,6,12,24)
 outputs={}
 code=json.loads(notebook.read_text());ns={'__name__':'model_module'}
 source=''.join(code['cells'][1]['source']);source=source[source.index('V72_TRAJECTORY_WEIGHT_SHA ='):source.index('class V72TrajectoryBackend:')];source=source[:source.index('class V72TrajectoryFinalReliabilityInference')];ns['np']=np;exec(compile(source,'<frozen>','exec'),ns);exec(overlay.read_text().split('class AdaptiveBuildingActor')[0],ns)
 hist=ns['V72TrajectoryHistory']()
 for t in range(stop):
  if not supported[t]:hist.reset();continue
  hour,dow=slotstamp(clock[t]);p=posterior[t,:,:int(head[t])+1]
  cp=hist.step(p,None,head[t],hour,dow,None)
  if not cp.get('supported') or hist._last_tick is None:continue
  s=(hist._last_tick-1)%288
  if s==287:continue
  f=ns['day_count_mixture'](hist,n,s,s+1,min(288,s+max(H)+1),float(head[t]))
  if f is None:continue
  donors=[a for a in hist._completed[hist._group] if np.all(a[2])];assert len(donors)>=3
  for L in H:
   if L>len(f) or t+L>=stop:continue
   clock_mass=np.stack([1.-a[0][s+L,:,0] for a in donors]).mean(0)
   clock_mu=np.stack([a[0][s+L]@np.arange(a[0].shape[2],dtype=float) for a in donors]).mean(0)
   mix=f[L-1];assoc=(1.-mix[:,0],mix@np.arange(mix.shape[1],dtype=float))
   outputs[t+L,L]=(assoc,(clock_mass,clock_mu))
 # Scoring only. NO access to truth before predictions frozen.
 with np.load(src) as z:y=z['count_now'][:stop];assert np.array_equal(y.sum(1),head)
 idx=np.arange(stop);dt=clock.astype('datetime64[D]');opens=np.zeros(stop,bool);re=np.zeros_like(y,bool)
 for day in np.unique(dt):
  x=np.where(dt==day)[0];occ=np.where(y[x].sum(1)>0)[0]
  if len(occ):opens[x[occ[0]:occ[0]+3]]=True
  for j in range(n):
   oi=(y[x,j]>0)
   on=np.where(oi&~np.r_[False,oi[:-1]])[0]
   for o in on[1:]:re[x[o:o+3],j]=True
 from collections import defaultdict
 agg=defaultdict(lambda:np.zeros(13,float))
 for (t,L),(m,c) in outputs.items():
  z=y[t];occ=z>0
  for name,(p,mu) in (('trajectory',m),('clock',c)):
   for phase,sel in [('all',np.ones(n,bool)),('first15',np.full(n,opens[t])),('reopening15',re[t])]:
    if not sel.any():continue
    a=agg[f'{L*5}:{phase}:{name}'];a[0]+=sel.sum();a[1]+=((p[sel]-occ[sel])**2).sum();a[2]+=abs(mu[sel]-z[sel]).sum()
    a[3]+=occ[sel].sum();positive=sel&occ;a[4]+=abs(mu[positive]-z[positive]).sum()
    a[5]+=1
    if opens[t] and phase=='first15' and occ.any():
     # Top-1 credit if the largest predicted expected count identifies an occupied room.
     a[6]+=1
     order=np.argsort(-mu,kind='stable')
     # Fractional top-1 tie credit prevents zero-profile room index advantages.
     tie=mu>=float(np.max(mu))-1e-8
     a[7]+=float(occ[tie].mean())
     a[8]+=float(np.mean(occ[order[:min(2,n)]])) # precision at 2
     a[9]+=int(occ.sum()==1)
     if occ.sum()==1:a[10]+=float(occ[tie].mean())
     a[11]+=int(np.max(mu)<=1e-6)
     a[12]+=np.abs(mu-z).sum()
 return {k:v.tolist() for k,v in agg.items()}
if __name__=='__main__':
 import argparse
 q=argparse.ArgumentParser(description=__doc__);q.add_argument('--case',required=True);q.add_argument('--steps',type=int,default=2592);
 for k in ('cache','episodes','notebook','overlay','output'):q.add_argument('--'+k,type=Path,required=True)
 a=q.parse_args();out=measure_forecast(a.case,a.steps,a.cache,a.episodes,a.notebook,a.overlay);a.output.write_text(json.dumps(out))
