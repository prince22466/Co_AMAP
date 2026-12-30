"""Generate diverse legal binary AHU schedules from measured source and exact
physical impulse response: opening windows, vacancy, short coasting impulses,
low-load pulse selection, tariff-shift and historical trajectory crossover.
All schedules are optimized jointly and independently measured afterward."""
import json,csv,hashlib,sys,argparse
from pathlib import Path
import numpy as np,pandas as pd
p=argparse.ArgumentParser();p.add_argument('--source',default='round2_joint_score_0_trials/round2_joint_score_m0.015');p.add_argument('--mode',default='score_inferred');p.add_argument('--out',required=True);p.add_argument('--count',type=int,default=60);a=p.parse_args();r=Path(__file__).parent;root=r.parent
m=json.load(open(root/'delayed/meta.json'));rec=json.load(open(root/'occupancy_return/episodes/singapore7/receipt.json'));names=sorted('room_'+str(i+1)for i in range(30));ai=np.array([m['zone_action_indices'][n.upper().replace('ROOM','VAV')]['supply_air_damper_percentage_command']for n in names]);groups=[np.array([names.index(n)for n in v])for v in m['ahu_zone_assignments'].values()];ahi=np.zeros(30,int)
for i,j in enumerate(groups):ahi[j]=i
order=np.array([rec['room_names'].index(n)for n in names]);xa=np.load(root/'occupancy_return/episodes/singapore7/public_X.npy',mmap_mode='r');area=xa[0,order,rec['room_features'].index('area_cells')].astype(float);area=np.where(np.isfinite(area)&(area>0),area,1.);aw=np.zeros((3,30));
for j,ii in enumerate(groups):aw[j,ii]=area[ii]/area[ii].sum()
N=864;air=rec['thermal_constants']['AIR'];rho=rec['thermal_constants']['AIR_RHO_CP'];B=[json.loads(l)for l in open(root/'delayed/results/baseline.jsonl')][:N+3];times=pd.to_datetime([q['timestamp']for q in B[:N]],utc=True);w=pd.read_csv(root/'repo/Co_Kaggle/g8/competition_material/Data/smart_buildings/weather/csv/singapore.csv');tw=pd.to_datetime(w.Time,utc=True).astype('int64').to_numpy();temp=w.TempF.to_numpy();prewx=273.15+(np.interp((times-pd.Timedelta(minutes=5)).astype('int64'),tw,temp)-32)*5/9;postwx=273.15+(np.interp(times.astype('int64'),tw,temp)-32)*5/9;obs=np.array([q['public_obs']for q in B]);init=295+5*obs[1,m['zone_temp_indices']]
qfit=np.load(r/'score_inferred_weights.npz');occ=(np.array([q['room_occ']for q in B[:N]])>0) if a.mode=='oracle'else (qfit['weight_fit']*qfit['headcount'][:,None]>.02);ocg=np.stack([occ[:,ii].any(1)for ii in groups],axis=1);hh=np.array(times.hour);wk=np.array(times.dayofweek);up=np.where(((wk<5)&(hh>=6)&(hh<19))[:,None],297.,298.)
source=[json.loads(l)for l in (r/a.source/'trace.jsonl').open()];T=np.array([x['room_temp']for x in source]);P=np.vstack([init,T[:-1]]);C=np.array([x['action']['continuous_action']for x in source]);D=np.array([x['action']['discrete_action']for x in source])[:,:3].astype(int);rc=np.clip((1+C[:,[2,5,8]])/2,0,.7);pk=np.sqrt(np.maximum(1,5*(1+C[:,[1,4,7]])));sat=295+10*C[:,[0,3,6]];sup=np.minimum(sat,rc*(P@aw.T)+(1-rc)*prewx[:,None]);A=air*pk[:,ahi]*np.maximum(.1,(C[:,ai]+1)/2)*D[:,ahi];Q=A*(sup[:,ahi]-T);meter=rc*(T@aw.T)+(1-rc)*postwx[:,None];E=np.stack([A[:,ii].sum(1)*(np.maximum(0,meter[:,j]-sat[:,j])/3.5+200/(1000*.9*rho)*pk[:,j]**2*(2-rc[:,j]))/12 for j,ii in enumerate(groups)],axis=1)
Z=np.load(r/'round2_phys_rom.npz');decay=Z['decay'];BM=Z['B'];CM=Z['C'];H=[];V=BM.copy()
for lag in range(37):H.append(CM@V);V=decay[:,None]*V
H=np.array(H);op=[]
for t in range(N):
 for g,ii in enumerate(groups):
  if not D[t,g]:continue
  k=min(36,N-t);delta=np.einsum('tij,j->ti',H[:k][:,:,ii],-Q[t,ii]);u=T[t:t+k]+delta-up[t:t+k];exc=float(np.max(np.where(occ[t:t+k],u,-100))) if occ[t:t+k].any()else -1.;original=float(np.max(np.where(occ[t:t+k],T[t:t+k]-up[t:t+k],-100))) if occ[t:t+k].any()else -1.;q=E[t,g];op.append((t,g,exc,exc-original,q,ocg[t,g]))
# Keep measured source selection as baseline; deduplicate exact D arrays.
seen={hashlib.sha256(D.tobytes()).hexdigest()};out=[];records=[]
def add(label,run,meta=None):
 run=np.asarray(run,int);h=hashlib.sha256(run.tobytes()).hexdigest()
 if h in seen:return
 seen.add(h);changes=int((run!=D).sum());out.append(dict(id='round2_sched_'+label,source=a.source,mode=a.mode,run_schedule=run.tolist(),margin=.007,outer=7,iterations=160,terminal=.004,q_trust=20.,sat_trust=20.,p_trust=2.2));records.append(dict(id='round2_sched_'+label,on=run.sum(0).tolist(),on_total=int(run.sum()),changes=changes,metadata=meta))
# Actual group occupation plus opening lead by each AHU. Unequal openings and
# climate-dependent precharge are covered by independent lead-time pairs.
for l in [0,1,2,3,4,6,9,12,18,24,36]:
 ar=ocg.copy()
 for k in range(1,l+1):ar[:-k]|=ocg[k:]
 add(f'lead_{l}',ar,{'lead':l})
for thresholds in [(1,2,1),(2,0,1),(0,1,2),(2,3,1),(1,4,2),(3,1,3),(4,2,1),(0,2,0),(1,0,2),(3,6,3),(1,6,2),(2,9,2)]:
 ar=ocg.copy()
 for g,l in enumerate(thresholds):
  for k in range(1,l+1):ar[:-k,g]|=ocg[k:,g]
 add('leadmix_'+'_'.join(map(str,thresholds)),ar,{'lead':thresholds})
# Remove unnecessary AHU run while allowing the optimizer to reallocate cooling.
# Direct no-action counterfactual is only a ranking, not a measured result.
rank=sorted(op,key=lambda q:(max(0,q[2])/(q[4]+.02),-q[4],q[0],q[1]));
for th in [.01,.03,.06,.12,.25,.5,.75,1.25,2.0]:
 for cap in [8,20,45,90]:
  run=D.copy();chosen=[]
  for t,g,exc,delta,q,oc in rank:
   if exc>th:continue
   if any(j==g and abs(k-t)<3 for k,j in chosen):continue
   run[t,g]=0;chosen.append((t,g))
   if len(chosen)>=cap:break
  add(f'coast_{th}_{cap}',run,{'threshold_K':th,'selected':chosen})
# Add nighttime preconditioning but turn off a subset of expensive low-load
# daytime steps. User specifically asked for different combinations with same
# comfort. Exact solver determines whether thermal storage makes it profitable.
for lead in [12,24,36,48]:
 ar=ocg.copy()
 for k in range(1,lead+1): ar[:-k]|=ocg[k:]
 for cap in [8,20,40]:
  run=ar.astype(int);chosen=[]
  for t,g,exc,delta,q,oc in rank:
   if not oc or hh[t]<12 or exc>.8:continue
   if any(j==g and abs(k-t)<4 for k,j in chosen):continue
   run[t,g]=0;chosen.append((t,g))
   if len(chosen)>=cap:break
  add(f'charge_{lead}_off{cap}',run,{'lead':lead,'selected':chosen})
# Real prior trajectories: retain binary variations from historically low loss
# candidates and recombine independent AHU schedules rather than copy a winner.
rows=list(csv.DictReader(open(r/'all_trajectories.csv')));don=[]
for row in rows[:80]:
 pp=r/row['path']/'trace.jsonl';rr=[json.loads(l)for l in pp.open()];u=np.array([x['action']['discrete_action']for x in rr])[:,:3];h=hashlib.sha256(u.tobytes()).hexdigest()
 if h not in [q[0]for q in don]:don.append((h,u,row['path']));add(f'hist_{len(don)}',u,{'source':row['path']})
 if len(don)>=10:break
rng=np.random.default_rng(184271)
for i in range(20):
 run=D.copy();src=[]
 for g in range(3):
  h,u,name=don[int(rng.integers(len(don)))];run[:,g]=u[:,g];src.append(name)
 add(f'cross_{i}',run,{'sources':src})
# Prioritize diversity by alternating families rather than only easiest masks.
from collections import defaultdict,deque
buckets=defaultdict(deque)
for x,y in zip(out,records):buckets[x['id'].split('_')[2]].append((x,y))
chosen=[]
while len(chosen)<a.count and any(buckets.values()):
 for k,v in buckets.items():
  if v and len(chosen)<a.count:chosen.append(v.popleft())
print('schedule candidates',len(out),'selected',len(chosen),'family counts',{k:sum(q[0]['id'].split('_')[2]==k for q in chosen)for k in buckets},flush=True)
Path(a.out).write_text(json.dumps([q[0]for q in chosen]));Path(a.out+'.receipt.json').write_text(json.dumps([q[1]for q in chosen],indent=2));(r/'round2_coast_opportunities.json').write_text(json.dumps([dict(step=int(t),ahu=int(g),peak_if_removed_K=float(exc),increase_K=float(de),saved_kWh=float(q),occupied=bool(oc))for t,g,exc,de,q,oc in rank],indent=2))
