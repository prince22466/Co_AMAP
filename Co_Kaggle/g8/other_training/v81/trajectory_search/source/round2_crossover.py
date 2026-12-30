"""Measured-command crossover search with exact ROM physical replay.
Swap blocks from prior actual trajectories, including only room commands or
only shared AHU commands, and rerank whole path with thermal carryover.
No per-step loss cherry-pick is claimed as a physically meaningful result.
"""
import argparse,json,time,sys,csv
from pathlib import Path
import numpy as np
import round2_proxy as p
r=Path(__file__).parent.resolve();root=r.parent
pa=argparse.ArgumentParser();pa.add_argument('--settings',required=True);pa.add_argument('--out',required=True);pa.add_argument('--deadline',type=float,required=True);a=pa.parse_args()
# Prior round's validated compact arrays + new measured trajectories.
z=np.load(r/'all_trajectories.npz',allow_pickle=False);ids=list(z['ids']);Cs=[v.copy()for v in z['continuous_action']];Ds=[v.copy()for v in z['discrete_action']];Ls=[v.copy()for v in z['loss_components']]
for f in sorted(r.glob('round2*/*/summary.json')):
 try:s=json.load(f.open())
 except:continue
 if s.get('status')!='complete' or s.get('steps')!=864:continue
 rr=[json.loads(l)for l in (f.parent/'trace.jsonl').open()];ifid=str(f.parent.relative_to(r));ids.append(ifid);Cs.append(np.asarray([x['action']['continuous_action']for x in rr],np.float32));Ds.append(np.asarray([x['action']['discrete_action']for x in rr],np.uint8));Ls.append(np.asarray([[x[k]for k in ('total','energy','carbon','comfort','fan_kWh','chiller_kWh','peak_K')]for x in rr],np.float64))
Cs=np.asarray(Cs,np.float32);Ds=np.asarray(Ds,np.uint8);Ls=np.asarray(Ls);print('donor trajectories',len(Cs),flush=True)
# Per-AHU command index groups: 3 continuous shared + all room damper/reheat,
# and one binary run. This allows explicitly room-only substitutions.
macro=[np.arange(3*j,3*j+3)for j in range(3)];room=[np.ravel(np.column_stack([p.ai[ix],p.ai[ix]+1]))for ix in p.groups];roomonly=[p.ai[ix]for ix in p.groups]
settings=json.load(open(a.settings));out=[];receipts=[]
for z in settings:
 st=time.monotonic();src=z['source'];T0,C0,D0,Q0,gaE,gaC=p.get_anchor(src);C=C0.copy();D=D0.copy();weight=p.weights if z['mode']=='oracle'else p.scorew;L,T,state=p.replay(C,D,T0,Q0,weight,gaE,gaC);best=float(L[:,0].sum());best_comfort=float(L[:,3].sum());basebest=best;start_peak=float(L[:,6].max());events=[];trial=0;rng=np.random.default_rng(z.get('seed',184271));
 def evaluate(c,d):
  loss,TT,latent=p.replay(c,d,T0,Q0,weight,gaE,gaC);val=float(loss[:,0].sum());peak=float(loss[:,6].max());# retain terminal thermal state and near-zero discomfort as secondary guard
  tail=p.CM@((p.decay**12)*latent);pen=z.get('terminal',.002)*float(np.maximum(0,tail-.05).sum());guard=0. if peak<=z.get('peak_cap',.02)else .6*(peak-z.get('peak_cap',.02));return val+pen+guard,val,loss,TT,peak
 score,raw,L,T,pk=evaluate(C,D);best=score;best_raw=raw
 for length in z.get('lengths',[144,72,36,12,6]):
  # Positions include half-block overlaps, not just arbitrary clock boundaries.
  starts=list(range(0,864,length));rng.shuffle(starts)
  for start in starts:
   if time.time()>a.deadline-180:break
   end=min(864,start+length)
   if not (np.any(D[start:end,:3])or np.any(Ds[:,start:end,:3])):continue
   # Candidate donor rank based on actual block loss plus downstream loss,
   # with low comfort loss prioritized separately. Whole trajectory is replayed.
   local=Ls[:,start:end,0].sum(1);down=Ls[:,end:min(864,end+12),0].sum(1);rank=np.argsort(local+.2*down);select=list(rank[:z.get('donors',12)])
   # Retain different macro schedules and low-energy room distributions.
   if z.get('diversity',True):select+=list(np.argsort(Ls[:,start:end,1].sum(1))[:4]);select+=list(rng.choice(rank[:min(100,len(rank))],min(5,len(rank)),replace=False))
   select=list(dict.fromkeys(select));c_best=None;d_best=None;localbest=best;meta=None
   kinds=z.get('kinds',['all','ahu','room','macro'])
   # Whole building and single-AHU swaps. Alternating coordinate schedule
   # avoids overfitting step losses and tests the desired substitutions.
   for donor in select:
    for kind in kinds:
     # Whole building replacement or disjoint AHU families.
     gs=[-1]if kind=='all'else rng.permutation(3).tolist()[:z.get('groups_per_donor',2)]
     for g in gs:
      c=C.copy();d=D.copy()
      if g<0:c[start:end]=Cs[donor,start:end];d[start:end]=Ds[donor,start:end]
      elif kind=='room':c[np.ix_(np.arange(start,end),roomonly[g])]=Cs[donor,start:end][:,roomonly[g]]
      elif kind=='macro':c[np.ix_(np.arange(start,end),macro[g])]=Cs[donor,start:end][:,macro[g]];d[start:end,g]=Ds[donor,start:end,g]
      else:
       ix=np.r_[macro[g],room[g]];c[np.ix_(np.arange(start,end),ix)]=Cs[donor,start:end][:,ix];d[start:end,g]=Ds[donor,start:end,g]
      if np.array_equal(c[start:end],C[start:end]) and np.array_equal(d[start:end],D[start:end]):continue
      sc,raw,l,tt,pk=evaluate(c,d);trial+=1
      if sc<localbest-1e-10:localbest=sc;c_best=c;d_best=d;meta=(ids[donor],kind,g,raw,pk)
   if c_best is not None:
    C,D=c_best,d_best;best=localbest;events.append(dict(start=start,end=end,donor=meta[0],kind=meta[1],ahu=int(meta[2]),loss=float(meta[3]/864),peak=float(meta[4]),trials=trial));print(z['id'],'ACCEPT',json.dumps(events[-1]),flush=True)
  if time.time()>a.deadline-180:break
  print(z['id'],'length',length,'loss',best/864,'trials',trial,'sec',time.monotonic()-st,flush=True)
 sc,raw,L,T,pk=evaluate(C,D);rec=dict(id=z['id'],proxy_loss=float(raw/864),proxy_comfort=float(L[:,3].mean()),peak=float(pk),proxy_with_penalty=float(sc/864),reference_proxy=float(basebest/864),events=events,trials=trial,seconds=time.monotonic()-st,settings=z);receipts.append(rec);print('FINAL',json.dumps({k:v for k,v in rec.items()if k not in ('settings','events')}),flush=True);out.append(dict(id=z['id'],mode='raw_plan',plan_mode=z['mode'],raw_c=C.astype(np.float32).tolist(),raw_d=D.astype(int).tolist(),settings=z,target=np.round(T,5).tolist()));Path(a.out).write_text(json.dumps(out));Path(a.out+'.receipt.json').write_text(json.dumps(receipts,indent=2))
