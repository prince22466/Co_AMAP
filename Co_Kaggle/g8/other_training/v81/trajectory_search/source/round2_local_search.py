"""Large same-state action menu with exact full-path validation in fast ROM.
Generate coordinated room dampers and shared AHU settings; retain only changes
that improve the entire trajectory. Occ oracle allowed solely for offline study.
"""
import argparse,json,time,sys
from pathlib import Path
import numpy as np
import round2_proxy as p
from round2_room_first import fit_rooms
r=Path(__file__).parent.resolve()
pa=argparse.ArgumentParser();pa.add_argument('--settings',required=True);pa.add_argument('--out',required=True);pa.add_argument('--deadline',type=float,required=True);a=pa.parse_args();out=[];receipts=[]
Gg=np.stack([p.G[np.ix_(ii,ii)]for ii in p.groups]);
for z in json.load(open(a.settings)):
 if time.time()>a.deadline-240:break
 st=time.monotonic();T0,C0,D0,Q0,gaE,gaC=p.get_anchor(z['source']);C=C0.copy();D=D0.copy();weight=p.weights if z['mode']=='oracle'else p.scorew;occupation=weight>0;wait=np.full((864,30),999,int)
 for t in range(863,-1,-1):wait[t]=np.where(occupation[t],0,np.minimum(999,wait[t+1]+1)if t<863 else 999)
 def evaluate(c,d):
  loss,TT,latent=p.replay(c,d,T0,Q0,weight,gaE,gaC);raw=float(loss[:,0].sum());pk=float(loss[:,6].max());tail=p.CM@((p.decay**12)*latent);pen=z.get('terminal',.003)*float(np.maximum(0,tail-.03).sum());guard=0. if pk<=z.get('peak_cap',.005)else 1.0*(pk-z.get('peak_cap',.005));return raw+pen+guard,loss,TT,pk
 best,L,T,pk=evaluate(C,D);ref=best;events=[];trial=0;rng=np.random.default_rng(z.get('seed',184271));
 def allq():return p.physical_q(T,C,D)[0]
 Q=allq();marg=z.get('margin',.003);target=np.where(occupation,p.upper[:,None]-marg,np.minimum(303.,p.upper[:,None]+z.get('ramp',.25)*wait));
 # Candidate blocks include all active AHU-times and choose a reproducible
 # order; larger blocks use otherwise identical room-vs-macro combinations.
 for length in z.get('lengths',[1,3,6]):
  candidates=[(t,g)for t in range(0,864,length)for g in range(3)if np.any(D[t:t+length,g])]
  # Rank source high energy and sparse occupancy as most promising.
  rng.shuffle(candidates);candidates.sort(key=lambda x:-(float(np.sum(L[x[0]:x[0]+length,4:6]))*(1+0.3*np.mean(~occupation[x[0]:x[0]+length][:,p.groups[x[1]]]))))
  for start,g in candidates[:z.get('blocks_per_pass',400)]:
   if trial>=z.get('max_trials',12000)or time.time()>a.deadline-180:break
   end=min(864,start+length);ix=p.groups[g];mat=Gg[g];loc=[]
   # Candidate shared supply modes plus explicit room-only and pressure-only
   # alternatives. Match current occupied comfort, relax vacant targets only
   # to the next-arrival bound. This tests effect-equivalent combos, not raw
   # random command noise.
   base_sat=295+10*C[start,3*g];base_pk=np.sqrt(max(1,5*(1+C[start,3*g+1])));base_rc=np.clip((1+C[start,3*g+2])/2,0,.7)
   moves=[('room',0.,0.,0.),('room',0.,0.,.04),('room',0.,0.,.15),('room',0.,0.,.5)]
   for sh in z.get('shifts',[-3,-1,-.25,.25,1,3]):moves.append(('joint',sh,0.,0.));moves.append(('joint',sh,0.,.20))
   for pp in [1.,1.15,1.35,1.6,2.0]:moves.append(('pressure',0.,pp,0.))
   if length<=3:moves.append(('off',0.,0.,0.))
   for kind,shift,preset,relax in moves:
    c=C.copy();d=D.copy();local_cost=0.;valid=True
    for t in range(start,end):
     # Same preceding state as incumbent; new entire path evaluated after.
     F=T[t,ix]-mat@Q[t,ix];prev=p.init if t==0 else T[t-1];ret=p.aw[g]@prev;sat=295+10*C[t,3*g];pk=np.sqrt(max(1,5*(1+C[t,3*g+1])));rc=np.clip((1+C[t,3*g+2])/2,0,.7)
     # Do not force equipment ON in a previously OFF interval merely for a
     # mutation. OFF changes explicitly tested only with actual full replay.
     if not D[t,g]:continue
     if kind=='off':temp=F;flow=np.zeros(10);d[t,g]=0;c[t,p.ai[ix]]=-1;c[t,3*g:3*g+3]=[1,-1,.4]
     else:
      if kind=='joint':sat=np.clip(sat+shift,285,305)
      if kind=='pressure':pk=preset
      S=min(sat,rc*ret+(1-rc)*p.prewx[t]);tar=np.where(occupation[t,ix],np.minimum(target[t,ix],T[t,ix]+relax),np.minimum(target[t,ix],T[t,ix]+max(.03,relax*2+.1)))
      # Target never cold if original already below occupied lower limit.
      tt,qq,flow=fit_rooms(F,mat,S,pk,tar,5);temp=tt
      # Pressure can be lowered further by increasing selective dampers with
      # identical flow, if no room needs a setting above 100%.
      if kind!='room':pknew=max(1.,flow.max()/p.air);pk=min(pk,pknew)
      c[t,p.ai[ix]]=2*np.clip(flow/(p.air*pk),.1,1.)-1;c[t,3*g]=(sat-295)/10;c[t,3*g+1]=pk**2/5.-1;c[t,3*g+2]=2*rc-1
     dev=np.maximum(0,np.maximum(temp-p.upper[t],p.lower[t]-temp));dis=.6*np.dot(weight[t,ix],np.where(dev<=5,dev/5.,1+(dev-5.)**2/25));
     mix=rc*(p.aw[g,ix]@temp)+(1-rc)*p.postwx[t];cost=p.w[t]/12.*flow.sum()*(max(0,mix-sat)/3.5+p.fanconst*pk*pk*(2-rc));local_cost+=cost+dis+.01*np.sum(np.maximum(0,temp-target[t,ix])*(wait[t,ix]<=2))
    if np.array_equal(c[start:end],C[start:end])and np.array_equal(d[start:end],D[start:end]):continue
    loc.append((local_cost,kind,shift,preset,relax,c,d))
   # Rank cheap comfort-preserving local moves, then validate full trajectory
   # (including all later thermal effects) with exact physical proxy.
   loc.sort(key=lambda q:q[0]);select=loc[:z.get('menu_top',4)];
   if z.get('diversity',True):
    for k in ('room','joint','pressure','off'):
     v=next((x for x in loc if x[1]==k),None)
     if v is not None and not any(v is u for u in select):select.append(v)
   bestloc=best;winner=None
   for vv in select:
    c,d=vv[5],vv[6];score,LL,TT,pk=evaluate(c,d);trial+=1
    if score<bestloc-1e-10:bestloc=score;winner=(c,d,LL,TT,pk,vv)
   if winner is not None:
    C,D,L,T,pk,vv=winner;best=bestloc;Q=allq();ev=dict(start=start,end=end,ahu=g+1,kind=vv[1],SAT_shift=vv[2],pressure_peak=vv[3],relax=vv[4],proxy_loss=float(L[:,0].mean()),peak=float(pk),trials=trial);events.append(ev)
    if len(events)%10==1:print(z['id'],'ACCEPT',json.dumps(ev),flush=True)
  print(z['id'],'length',length,'loss',float(L[:,0].mean()),'trials',trial,'accepted',len(events),'seconds',time.monotonic()-st,flush=True)
  if trial>=z.get('max_trials',12000)or time.time()>a.deadline-180:break
 rec=dict(id=z['id'],proxy_loss=float(L[:,0].mean()),proxy_comfort=float(L[:,3].mean()),peak=float(L[:,6].max()),trials=trial,events=events,seconds=time.monotonic()-st,settings=z);receipts.append(rec);print('FINAL',json.dumps({k:v for k,v in rec.items()if k not in ('settings','events')}),flush=True);out.append(dict(id=z['id'],mode='raw_plan',plan_mode=z['mode'],raw_c=np.clip(C,-1,1).astype(np.float32).tolist(),raw_d=D.astype(int).tolist(),settings=z,target=np.round(T,5).tolist()));Path(a.out).write_text(json.dumps(out));Path(a.out+'.receipt.json').write_text(json.dumps(receipts,indent=2))
