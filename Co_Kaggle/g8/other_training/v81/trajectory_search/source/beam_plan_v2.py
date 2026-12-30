"""Retrospective whole-trajectory beam search over legal AHU/room commands.
Balances actual fitted thermal-state propagation, actuator floors, fan/chiller
cost, and occupancy-weighted temperature shortfall. No simulated future
readings are fed into real controller; predicted plan is independently replayed.
Oracle and score-inferred occupancy are explicitly distinct experiments."""
import argparse,json,sys,time,math
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--settings',required=True);p.add_argument('--out',required=True);p.add_argument('--deadline',type=float,required=True);a=p.parse_args()
r=Path(__file__).parent.resolve();root=r.parent
m=json.load(open(root/'delayed/meta.json'));f=json.load(open(r/'thermal_fit.json'));rec=json.load(open(root/'occupancy_return/episodes/singapore7/receipt.json'))
R=30;N=864;names=sorted('room_'+str(i+1)for i in range(R));ai=np.array([m['zone_action_indices'][n.upper().replace('ROOM','VAV')]['supply_air_damper_percentage_command']for n in names])
groups=[np.array([names.index(n)for n in v])for v in m['ahu_zone_assignments'].values()];ahi=np.zeros(R,int)
for j,ix in enumerate(groups):ahi[ix]=j
order=np.array([rec['room_names'].index(n)for n in names]);xa=np.load(root/'occupancy_return/episodes/singapore7/public_X.npy',mmap_mode='r')
area=xa[0,order,rec['room_features'].index('area_cells')].astype(float);area=np.where(np.isfinite(area)&(area>0),area,1.)
B=[json.loads(l)for l in open(root/'delayed/results/baseline.jsonl')][:N+3]
obs=np.array([b['public_obs']for b in B],float);tr=295+5*obs[:,m['zone_temp_indices']]
T=tr[2:N+2];Pre=tr[1:N+1];weather=obs[:N,[184,199,214]];weather=np.where(weather>200,weather,295+10*weather)
C=np.array([b['action']['continuous_action'] for b in B[:N]],float);D=np.array([b['action']['discrete_action']for b in B[:N]])
A=rec['thermal_constants']['AIR'];rho=rec['thermal_constants']['AIR_RHO_CP']
peak=np.sqrt(np.maximum(1,5*(1+C[:,[1,4,7]])));flow=A*peak[:,ahi]*np.maximum(.1,(1+C[:,ai])/2)*D[:,:3][:,ahi]
S=np.zeros((N,3));mix=np.zeros((N,3))
for j,ix in enumerate(groups):
 rc=np.clip((1+C[:,2+3*j])/2,0,.7);ret=(Pre[:,ix]*area[ix]).sum(1)/area[ix].sum()
 mix[:,j]=rc*ret+(1-rc)*weather[:,j];S[:,j]=np.minimum(295+10*C[:,3*j],mix[:,j])
Q0=flow*(S[:,ahi]-T)
CO=np.array([b['room_occ']for b in B[:N]],float)
from datetime import datetime,timedelta
clock=[datetime.fromisoformat(b['timestamp'])-timedelta(minutes=5)for b in B[:N]]
slot=np.array([t.hour*12+t.minute//5 for t in clock]);day=np.array([t.weekday()for t in clock]);hour=slot//12
price=np.where((day>=5)|(hour<6)|(hour>=19),16.,np.where(hour<12,18.,20.))
carbon=np.array([88.1,88.0,87.9,87.8,88.0,88.2,89.7,94.,98.86,100.79,101.39,101.78,102.59,103.44,104.14,104.74,102.07,97.04,93.58,92.46,91.73,90.69,89.77,89.0])[hour]
fan=np.array([b['fan_kWh']for b in B[:N]]);chill=np.array([b['chiller_kWh']for b in B[:N]]);active=fan+chill>.005
ec=np.array([b['energy']for b in B[:N]]);ca=np.array([b['carbon']for b in B[:N]])
# Exact competition price/carbon normalizers for metered electricity.
scored=[datetime.fromisoformat(x['timestamp']) for x in B[:N]]
hh=np.array([v.hour for v in scored]);dd=np.array([v.weekday()for v in scored])
pr=np.where((dd>=5)|(hh<6)|(hh>=19),.16,np.where(hh<12,.18,.20))
ci=np.array([88.19666493,87.79190866,87.87607686,87.83054163,88.00279618,88.19648183,89.70663283,93.97947901,98.85868291,100.7853521,101.3866866,101.7795612,102.5919168,103.4403736,104.1380294,104.7359292,102.0714466,97.04226176,93.57895651,92.46355045,91.72914657,90.69209747,89.76552213,88.99950995])[hh]/1000.
w=.2*pr/(20.*pr+51.25*7.19/293.07107)+.2*ci/(20.*ci+51.25*53.12/293.07107)
# Standby gas roughly constant; included only in reported proxy.
standby_proxy=float(np.maximum(0,(ec+ca)-(fan+chill)*w).mean())
coef=np.array(f['coef']);taus=np.array(f['taus']);L=len(taus)
source=[json.loads(l)for l in open(r/'phase2/oracle_fit_l1_m0.08_v2/trace.jsonl')]
sourceT=np.array([x['room_temp']for x in source]);dev_source=sourceT-T

def plan_group(j,z,occupied,weights,refT):
 ix=groups[j];n=len(ix);g=coef[ix,-1];co=coef[ix,:-1];ar=area[ix];ar=ar/ar.sum()
 target=np.where(occupied[:,ix],297-z.get('margin',.08),z.get('vac_max',303.))
 wait=np.full((N,n),999,int)
 for t in range(N-1,-1,-1):wait[t]=np.where(occupied[t,ix],0,np.minimum(999,wait[t+1]+1)if t+1<N else 999)
 if z.get('terminal',True):target[-1]=np.minimum(target[-1],np.maximum(297.,T[-1,ix]+.02))
 K=z.get('width',24);depths=np.asarray(z.get('depths',[0.,.2,.4,.7,1.,1.4]),float)
 supplies=np.asarray(z.get('supplies',[285.,286.,288.,290.,292.,294.]),float)
 # Pair each flexible room cooling depth with every common SAT.
 # Enumerate lower-pressure corners and positive/negative target changes.
 pscales=np.asarray(z.get('pressure_scales',[1.,.8]),float)
 depths=np.r_[depths,z.get('relax_depths',[-.03,-.08])]
 dep=np.repeat(depths,len(supplies)*len(pscales))
 sat_grid=np.tile(np.repeat(supplies,len(pscales)),len(depths))
 ps=np.tile(pscales,len(depths)*len(supplies));M=len(dep)+1
 # Additional off action is index 0. Store beam parents + selected temps,
 # flows, shared commands for exact replay of chosen predicted trajectory.
 anc=[];temp_hist=[];shared_hist=[];cost_hist=[];air_hist=[]
 dprev=np.zeros((1,n));ema=np.zeros((1,L,n));cost=np.zeros(1);elec=np.zeros(1);discomfort=np.zeros(1)
 source_delta=refT-T
 for t in range(N):
  if time.time()>a.deadline-120:raise TimeoutError('beam deadline')
  k=len(cost)
  pre=Pre[t,ix]+dprev
  same=(dprev*ar).sum(1)
  other=(np.sum(source_delta[max(t-1,0)]*area)-np.sum(source_delta[max(t-1,0),ix]*area[ix]))/area.sum()
  glob=other+same*area[ix].sum()/area.sum()
  # EMA is the last measured/predicted deviation's exponential history.
  fd=dprev*co[:,0]+(ema*co[:,1:1+L].T[None,:,:]).sum(1)+same[:,None]*co[:,-2]+glob[:,None]*co[:,-1]
  F=T[t,ix]+fd-g*Q0[t,ix]
  ret=(pre*ar).sum(1);outer=weather[t,j];rc=np.where(outer<ret,0.,.7);mixed=rc*ret+(1-rc)*outer
  # Candidate warming while vacant only; lead is a controllable deadline.
  lead=z.get('lead',3);readiness=np.where(wait[t]<=lead,297.-z.get('margin',.08)+z.get('ramp',.35)*wait[t],target[t])
  readiness=np.minimum(target[t],readiness)
  # Active & upcoming rooms get alternative cold depths to support
  # future coasting. Other rooms get only necessary minimum airflow.
  flex=(wait[t]<=lead)
  # For negative depths let lower-weight person fractions relax at
  # different levels; official discomfort remains in beam objective.
  scale_relax=np.clip(1./np.maximum(.3,weights[t,ix]*R),.25,2.0)
  adj=np.where(dep[:,None]>=0,dep[:,None],dep[:,None]*scale_relax[None,:])
  tar=np.maximum(294.15,readiness[None,None,:]-adj[None,:,:]*flex[None,None,:])
  # For room return just outside the immediate horizon, slow drift and
  # cheaper-price cooling can be selected via terminal value.
  sup=np.minimum(sat_grid[None,:],mixed[:,None])
  den=g[None,None,:]*(tar-sup[:,:,None])
  need=np.maximum(0,(F[:,None,:]-tar))/np.maximum(.1,den)
  need=np.where((F[:,None,:]>tar)&(den<=.1),100.,need)
  pk=np.clip(need.max(-1)/A*ps[None,:],1.,z.get('peak_cap',np.sqrt(10.)))
  af=np.maximum(A*.1*pk[:,:,None],np.minimum(need,A*pk[:,:,None]))
  nextT=(F[:,None,:]+g*af*sup[:,:,None])/(1+g*af)
  pwr=af.sum(-1)*(200./(1000*.9*rho)*(2-rc[:,None])*pk**2+np.maximum(0,mixed[:,None]-sup)/3.5)
  # OFF candidate is a true physical no-flow action.
  nt=np.concatenate([F[:,None,:],nextT],axis=1)
  af=np.concatenate([np.zeros((k,1,n)),af],axis=1)
  pwr=np.concatenate([np.zeros((k,1)),pwr],axis=1)
  pks=np.concatenate([np.zeros((k,1)),pk],axis=1)
  sats=np.concatenate([np.full((k,1),305.),np.broadcast_to(sat_grid,(k,M-1))],axis=1)
  rcs=np.broadcast_to(rc[:,None],(k,M)).copy()
  dev=np.maximum(0,np.maximum(nt-297.0,294.0-nt))
  sh=np.where(dev<=5,dev/5.,1.+((dev-5.)/5.)**2)
  dis=.6*(sh*weights[t,ix][None,None,:]).sum(-1)
  # Additional operational margin protects predicted occupancy, not a change
  # in official cost: penalize excess beyond the conservative band in proxy.
  safety=z.get('safety_mult',1.)
  dis+=safety*.6*(np.maximum(0,nt-target[t])*weights[t,ix][None,None,:]).sum(-1)/5.
  # Terminal on chosen period prevents resting future morning capacity on a
  # warmer building state. The terminal term is diagnostic, not measured.
  if t==N-1 and z.get('terminal',True):dis+=.01*np.maximum(0,nt-target[t]).sum(-1)
  e=w[t]*pwr/12.
  nc=cost[:,None]+e+dis
  nd=nt-T[t,ix];ne=ema[:,None,:,:]+(nd[:,:,None,:]-ema[:,None,:,:])/taus[None,None,:,None]
  # Future value: warmer than reference may require later cooling. Credit
  # stored coolth only when return is imminent; based on fitted capacity and
  # actual tariffs, with a configurable rollout weight for ablation.
  discount=np.exp(-np.minimum(200,wait[t])/z.get('discount_slots',36.))
  hval=(nd-(refT[t,ix]-T[t,ix]))/g
  # Difference in free-temperature memory; long time constants discounted.
  hval+=.3*(ne[:,:,-2,:]-(source_delta[t,ix]))/g
  value=w[t]/12.*(hval*discount[None,None,:]).sum(-1)/3.5*z.get('value_mult',2.)
  # Predicted severe room deviations are unacceptable even from cold start;
  # active occupancy weighted comfort still distinguishes small differences.
  bad=(nt<289)|(nt>307)|((weights[t,ix][None,None,:]>0)&(dev>z.get('max_dev',1.0)))
  rank=nc+value+np.where(bad.any(-1),1000.,0.)
  if t==N-1:rank=nc+np.where(bad.any(-1),1000.,0.)
  idx=np.argsort(rank.ravel(),kind='stable')
  sel=[];keys=set();roundK=z.get('diversity_K',.05)
  # Select diverse thermal/fabric states rather than multiple almost
  # identical SAT/damper combinations.
  for u in idx:
   a0,b0=divmod(int(u),M)
   key=tuple(np.round(nt[a0,b0]/roundK).astype(int))+tuple(np.round(ne[a0,b0,-2]/.15).astype(int))
   if key in keys:continue
   keys.add(key);sel.append(int(u))
   if len(sel)>=K:break
  q=np.asarray(sel);pa=q//M;ac=q%M
  dprev=nd[pa,ac];ema=ne[pa,ac];cost=nc[pa,ac];elec=elec[pa]+e[pa,ac];discomfort=discomfort[pa]+dis[pa,ac]
  anc.append(pa.copy());temp_hist.append(nt[pa,ac].copy());air_hist.append(af[pa,ac].copy())
  shcmd=np.stack([(sats[pa,ac]-295)/10,np.where(ac==0,-1.,pks[pa,ac]**2/5.-1),np.where(ac==0,1.,2*rcs[pa,ac]-1),(ac!=0).astype(float)],1)
  shared_hist.append(shcmd);cost_hist.append(cost.copy())
 choose=int(np.argmin(cost));final_cost=float(cost[choose]);final_energy=float(elec[choose]);final_dis=float(discomfort[choose])
 Tplan=np.zeros((N,n));sh=np.zeros((N,4));fl=np.zeros((N,n))
 for t in range(N-1,-1,-1):
  Tplan[t]=temp_hist[t][choose];sh[t]=shared_hist[t][choose];fl[t]=air_hist[t][choose];choose=int(anc[t][choose])
 return Tplan,sh,fl,final_cost,final_energy,final_dis

settings=json.load(open(a.settings));pars=[];receipts=[]
for z in settings:
 if time.time()>a.deadline-180:break
 started=time.monotonic();mode=z['mode']
 if mode=='oracle':
  occupied=CO>0;weights=np.divide(CO,CO.sum(1,keepdims=True),out=np.zeros_like(CO),where=CO.sum(1,keepdims=True)>0)
 elif mode=='score_inferred':
  q=np.load(r/'score_inferred_weights.npz');upper=q['upper_fraction']*np.maximum(1,q['headcount'][:,None]);support=q['supported']
  occupied=((day<5)&(slot>=72)&(slot<228))[:,None]&~((upper<z.get('threshold',.1))&support)
  weights=np.where(occupied,np.maximum(q['weight_fit'],1./R),0.);weights=np.divide(weights,weights.sum(1,keepdims=True),out=np.zeros_like(weights),where=weights.sum(1,keepdims=True)>0)
 else:
  occupied=np.broadcast_to(((day<5)&(slot>=72)&(slot<228))[:,None],(N,R)).copy();weights=occupied/R
 ref=sourceT.copy();tar=ref.copy();shared=np.zeros((N,3,4));flow_plan=np.zeros((N,R));score=energy=dis=0.
 try:
  for j,ix in enumerate(groups):
   tt,sh,fl,c,e,d=plan_group(j,z,occupied,weights,ref);tar[:,ix]=tt;shared[:,j]=sh;flow_plan[:,ix]=fl;score+=c;energy+=e;dis+=d
   # Use updated neighboring AHU temperature plans in next group.
   ref[:,ix]=tt
   print('GROUP',z['id'],j,round(c/N,7),round(time.monotonic()-started,1),flush=True)
 except TimeoutError:break
 para=dict(id=z['id'],mode='trajectory',target=np.round(tar,5).tolist(),use_fit=True,margin=z.get('margin',.08),plan_mode=mode,shared_plan=shared.tolist(),settings=z)
 pars.append(para)
 if z.get('test_flexible',True):
  para=para.copy();para['id']=z['id']+'_flex';para.pop('shared_plan');pars.append(para)
 receipt=dict(id=z['id'],status='complete_proxy',proxy_mean_loss=score/N+standby_proxy,proxy_mean_energy=energy/N+standby_proxy,proxy_mean_discomfort=dis/N,seconds=time.monotonic()-started,settings=z)
 receipts.append(receipt);print(json.dumps(receipt),flush=True);Path(a.out).write_text(json.dumps(pars));Path(a.out+'.receipt.json').write_text(json.dumps(receipts,indent=2))
