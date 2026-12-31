"""Retrospective three-day command optimization. All trajectories replay real simulator.
Public-log algorithms use prior *recorded* future public samples, NOT live private data.
Oracle mode explicitly uses offline evaluator occupancy as an engineering upper-bound,
never claims deployability. Search ranking uses actual simulated loss."""
import argparse,collections,hashlib,json,math,os,random,sys,time,traceback
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--params',required=True);p.add_argument('--out',required=True);p.add_argument('--deadline',type=float,required=True)
p.add_argument('--max-parallel',type=int,default=6);p.add_argument('--steps',type=int,default=864);p.add_argument('--prefix',type=int,default=0)
a=p.parse_args();root=Path(__file__).resolve().parent.parent;out=Path(a.out).resolve();out.mkdir(exist_ok=True,parents=True)
inv=json.load(open(root/'trajectory_search/compute.json'))
assert inv['date']=='2026-12-30' and inv['resources'][0]['hostname']==__import__('socket').gethostname() and inv['resources'][0]['enabled'] and a.max_parallel<=inv['max_parallel']
assert time.time()<a.deadline<=__import__('datetime').datetime.fromisoformat(inv['absolute_deadline_utc']).timestamp()
params=json.load(open(a.params));assert len({x['id'] for x in params})==len(params)
repo=root/'repo';data=repo/'Co_Kaggle/g8/competition_material/Data'
base=[json.loads(l)for l in (root/'delayed/results/baseline.jsonl').open()][:a.steps+3]
ometa=json.load(open(root/'delayed/meta.json'))
rmeta=json.load(open(root/'occupancy_return/episodes/singapore7/receipt.json'))
C=np.array([v['action']['continuous_action'] for v in base],np.float32)
D=np.array([v['action']['discrete_action'] for v in base],np.int32)
O=np.array([v['public_obs']for v in base],np.float32)
T=295.+5.*O[:,ometa['zone_temp_indices']].astype(float)
# Sensor is delayed two callbacks. Reconstruct previous public record exactly.
post=T[2:a.steps+2];pre=T[1:a.steps+1]
assert np.max(np.abs(post-np.array([v['room_temp']for v in base[:a.steps]])))<1e-4
R=T.shape[1];names=sorted('room_'+str(i+1) for i in range(R))
ai=np.array([ometa['zone_action_indices'][n.upper().replace('ROOM','VAV')]['supply_air_damper_percentage_command'] for n in names])
vi=ai+1
groups=[np.array([names.index(n) for n in members]) for members in ometa['ahu_zone_assignments'].values()]
ahi=np.zeros(R,int)
for j,ix in enumerate(groups):ahi[ix]=j
order=np.array([rmeta['room_names'].index(n)for n in names])
X=np.load(root/'occupancy_return/episodes/singapore7/public_X.npy',mmap_mode='r')[:a.steps][:,order]
pr=np.load(root/'occupancy_return/episodes/singapore7/public_predictions.npy',mmap_mode='r')[:a.steps][:,order]
gains=X[:,:,rmeta['room_features'].index('gain_K_per_kW')].astype(float)
areas=X[0,:,rmeta['room_features'].index('area_cells')].astype(float)
areas=np.where(np.isfinite(areas)&(areas>0),areas,1.)
gain_med=np.nanmedian(np.where(gains>0,gains,np.nan),axis=0)
gain_med=np.where(np.isfinite(gain_med),gain_med,.4)
gains=np.where(np.isfinite(gains)&(gains>0),gains,gain_med)
gains=np.clip(gains,.05,2.0)
air_const=rmeta['thermal_constants']['AIR'];rho_cp=rmeta['thermal_constants']['AIR_RHO_CP'];COP=3.5;FAN_EFF=.9
# Actual weather observation fields are physical K in the gateway.
outdoor=O[:a.steps,[184,199,214]].astype(float)
outdoor=np.where(outdoor>200,outdoor,295+10*outdoor)
baseflow=np.maximum(.1,(C[:a.steps,ai].astype(float)+1)/2)*air_const * np.sqrt(np.maximum(1.,5.*(C[:a.steps,[1,4,7]].astype(float)+1)))[:,ahi]*D[:a.steps,:3][:,ahi]
basemix=np.zeros((a.steps,3))
for j,ix in enumerate(groups):
 rc=np.minimum(.7,(C[:a.steps,2+3*j].astype(float)+1)/2)
 ret=(pre[:,ix]*areas[ix]).sum(1)/areas[ix].sum()
 basemix[:,j]=rc*ret+(1-rc)*outdoor[:,j]
basesat=np.minimum(295+10*C[:a.steps,[0,3,6]].astype(float),basemix)[:,ahi]
Bocc=np.asarray([v['room_occ']for v in base[:a.steps]])>0
head=O[:a.steps,282];schedule=O[:a.steps,280]>.5
# Date/time are from request, baseline timestamp is next interval's timestamp.
from datetime import datetime,timedelta
clock=[datetime.fromisoformat(v['timestamp'])-timedelta(minutes=5) for v in base[:a.steps]]
slot=np.array([t.hour*12+t.minute//5 for t in clock])
day=np.array([t.weekday() for t in clock])
weekday=(day<5)
# Exact competition scored-interval electricity weights.
scored=[datetime.fromisoformat(v['timestamp']) for v in base[:a.steps]]
hh=np.array([v.hour for v in scored]);dd=np.array([v.weekday()for v in scored])
prc=np.where((dd>=5)|(hh<6)|(hh>=19),.16,np.where(hh<12,.18,.20))
ci=np.array([88.19666493,87.79190866,87.87607686,87.83054163,88.00279618,88.19648183,89.70663283,93.97947901,98.85868291,100.7853521,101.3866866,101.7795612,102.5919168,103.4403736,104.1380294,104.7359292,102.0714466,97.04226176,93.57895651,92.46355045,91.72914657,90.69209747,89.76552213,88.99950995])[hh]/1000.
cost_weight=.2*prc/(20.*prc+51.25*7.19/293.07107)+.2*ci/(20.*ci+51.25*53.12/293.07107)

# Recorded V72 probabilities only. Future public predictions in earlier tests
# can be consulted by a retrospective plan, not an actual deployed controller.
pv=pr[:,:,rmeta['prediction_features'].index('p_vacant_action')]
pp=pr[:,:,rmeta['prediction_features'].index('present_p0')]
p0=np.where(np.isfinite(pv),pv,pp)
p0=np.where(np.isfinite(p0),p0,0.)
# Reference per-room public inference features for adaptive experimental masks.
p0=np.clip(p0,0,1)

os.chdir(data);sys.path[:0]=[str(data),str(repo)]
from Co_Kaggle.g8.rl.common.simulator import validate_action,weighted_losses
from smart_buildings.evaluate import load_hybrid_environment,create_building_meta_data
cfg=data/'smart_buildings/training_scenarios/building_train_8/singapore_7/config.gin'
random.seed(184271);np.random.seed(184271)
env=load_hybrid_environment(cfg);env.metrics_path=None;env._occupancy_normalization_constant=125.
meta=create_building_meta_data(env,cfg.parent);spec=env.action_spec();obs0,_=env.reset()
# Get physical constants from the configured simulator contract; never access
# its hidden mutable state inside controller. Confirm stock values via source.
def action(c,d):return validate_action({'continuous_action':np.asarray(c,np.float32),'discrete_action':np.asarray(d,np.int32)},spec)
def native(i):return action(C[i].copy(),D[i].copy())
def idle(i):
 c=C[i].copy();d=D[i].copy();d[:]=0;c[ai]=-1;c[vi]=-1;c[0:9]=np.tile(np.array([1.,-1.,1.],np.float32),3);return c,d
def actual_flow_sat(c,d,state,weather):
 peak=np.sqrt(np.maximum(1,5*(1+c[[1,4,7]].astype(float))))
 flow=air_const*peak[ahi]*np.maximum(.1,(1+c[ai].astype(float))*.5)*d[:3][ahi]
 sat=np.zeros(3)
 for j,ix in enumerate(groups):
  rc=np.clip((1+c[2+3*j])/2,0,.7);ret=np.dot(areas[ix],state[ix])/areas[ix].sum()
  sat[j]=min(295+10*c[3*j],rc*ret+(1-rc)*weather[j])
 return flow,sat[ahi]
def simple(z):return {k:v.tolist()for k,v in z.items()}
def atomic(path,x):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(x,allow_nan=False));tmp.replace(path)

class Policy:
 def __init__(self,z):
  self.z=z;self.mode=z['mode'];self.slow=np.zeros(R);self.prev=None;self.last_delta=np.zeros(R);self.pred=np.zeros(R)
  self.g=np.clip(gains*z.get('gain',1.),.04,3.)
  self.free=post*(1+self.g*baseflow)-self.g*baseflow*basesat
  self.prefix_c=np.asarray(z['prefix_c'],np.float32) if 'prefix_c' in z else None;self.prefix_d=np.asarray(z['prefix_d'],np.int32) if 'prefix_d' in z else None;self.impulse=z.get('impulse',False);self.analytic=z.get('analytic',False);self.target=None;self.shared_plan=np.asarray(z['shared_plan'],float) if 'shared_plan' in z else None
  self.fit=z.get('use_fit',False);self.fit_bias=np.zeros(R);self.predictions=[];self.ema=None
  if self.fit:
   f=json.load(open(root/'trajectory_search/thermal_fit.json'));self.co=np.asarray(f['coef'],float);self.taus=np.asarray(f['taus'],float)
   self.ema=np.zeros((len(self.taus),R))
   self.g=np.broadcast_to(self.co[:,-1]*z.get('gain',1.),(a.steps,R)).copy()
   self.free=post*(1+self.g*baseflow)-self.g*baseflow*basesat
  if self.impulse:
   z0=np.load(root/'trajectory_search/impulse_fit.npz');self.G=z0['G'];self.H=z0['H'];self.itau=z0['taus'];self.I=np.eye(R)
   self.ihist=np.zeros((len(self.itau),R));self.commands=[];self.last_obs=None;self.ibias=np.zeros(R);self.ipred=[]
   self.Q0=baseflow*(basesat-post)
   self.g=np.broadcast_to(np.diag(self.G),(a.steps,R)).copy()
   self.Goff=self.G-np.diag(np.diag(self.G))
  if self.mode not in ('target','oracle','public','schedule','trajectory'):return
  # Candidate schedules may be defined by offline per-room occupancy oracle,
  # public score-derived probabilities, or public fixed time blocks.
  if self.mode=='oracle':
   occupied=Bocc.copy()
  elif self.mode=='public':
   occupied=(p0<z.get('threshold',.8))&((schedule|(head>0))[:,None])
  elif self.mode=='schedule':
   # direct search over per-room known schedules (no evaluator-label input)
   intervals=np.asarray(z['intervals'],int) # [day index, room, start,last)
   occupied=np.zeros((a.steps,R),bool)
   for dd in range(2):
    ix=(day==dd) # Mon/Tue
    occupied[ix]=((slot[ix,None]>=intervals[dd,None,:,0])&(slot[ix,None]<intervals[dd,None,:,1]))
   occupied|=((day==2)&(slot>=72))[:,None]
  elif self.mode=='trajectory':
   pass
  else:
   occupied=np.ones((a.steps,R),bool)
  if self.mode!='trajectory':
   # Readiness lookahead over recorded trajectory. Retrospective only.
   lead=int(z.get('lead',3));soon=occupied.copy()
   for k in range(1,lead+1):soon[:-k]|=occupied[k:]
   self.occupied=occupied;self.soon=soon
   self.wait=np.full((a.steps,R),999,int)
   for tt in range(a.steps-1,-1,-1):
    self.wait[tt]=np.where(occupied[tt],0,np.minimum(999,self.wait[tt+1]+1)if tt+1<a.steps else 999)
  if self.mode=='trajectory':
   self.target=np.asarray(z['target'],float);assert self.target.shape==(a.steps,R)
   if self.analytic:
    if z.get('plan_mode')=='oracle':
     cnt=np.array([v['room_occ']for v in base[:a.steps]],float);self.weight=np.divide(cnt,cnt.sum(1,keepdims=True),out=np.zeros_like(cnt),where=cnt.sum(1,keepdims=True)>0)
    else:
     q=np.load(root/'trajectory_search/score_inferred_weights.npz')
     self.weight=q['weight_fit'][:a.steps].copy()
     # Use conservative minimum weight for uncertified occupancy.
     known=(self.target<298.)&schedule[:,None];self.weight=np.where(known,np.maximum(self.weight,1./R*z.get('minimum_weight',.3)),0.)
     self.weight=np.divide(self.weight,self.weight.sum(1,keepdims=True),out=np.zeros_like(self.weight),where=self.weight.sum(1,keepdims=True)>0)
    self.future_w=self.weight.copy()
    for kk in range(1,int(z.get('ready_horizon',3))+1):
     self.future_w[:-kk]=np.maximum(self.future_w[:-kk],self.weight[kk:]*math.exp(-kk/max(1.,z.get('ready_horizon',3))))
  elif self.mode in ('oracle','public','schedule','target'):
   margin=z.get('margin',.06);vac=z.get('vac',2.)
   if self.mode=='target':
    self.target=np.minimum(post+z.get('offset',0.),297.-margin) if not z.get('constant_target') else np.full((a.steps,R),297.-margin)
   else:
    self.target=np.where(self.soon,297.-margin,297.+vac)
    if z.get('ramp',0.)>0:self.target=np.where(self.soon,np.minimum(297.+vac,297.-margin+z['ramp']*self.wait),self.target)
    drop=z.get('precool_drop',0.);width=z.get('precool_width',24)
    if drop>0:
     self.target=np.where(((day<5)&(slot>=144-width)&(slot<144))[:,None]&self.soon,self.target-drop,self.target)
 def fit_free(self,d,ema):
  avg=np.array([np.average(d[ix],weights=areas[ix])for ix in groups])[ahi]
  avg_all=np.full(R,np.average(d,weights=areas))
  f=np.concatenate([d[:,None],ema.T,avg[:,None],avg_all[:,None]],axis=1)
  return (f*self.co[:,:-1]).sum(1)
 def planned_off(self,t,j):
  z=self.z;on=int(z.get('cycle_on',0));off=int(z.get('cycle_off',0))
  if on<1 or off<1 or t>=a.steps:return False
  if day[t]>=5 or not(z.get('cycle_start',72)<=slot[t]<z.get('cycle_end',228)):return False
  if self.mode in ('oracle','public','schedule'):
   if int(np.sum(self.soon[t,groups[j]]))>z.get('max_active',10):return False
  return ((t+j*int(z.get('stagger',1)))%(on+off))>=on
 def cycle_target(self,i,j,free,pending,target):
  ix=groups[j];z=self.z
  # Candidate off only if all rooms can remain within their planned bands
  # for the current actual step; never turn off solely because of clock.
  if self.planned_off(i,j):
   if np.all(free[ix]<=target[ix]-z.get('off_guard',.015)):
    return None
   return target[ix]
  k=0
  while i+k+1<a.steps and self.planned_off(i+k+1,j)and k<int(z.get('cycle_off',0)):k+=1
  if not k:return target[ix]
  # Find warmest preceding active-room target that clears the next planned
  # OFF interval(s). Positive fitted coefficients make lower targets safer
  # against hot excursion; all other AHUs are held at their nominal forecasts.
  upper=np.minimum(target[ix],free[ix]);lower=np.maximum(294.15,upper-z.get('max_precool',1.8))
  def passable(x):
   state=np.minimum(free,target).copy();state[ix]=x;dd=state-post[i]
   em=pending+(dd-pending)/self.taus[:,None]
   valid=np.ones(len(ix),bool)
   for kk in range(1,k+1):
    ff=self.free[i+kk]+self.fit_free(dd,em)+self.fit_bias
    nextstate=np.minimum(ff,self.target[i+kk]);nextstate[ix]=ff[ix]
    valid &= (nextstate[ix]<=self.target[i+kk,ix]-z.get('off_guard',.015))&(nextstate[ix]>=294.05)
    dd=nextstate-post[i+kk];em+=(dd-em)/self.taus[:,None]
   return valid
  for _ in range(14):
   mid=(lower+upper)*.5
   good=passable(mid)
   lower=np.where(good,mid,lower);upper=np.where(good,upper,mid)
  # If even max permitted precooling fails, keep native target and let
  # the next actual callback cancel the planned off.
  return np.where(passable(lower),np.minimum(lower,target[ix]),target[ix])
 def impulse_free(self,t,h):
  return post[t]+np.einsum('rks,ks->r',self.H,h)-self.G@self.Q0[t]+self.ibias
 def impulse_step(self,t,h,c,d,pre):
  fl,sa=actual_flow_sat(c,d,pre,outdoor[t])
  F=self.impulse_free(t,h)
  x=np.linalg.solve(self.I+self.G*fl[None,:],F+self.G@(fl*sa))
  q=fl*(sa-x);dq=q-self.Q0[t]
  return x,h+(dq-h)/self.itau[:,None]
 def impulse_estimate(self,i,obs):
  if i>=2:
   c,d=self.commands[i-2];prev_obs=self.last_obs if self.last_obs is not None else obs
   fl,sa=actual_flow_sat(c,d,prev_obs,outdoor[i-2]);dq=fl*(sa-obs)-self.Q0[i-2]
   pred=post[i-2]+self.G@dq+np.einsum('rks,ks->r',self.H,self.ihist)
   error=obs-pred
   rb=self.z.get('impulse_bias',.15);self.ibias=np.clip((1-rb)*self.ibias+rb*error,-.25,.25)
   self.ihist+=(dq-self.ihist)/self.itau[:,None]
  self.last_obs=obs.copy()
  if i>=1:cur,pend=self.impulse_step(i-1,self.ihist,*self.commands[i-1],obs)
  else:cur=pre[0].copy();pend=self.ihist.copy()
  return cur,pend,self.impulse_free(i,pend)
 def optimize_ahu(self,i,j,f,g,cur,tar):
  z=self.z;ix=groups[j];outside=float(outdoor[i,j]);ret=float(np.dot(cur,areas[ix])/areas[ix].sum())
  # Evaluate coherent common plant geometry. Multiple legal pressure
  # corners can release the limiting room rather than just cut a damper.
  ss=np.asarray(z.get('sat_grid',[285.,286.,287.,288.,289.,290.,292.,294.,296.]),float)
  pp=np.asarray(z.get('peak_grid',[1.,1.05,1.1,1.2,1.4,1.7,2.,2.5,np.sqrt(10.)]),float)
  rcs=np.array([0.,.3,.7]) if outside<ret else np.array([.7])
  S,PK,RC=np.meshgrid(ss,pp,rcs,indexing='ij');S=S.ravel();PK=PK.ravel();RC=RC.ravel()
  mix=RC*ret+(1-RC)*outside;sup=np.minimum(S,mix)
  coeff=cost_weight[i]/12.*(200./(1000.*FAN_EFF*rho_cp)*PK**2*(2-RC)+np.maximum(0,mix-sup)/COP)
  weight=self.weight[i,ix]
  # Actual measured normalized discomfort is person-fraction weighted.
  # For imminent room return use a calibrated readiness shadow price.
  lam=.12*weight*z.get('comfort_scale',1.)
  imminence=np.maximum(0,self.future_w[i,ix]-weight)
  lam_ready=.12*imminence*z.get('ready_mult',1.)
  lam=np.maximum(lam,np.where(tar<298.,lam_ready,0.))
  # A nonnegative derivative of pressure/flow energy vs service produces an
  # analytic optimum in each room, then re-clamp to the legal joint geometry.
  # For hot excess: d[T]/d[air]=g*(SAT-F)/(1+g*air)^2.
  numer=np.maximum(0,lam[None,:]*g[None,:]*(f[None,:]-sup[:,None]))
  star=(np.sqrt(numer/np.maximum(coeff[:,None],1e-12))-1.)/g[None,:]
  denom=g[None,:]*(tar[None,:]-sup[:,None])
  edge=np.maximum(0,(f-tar)[None,:])/np.maximum(.1,denom)
  edge=np.where((f>tar)[None,:]&(denom<=.1),100.,edge)
  flow=np.clip(np.minimum(star,edge),.1*air_const*PK[:,None],air_const*PK[:,None])
  tx=(f[None,:]+g[None,:]*flow*sup[:,None])/(1+g[None,:]*flow)
  pred=np.vstack([f,tx]);flow=np.vstack([np.zeros((1,len(ix))),flow])
  ee=np.r_[0.,(flow[1:]*coeff[:,None]).sum(1)]
  # Predicted actual shortfall plus readiness and perturbation margin.
  dev=np.maximum(0,np.maximum(pred-297.,294.-pred))
  short=np.where(dev<=5,dev/5.,1+((dev-5.)/5.)**2)
  dis=.6*(short*weight).sum(1)*z.get('comfort_scale',1.)
  ready=(np.maximum(0,pred-tar)*lam_ready).sum(1)
  hedge=(np.maximum(0,pred-tar)*(.12*weight)*z.get('hedge',.3)).sum(1)
  # Thermal cost of deferring demand into a soon-to-be occupied interval.
  val=z.get('terminal_mult',0.)*cost_weight[i]/(12*COP)*((pred-tar)/g[None,:]*np.minimum(1.,self.future_w[i,ix]*R)).sum(1)
  score=ee+dis+ready+hedge+val
  invalid=np.any((weight[None,:]>0)&(dev>z.get('hard_dev',.25)),axis=1)
  score=np.where(invalid,score+10.,score)
  k=int(np.argmin(score))
  if k==0:return None
  return S[k-1],PK[k-1],RC[k-1],flow[k]
 def __call__(self,i,o):
  z=self.z;mode=self.mode
  if mode=='baseline':return native(i)
  if mode=='adjust':
   c=C[i].copy();d=D[i].copy()
   if d[:3].any():
    k=z.get('scale',1.);shift=z.get('sat',0.)
    old=(1+c[ai].astype(float))*.5
    new_sat=np.clip(295+10*c[[0,3,6]].astype(float)+shift,285,305)
    if z.get('equivalent'):
     # Preserve reference sensible cooling, using public temperature history.
     ratio=np.maximum(.25,pre[i]-basesat[i])/np.maximum(.25,pre[i]-new_sat[ahi])
    else:ratio=1.
    damper=np.clip(old*k*ratio,.1,1.)
    c[ai]=np.where(d[:3][ahi]>0,2*damper-1,c[ai]);c[[0,3,6]]=np.where(d[:3]>0,(new_sat-295)/10,c[[0,3,6]])
   return action(c,d)
  # Delay compensation via the previously issued action; all public sensors
  # are sampled before the prior solve. The *baseline* future readings are
  # known offline but candidate future readings never leak into this step.
  obs=295+5*np.asarray(o,float)[ometa['zone_temp_indices']]
  delta=obs-T[i]
  if self.impulse:
   current,pending,free=self.impulse_estimate(i,obs)
  elif self.fit:
   if i>=2 and len(self.predictions)>i-2:
    error=delta-self.predictions[i-2]
    self.fit_bias=np.clip((1-z.get('bias_rate',.2))*self.fit_bias+z.get('bias_rate',.2)*error,-.5,.5)
   self.ema+=(delta-self.ema)/self.taus[:,None]
   if i and self.prev is not None:
    flow,sat=actual_flow_sat(*self.prev,obs,outdoor[i-1])
    adj=self.fit_free(delta,self.ema)+self.fit_bias
    current=(self.free[i-1]+adj+self.g[i-1]*flow*sat)/(1+self.g[i-1]*flow)
   else:current=pre[i]+delta
   diff=np.clip(current-pre[i],-10,10)
   pending=self.ema+(diff-self.ema)/self.taus[:,None]
   free=self.free[i]+self.fit_free(diff,pending)+self.fit_bias
  else:
   self.slow=(1-z.get('slow_rate',.04))*self.slow+z.get('slow_rate',.04)*delta
   alpha=z.get('alpha',.65);sloww=z.get('slow_weight',.30)
   if i and self.prev is not None:
    c0,d0=self.prev
    flow,sat=actual_flow_sat(c0,d0,obs,outdoor[i-1])
    adj=alpha*delta+sloww*self.slow
    current=(self.free[i-1]+adj+self.g[i-1]*flow*sat)/(1+self.g[i-1]*flow)
   else:current=pre[i]+delta
   diff=np.clip(current-pre[i],-10,10)
   free=self.free[i]+alpha*diff+sloww*self.slow
  margin=z.get('margin',.06);vac=z.get('vac',2.0)
  if mode=='trajectory':
   target=self.target[i]
  elif mode=='target':
   target=np.full(R,297.-margin) if z.get('constant_target') else np.minimum(post[i]+z.get('offset',0.),297.-margin)
   # Outside actual scheduled/service periods leave native off and preserve
   # the existing pre-opening timing unless explicitly enabled.
   if not (D[i,:3].any() or schedule[i]):
    self.prev=(C[i].copy(),D[i].copy())
    if self.fit:
     fl,sa=actual_flow_sat(*self.prev,current,outdoor[i]);self.predictions.append((free+self.g[i]*fl*sa)/(1+self.g[i]*fl)-post[i])
    return native(i)
  else:
   target=np.where(self.soon[i],297.-margin,297.+vac)
   if z.get('ramp',0.)>0:
    target=np.where(self.soon[i],np.minimum(297.+vac,297.-margin+z['ramp']*self.wait[i]),target)
   # Exploratory demand shifting into cheaper electricity intervals.
   drop=z.get('precool_drop',0.);width=z.get('precool_width',24)
   if drop>0 and day[i]<5 and 144-width<=slot[i]<144:
    target=np.where(self.soon[i],target-drop,target)
   if mode=='public' and not schedule[i] and not D[i,:3].any() and not self.soon[i].any():
    self.prev=(C[i].copy(),D[i].copy())
    if self.fit:
     fl,sa=actual_flow_sat(*self.prev,current,outdoor[i]);self.predictions.append((free+self.g[i]*fl*sa)/(1+self.g[i]*fl)-post[i])
    return native(i)
  # When all rooms are vacant and no re-entry is near, there is no reason to
  # maintain a comfort band. Explicitly turn the AHU off unless floor
  # temperature safety is breached. All experiments use simulator only.
  if self.impulse:
   # Iterate nonnegative room cooling on coupled response matrix. Cooling
   # elsewhere may satisfy a fraction of this room's demand.
   Ffull=free.copy();u=np.maximum(0,(Ffull-target)/np.diag(self.G))
   for _ in range(5):u=np.maximum(0,(Ffull-target-self.Goff@u)/np.diag(self.G))
   free=Ffull-self.Goff@u
  c,d=idle(i)
  for j,ix in enumerate(groups):
   f=free[ix];g=self.g[i,ix];cur=current[ix];tar=target[ix]
   if z.get('cycle_on',0)>0 and self.fit:
    q=self.cycle_target(i,j,free,pending,target)
    if q is None:continue
    tar=q
   if not np.all(np.isfinite(f)):raise ValueError('bad thermal state')
   if self.analytic:
    q=self.optimize_ahu(i,j,f,g,cur,tar)
    if q is None:continue
    s0,pk0,rc0,af=q;c[3*j]=(s0-295)/10;c[3*j+1]=pk0**2/5.-1;c[3*j+2]=2*rc0-1;c[ai[ix]]=2*af/(air_const*pk0)-1;d[j]=1
    continue
   if self.shared_plan is not None:
    sat_cmd,pressure_cmd,rc_cmd,run=self.shared_plan[i,j]
    if run<.5:continue
    pk=math.sqrt(max(1.,5.*(1+pressure_cmd)))
    rc=np.clip((rc_cmd+1.)/2.,0.,.7);ret=float(np.dot(cur,areas[ix])/areas[ix].sum())
    sat=min(295+10*sat_cmd,rc*ret+(1-rc)*float(outdoor[i,j]))
    need=np.maximum(0.,f-tar)/np.maximum(.1,g*(tar-sat))
    flow=np.clip(need,.1*air_const*pk,air_const*pk)
    c[3*j:3*j+3]=[sat_cmd,pressure_cmd,rc_cmd];c[ai[ix]]=2*flow/(air_const*pk)-1;d[j]=1
    continue
   if mode!='target' and mode!='trajectory' and not self.soon[i,ix].any() and not z.get('vac_maintain',False):
    continue
   if mode=='target' and not D[i,j] and not z.get('allow_opening',False):
    continue
   if np.all(f<=tar) and not z.get('force_on',False):
    continue
   ret=float(np.dot(cur,areas[ix])/areas[ix].sum());outside=float(outdoor[i,j])
   rc=.7 if outside>=ret else z.get('cool_rc',0.)
   mix=rc*ret+(1-rc)*outside
   # Coherent AHU-wide alternatives. Hold native SAT or optimize over legal
   # supply grid; pressure is minimal for required room flows.
   sats=np.arange(285.,295.01,z.get('sat_step',1.)) if z.get('sat_opt',True) else np.array([295+10*C[i,3*j]])
   if z.get('fixed_sat') is not None:sats=np.array([z['fixed_sat']])
   sup=np.minimum(sats,mix);den=g[None,:]*(tar[None,:]-sup[:,None])
   need=np.maximum(0,(f-tar)[None,:])/np.maximum(.1,den)
   # If supply is not cool enough to meet target, mark high flow demand.
   need=np.where((f>tar)[None,:]&(den<=.1),100.,need)
   peak=np.clip(np.max(need,axis=1)/air_const,1.,np.sqrt(10.))
   flow=np.maximum(air_const*peak[:,None]*.1,np.minimum(air_const*peak[:,None],need))
   tx=(f[None,:]+g[None,:]*flow*sup[:,None])/(1+g[None,:]*flow)
   fan=flow.sum(1)*200./(1000.*FAN_EFF*rho_cp)*peak**2*(2-rc)
   chill=flow.sum(1)*np.maximum(0,mix-sup)/COP
   # Temperature error penalty in modeled kW units, not evaluator labels.
   penalty=z.get('penalty',80.)*(np.maximum(0,tx-tar).sum(1)+np.maximum(0,294.05-tx).sum(1))
   k=int(np.argmin(fan+chill+penalty))
   if z.get('pressure_floor',None) is not None:
    pass
   c[3*j]=(sats[k]-295)/10;c[3*j+1]=peak[k]**2/5.-1;c[3*j+2]=2*rc-1
   c[ai[ix]]=2*flow[k]/(air_const*peak[k])-1
   d[j]=1
  if self.prefix_c is not None and i<len(self.prefix_c):
   c=self.prefix_c[i].copy();d=self.prefix_d[i].copy()
  c=np.clip(c,-1,1);self.prev=(c.copy(),d.copy())
  if self.impulse:
   for _ in range(0 if self.prefix_c is not None and i<len(self.prefix_c) else int(z.get('refine',2))):
    xx,_=self.impulse_step(i,pending,c,d,current)
    fl,sa=actual_flow_sat(c,d,current,outdoor[i]);err=xx-target
    # True predicted sensible power at each room, update toward warmest
    # acceptable target without violating the exact damper/pressure limits.
    q=fl*np.maximum(0,xx-sa)
    dq=err/np.maximum(np.diag(self.G),.05)
    qnew=np.maximum(0,q+z.get('refine_rate',.65)*dq)
    need=qnew/np.maximum(.5,xx-sa)
    pp=np.sqrt(np.maximum(1,5*(1+c[[1,4,7]].astype(float))))
    dam=np.clip(need/(air_const*pp[ahi]),.1,1.)
    c[ai]=np.where(d[:3][ahi]>0,2*dam-1,c[ai])
   self.prev=(c.copy(),d.copy());xx,_=self.impulse_step(i,pending,c,d,current)
   self.commands.append((c.copy(),d.copy()));self.predictions.append(xx-post[i])
  elif self.fit:
   fl,sa=actual_flow_sat(c,d,current,outdoor[i]);self.predictions.append((free+self.g[i]*fl*sa)/(1+self.g[i]*fl)-post[i])
  return action(c,d)

shared=[]
prefix_obs=obs0.copy()
assert 0<=a.prefix<288
for i in range(a.prefix):
 # Copy only an actually measured identical common prefix. This is safe
 # because each candidate's decisions are checked against this prefix.
 u=native(i);newobs,rew,done,trunc,_=env.step(u)
 info,resp=env.get_reward_info_and_response()
 zones=[info.zone_reward_infos[k]for k in sorted(info.zone_reward_infos)]
 assert str(env.current_simulation_timestamp)==base[i]['timestamp'] and [float(q.average_occupancy)for q in zones]==base[i]['room_occ']
 assert abs(float(rew)+base[i]['total'])<2e-5
 v=weighted_losses(resp.normalized_productivity_regret,resp.normalized_energy_cost,resp.normalized_carbon_emission,env.reward_function.weights)
 rec={'step':i,'timestamp':str(env.current_simulation_timestamp),'total':-float(rew),'energy':float(v['energy']),'carbon':float(v['carbon']),'comfort':float(v['comfort']),
      'peak_K':float(base[i]['peak_excursion']),'fan_kWh':base[i]['fan_kWh'],'chiller_kWh':base[i]['chiller_kWh'],'room_temp':[float(q.zone_air_temperature)for q in zones],
      'action':simple(u),'public_obs':np.asarray(prefix_obs,np.float32).tolist()}
 shared.append(rec);prefix_obs=newobs
print('shared replay',a.prefix,'steps',flush=True)
def trial(z):
 # Each child forked from the same verified common prefix.
 t0=time.monotonic();pdir=out/z['id'];pdir.mkdir(exist_ok=False)
 atomic(pdir/'params.json',z)
 pol=Policy(z);obs=prefix_obs.copy();tot=np.zeros(4);peak=0.;peak_ref=0.;daily=collections.defaultdict(lambda:np.zeros(6))
 same=0;bad=0;fan=chill=0.;n=0;status='complete'
 try:
  with (pdir/'trace.jsonl').open('w',buffering=1) as f:
   for rec in shared:
    i=rec['step'];u=pol(i,np.asarray(rec['public_obs'],np.float32))
    # Reject (rather than silently skip) a divergent command prior to fork.
    if simple(u)!=rec['action']:raise ValueError('candidate differs before common prefix at '+str(i))
    same+=1;n+=1;peak=max(peak,rec['peak_K']);fan+=rec['fan_kWh'];chill+=rec['chiller_kWh']
    tot+=np.array([rec[k]for k in ('total','energy','carbon','comfort')])
    d=rec['timestamp'][:10];daily[d]+=np.array([1,rec['total'],rec['energy'],rec['carbon'],rec['comfort'],0.]);daily[d][5]=max(daily[d][5],rec['peak_K'])
    f.write(json.dumps(rec,separators=(',',':'),allow_nan=False)+'\n')
   for i in range(a.prefix,a.steps):
    if time.time()>a.deadline-25:status='deadline_prefix';break
    u=pol(i,obs);newobs,rew,done,trunc,_=env.step(u)
    info,r=env.get_reward_info_and_response()
    v=weighted_losses(r.normalized_productivity_regret,r.normalized_energy_cost,r.normalized_carbon_emission,env.reward_function.weights)
    zones=[info.zone_reward_infos[k]for k in sorted(info.zone_reward_infos)]
    room_occ=[float(q.average_occupancy)for q in zones]
    temp=[float(q.zone_air_temperature)for q in zones]
    timestamp=str(env.current_simulation_timestamp);assert timestamp==base[i]['timestamp'] and room_occ==base[i]['room_occ']
    pk=max([max(0.,q.heating_setpoint_temperature-q.zone_air_temperature,q.zone_air_temperature-q.cooling_setpoint_temperature)for q in zones if q.average_occupancy>0]or[0.])
    ff=sum(float(v.blower_electrical_energy_rate)for v in info.air_handler_reward_infos.values())/12000.
    cc=sum(abs(float(v.air_conditioning_electrical_energy_rate))for v in info.air_handler_reward_infos.values())/12000.
    rec={'step':i,'timestamp':timestamp,'total':-float(rew),'energy':float(v['energy']),'carbon':float(v['carbon']),'comfort':float(v['comfort']),
        'peak_K':float(pk),'fan_kWh':ff,'chiller_kWh':cc,'room_temp':temp,'action':simple(u),'public_obs':np.asarray(obs,np.float32).tolist(),'model_pred_K':(post[i]+pol.predictions[-1]).tolist() if pol.fit and len(pol.predictions)>i else None}
    if not np.isfinite(rec['total']):raise ValueError('nonfinite reward')
    if z['mode']=='baseline':
     assert rec['action']==base[i]['action'] and abs(rec["total"]-base[i]["total"])<2e-5, (i,rec['total'],base[i]['total'])
    same+=rec['action']==base[i]['action'];peak=max(peak,pk);fan+=ff;chill+=cc
    tot+=np.array([rec[k]for k in ('total','energy','carbon','comfort')]);n+=1
    daily[timestamp[:10]]+=np.array([1,rec['total'],rec['energy'],rec['carbon'],rec['comfort'],0.])
    daily[timestamp[:10]][5]=max(daily[timestamp[:10]][5],pk)
    f.write(json.dumps(rec,separators=(',',':'),allow_nan=False)+'\n')
    obs=newobs
    if done or trunc:assert i+1==a.steps
 except BaseException:
  status='error';(pdir/'error.txt').write_text(traceback.format_exc())
 finally:
  result={'id':z['id'],'mode':z['mode'],'status':status,'steps':n,'mean_loss':float(tot[0]/max(1,n)),'mean_energy':float(tot[1]/max(1,n)),'mean_carbon':float(tot[2]/max(1,n)),'mean_comfort':float(tot[3]/max(1,n)),
          'peak_K':peak,'fan_kWh':fan,'chiller_kWh':chill,'same_reference_commands':int(same),'seconds':time.monotonic()-t0,'daily':{k:v.tolist() for k,v in daily.items()},'params':z,'seed':184271}
  atomic(pdir/'summary.json',result)
  print(json.dumps({k:v for k,v in result.items() if k not in ('daily','params')}),flush=True)
  os._exit(0 if status=='complete' else 1)

# Parent never advances its pristine simulator. Fork children at most inventory
# width; each generates independent complete physical trajectory. Do not fork
# new trials too close to the agreed deadline.
running={};completed=[]
for z in params:
 if time.time()>a.deadline-90:break
 if (out/z['id']).exists():continue
 while len(running)>=a.max_parallel:
  pid,status=os.wait();completed.append((running.pop(pid),status))
  if time.time()>a.deadline-90:break
 if time.time()>a.deadline-90:break
 pid=os.fork()
 if pid==0:trial(z)
 running[pid]=z['id']
while running:
 pid,status=os.wait();completed.append((running.pop(pid),status))
atomic(out/'batch_receipt.json',{'completed':completed,'requested':len(params),'deadline':a.deadline})
