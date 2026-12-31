"""Retrospective three-day command optimization. All trajectories replay real simulator.
Public-log algorithms use prior *recorded* future public samples, NOT live private data.
Oracle mode explicitly uses offline evaluator occupancy as an engineering upper-bound,
never claims deployability. Search ranking uses actual simulated loss."""
import argparse,collections,hashlib,json,math,os,random,sys,time,traceback
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser()
p.add_argument('--params',required=True);p.add_argument('--out',required=True);p.add_argument('--deadline',type=float,required=True)
p.add_argument('--max-parallel',type=int,default=2);p.add_argument('--steps',type=int,default=864);p.add_argument('--prefix',type=int,default=0)
a=p.parse_args();root=Path(__file__).resolve().parent.parent;out=Path(a.out).resolve();out.mkdir(exist_ok=False,parents=True)
inv=json.load(open(root/'trajectory_search/compute.json'))
assert inv['date']=='2026-12-30' and inv['resources'][0]['hostname']==__import__('socket').gethostname() and inv['resources'][0]['enabled'] and a.max_parallel<=inv['max_parallel']
assert time.time()<a.deadline<=__import__('datetime').datetime.fromisoformat(inv['absolute_deadline_utc']).timestamp()
config=json.load(open(a.params))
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
  self.branch=None;self.target=None;self.shared_plan=np.asarray(z['shared_plan'],float) if 'shared_plan' in z else None
  self.fit=z.get('use_fit',False);self.fit_bias=np.zeros(R);self.predictions=[];self.ema=None
  if self.fit:
   f=json.load(open(root/'trajectory_search/thermal_fit.json'));self.co=np.asarray(f['coef'],float);self.taus=np.asarray(f['taus'],float)
   self.ema=np.zeros((len(self.taus),R))
   self.g=np.broadcast_to(self.co[:,-1]*z.get('gain',1.),(a.steps,R)).copy()
   self.free=post*(1+self.g*baseflow)-self.g*baseflow*basesat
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
  if self.fit:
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
  br=self.branch if self.branch is not None and self.branch['start']<=i<self.branch['end'] else None
  if br is not None:
   # Temperature target perturbations on current candidates, not a change
   # to reward calculation. History uses actual final issued action.
   target=target.copy()
   if br.get('kind')=='target_delta':
    ix=groups[br['ahu']] if 'ahu' in br else np.arange(R)
    local=target[ix]
    target[ix]=np.where(local<298.5,np.clip(local+br['delta'],294.2,297.35),local)
   if br.get('kind')=='plan_target':
    target=np.asarray(br['target'][i-br['start']],float)
   if br.get('kind')=='vac_target':
    target=np.where(target>298.5,np.clip(target+br['delta'],298.5,305.),target)
   if br.get('kind')=='low_weight':
    ww=np.asarray(br['weights'][i-br['start']],float)
    mask=(target<298.5)&(ww<=br['threshold'])
    target=np.where(mask,np.clip(target+br['delta'],294.2,297.35),target)
  c,d=idle(i)
  for j,ix in enumerate(groups):
   f=free[ix];g=self.g[i,ix];cur=current[ix];tar=target[ix]
   if z.get('cycle_on',0)>0 and self.fit:
    q=self.cycle_target(i,j,free,pending,target)
    if q is None:continue
    tar=q
   if not np.all(np.isfinite(f)):raise ValueError('bad thermal state')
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
   if br is not None and br.get('kind')=='sat' and (br.get('ahu',j)==j):
    sats=np.clip(sats+br.get('shift',0.),285,300) if 'shift' in br else np.array([br['sat']])
   sup=np.minimum(sats,mix);den=g[None,:]*(tar[None,:]-sup[:,None])
   need=np.maximum(0,(f-tar)[None,:])/np.maximum(.1,den)
   # If supply is not cool enough to meet target, mark high flow demand.
   need=np.where((f>tar)[None,:]&(den<=.1),100.,need)
   maxpk=np.sqrt(10.)
   if br is not None and br.get('kind')=='pressure' and br.get('ahu',j)==j:maxpk=br['cap']
   peak=np.clip(np.max(need,axis=1)/air_const,1.,maxpk)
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
  if br is not None:
   if br.get('kind')=='off' and i-br['start']<br.get('length',1):
    j=br['ahu'];ix=groups[j];d[j]=0;c[3*j:3*j+3]=[1,-1,1];c[ai[ix]]=-1;c[vi[ix]]=-1
   if br.get('kind')=='raw':
    altc=np.asarray(br['c'][i-br['start']],float);altd=np.asarray(br['d'][i-br['start']],np.int32)
    if br.get('mix',1.)>=.999:
     c=altc.copy();d=altd.copy()
    else:
     frac=br['mix']
     for j,ix in enumerate(groups):
      if d[j] and altd[j]:
       idx=np.r_[np.arange(3*j,3*j+3),ai[ix],vi[ix]];c[idx]=(1-frac)*c[idx]+frac*altc[idx]
  c=np.clip(c,-1,1);self.prev=(c.copy(),d.copy())
  if self.fit:
   fl,sa=actual_flow_sat(c,d,current,outdoor[i]);self.predictions.append((free+self.g[i]*fl*sa)/(1+self.g[i]*fl)-post[i])
  return action(c,d)

# Base plan is an actual previously measured trajectory, or the exact
# retrospective score-derived target profile. No oracle labels are read when
# selecting candidate controls for score_inferred mode (Bocc is loaded in the
# generic replay preamble only for explicit oracle Policy mode, never used).
base_dir=(root/'trajectory_search'/config['base']).resolve();assert base_dir.is_relative_to(root/'trajectory_search')
z=json.load(open(base_dir/'params.json'));assert z['mode']=='trajectory' and z.get('plan_mode') in ('score_inferred','oracle')
# For oracle base, keep its namespace. For score-derived no oracle source.
scope=z['plan_mode'];z=z.copy();z.pop('shared_plan',None)
pol=Policy(z);obs=obs0.copy();start=time.monotonic();tot=np.zeros(4);peak=0.;fan=chill=0.;n=0;selected=[];candidate_count=0;sham_gap=None
# Only completed trajectory command vectors. Do not mix hidden-label-based
# candidates into the score-derived branch optimizer.
pool=[]
for batch in config.get('batches',['phase1','phase2','phase3','score_trials','beam_trials','fixed_ahu_trials','warmup_trials','beam2_trials']):
 for path in (root/'trajectory_search'/batch).glob('*/summary.json'):
  s=json.load(open(path));p0=s['params']
  if s['steps']!=a.steps or s['status']!='complete':continue
  oracle=(p0['mode']=='oracle' or p0.get('plan_mode')=='oracle')
  if scope=='score_inferred' and oracle:continue
  if p0.get('plan_mode') in ('score_probe','random_probe'):continue
  if s['mean_loss']>config.get('pool_max_loss',.007):continue
  pool.append((s['mean_loss'],path.parent,s['id']))
prior_branch=root/'trajectory_search/branch_score'
if scope=='score_inferred' and (prior_branch/'summary.json').exists():
 q=json.load(open(prior_branch/'summary.json'))
 if q['status']=='complete' and q['steps']==a.steps:pool.append((q['mean_loss'],prior_branch,'branch_score'))
pool.sort(key=lambda q:q[0]);pool=pool[:config.get('pool_n',100)]
streams=[]
inferred_weights=np.load(root/'trajectory_search/score_inferred_weights.npz')['weight_fit'][:a.steps]
for _,path,name in pool:
 rows=[json.loads(line)for line in open(path/'trace.jsonl')]
 streams.append((name,np.array([v['action']['continuous_action'] for v in rows]),np.array([v['action']['discrete_action']for v in rows]),np.array([v['total']for v in rows])))
atomic(out/'config.json',{'config':config,'scope':scope,'source_trajectories':[n for n,_,_,_ in streams],'base_params':z})
def step_one(t,o,policy):
 u=policy(t,o);x,rew,done,trunc,_=env.step(u);info,r=env.get_reward_info_and_response()
 v=weighted_losses(r.normalized_productivity_regret,r.normalized_energy_cost,r.normalized_carbon_emission,env.reward_function.weights)
 zones=[info.zone_reward_infos[k]for k in sorted(info.zone_reward_infos)]
 assert str(env.current_simulation_timestamp)==base[t]['timestamp'] and [float(q.average_occupancy)for q in zones]==base[t]['room_occ']
 pk=max([max(0.,q.heating_setpoint_temperature-q.zone_air_temperature,q.zone_air_temperature-q.cooling_setpoint_temperature)for q in zones if q.average_occupancy>0]or[0.])
 ff=sum(float(v.blower_electrical_energy_rate)for v in info.air_handler_reward_infos.values())/12000.
 cc=sum(abs(float(v.air_conditioning_electrical_energy_rate))for v in info.air_handler_reward_infos.values())/12000.
 q=dict(step=t,timestamp=str(env.current_simulation_timestamp),total=-float(rew),energy=float(v['energy']),carbon=float(v['carbon']),comfort=float(v['comfort']),peak_K=float(pk),fan_kWh=ff,chiller_kWh=cc,room_temp=[float(z.zone_air_temperature)for z in zones],action=simple(u),public_obs=np.asarray(o,np.float32).tolist())
 if not np.isfinite(q['total']):raise ValueError('bad loss')
 return x,q
def fork_trial(branch,trial,begin,end,obs):
 try:
  pol.branch=trial;rr=[];now=obs.copy()
  for t in range(begin,end):
   if time.time()>a.deadline-20:break
   now,q=step_one(t,now,pol)
   # Keep complete action/loss/temperature sequence; public observations
   # from final chosen trajectory separately recorded in the main trace.
   q.pop('public_obs');rr.append(q)
  if len(rr)!=end-begin:raise TimeoutError('branch timed out')
  r={k:sum(q[k]for q in rr)for k in ('total','energy','carbon','comfort','fan_kWh','chiller_kWh')};r['peak_K']=max(q['peak_K']for q in rr);r['trial']=trial['name'];r['steps']=len(rr)
  atomic(branch/(trial['name']+'.json'),{'summary':r,'trace':rr})
  os._exit(0)
 except BaseException:
  (branch/(trial['name']+'.error.txt')).write_text(traceback.format_exc());os._exit(1)
def candidates(i,B):
 end=i+B
 def z0(name,kind,**x):return dict(name=name,kind=kind,start=i,end=end,**x)
 p=[z0('incumbent','none')]
 if i==config.get('first_probe',276):p.append(z0('native_sham','none'))
 # Distinct candidate source actions, after actual state replay, plus smooth
 # parameter choices. Prior trajectories include later command intervals by
 # explicit retrospective authorization.
 p.extend([z0('warmer_03','target_delta',delta=.03),z0('warmer_08','target_delta',delta=.08),z0('colder_04','target_delta',delta=-.04),z0('vac_warmer','vac_target',delta=2.)])
 if config.get('weight_search',False):
  ww=inferred_weights[i:end]
  p.extend([z0('lowweight_08','low_weight',delta=.08,weights=ww.tolist(),threshold=.015),z0('lowweight_18','low_weight',delta=.18,weights=ww.tolist(),threshold=.02)])
 if config.get('wide',True):
  p.extend([z0('sat_285','sat',sat=285.),z0('sat_warm_1','sat',shift=1.),z0('pressure_cap1','pressure',cap=1.),z0('pressure_cap1p25','pressure',cap=1.25)])
 # Target each AHU independently; not all 3 simultaneously if one drives load.
 j=(i//B)%3
 p.extend([z0('local_warm','target_delta',delta=.10,ahu=j),z0('local_sat','sat',sat=289.,ahu=j),z0('local_off1','off',ahu=j,length=1)])
 # Avoid repeating numerically identical recorded command sequences.
 seen=set();rr=[]
 for name,c,d,loss in sorted(streams,key=lambda q:q[3][i:min(a.steps,i+config.get('horizon',36))].sum()):
  cc=c[i:end];dd=d[i:end];key=hashlib.sha256(np.round(cc,3).tobytes()+dd.tobytes()).hexdigest()
  if key in seen:continue
  seen.add(key);rr.append(z0('raw_'+str(len(rr)), 'raw',c=cc.tolist(),d=dd.tolist(),source=name,mix=1.0))
  if len(rr)>=config.get('raw_n',5):break
 p+=rr
 if rr and config.get('blend',True):
  q=rr[0].copy();q['name']='raw_blend';q['mix']=.5;p.append(q)
 return p
def summarize(status):
 q=dict(status=status,scope=scope,steps=n,mean_loss=float(tot[0]/max(1,n)),mean_energy=float(tot[1]/max(1,n)),mean_carbon=float(tot[2]/max(1,n)),mean_comfort=float(tot[3]/max(1,n)),peak_K=peak,fan_kWh=fan,chiller_kWh=chill,candidates=candidate_count,selected=selected,seconds=time.monotonic()-start,seed=184271,config=config)
 atomic(out/'summary.json',q);print(json.dumps({k:v for k,v in q.items()if k not in ('selected','config')}),flush=True)
Bsize=config.get('block',12);Hsize=config.get('horizon',36)
try:
 with (out/'trace.jsonl').open('w',buffering=1) as f:
  i=0
  while i<a.steps and time.time()<a.deadline-45:
   B=min(Bsize,a.steps-i)
   should=(day[i]<5 and 60<=slot[i]<228 and i>=276) or (i<288 and i+B>=276)
   chosen=None
   if should and time.time()<a.deadline-120:
    p=candidates(i,B);end=min(a.steps,i+Hsize)
    # Closing alternatives evaluated through their next-opening recovery
    # when requested; prefix still exactly three days.
    if config.get('overnight',False) and slot[i]>=216:end=min(a.steps,max(end,i+156))
    branch=out/'branches'/f'{i:04d}';branch.mkdir(parents=True,exist_ok=False)
    atomic(branch/'candidates.json',p);running={}
    for trial in p:
     while len(running)>=a.max_parallel:
      pid,status=os.wait();running.pop(pid)
     if time.time()>a.deadline-65:break
     pid=os.fork()
     if pid==0:fork_trial(branch,trial,i,end,obs)
     running[pid]=trial['name']
    while running:
     pid,status=os.wait();running.pop(pid)
    scores={}
    for trial in p:
     fn=branch/(trial['name']+'.json')
     if fn.exists():
      rr=json.load(open(fn))['summary'];scores[trial['name']]=rr
    candidate_count+=len(scores)
    native=scores.get('incumbent')
    if native is None:break
    # Actual recovery-inclusive weighted score selection. Peak safety
    # protects against a single room disproportionately bearing the gain.
    valid=[q for q in p if q['name'] in scores and scores[q['name']]['peak_K']<=max(config.get('peak_cap',.5),native['peak_K']+.05)]
    chosen=min(valid,key=lambda q:scores[q['name']]['total']) if valid else p[0]
    if scores[chosen['name']]['total']>=native['total']-1e-5:chosen=p[0]
    pol.branch=chosen
    record={'step':i,'score_horizon':end-i,'selected':chosen['name'],'source':chosen.get('source'),'selected_loss':scores[chosen['name']]['total'],'native_loss':native['total'],'selected_peak':scores[chosen['name']]['peak_K'],'trial_count':len(scores),'delta':scores[chosen['name']]['total']-native['total']}
    selected.append(record);atomic(branch/'selection.json',record);print('BLOCK',json.dumps(record),flush=True)
   else:pol.branch=None
   for t in range(i,i+B):
    if time.time()>a.deadline-35:break
    obs,q=step_one(t,obs,pol);tot+=np.array([q[k]for k in ('total','energy','carbon','comfort')]);peak=max(peak,q['peak_K']);fan+=q['fan_kWh'];chill+=q['chiller_kWh'];n+=1
    f.write(json.dumps(q,separators=(',',':'),allow_nan=False)+'\n')
   i+=B;pol.branch=None
   if i%144==0 or i>=a.steps:summarize('running')
finally:summarize('complete' if n==a.steps else 'deadline_prefix')
