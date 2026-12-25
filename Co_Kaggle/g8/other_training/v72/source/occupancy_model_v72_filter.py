"""Variable-support learned fixed-lag occupancy count-state filter (NumPy).
Per-room signed transition likelihood learned from causal thermal evidence;
public aggregate totals and net changes constrain posterior each tick.
No fixed pulse amplitude, room cap, native vacancy masks, or identities.
"""
import math
import numpy as np
from event_filter import EventFeatures,_condition_nonnegative_columns
from occupancy_model_v72 import v72_valid_total,v72_schedule_pair,v72_calibrate,v72_admission,V72FeatureBuilder
from spec import ROOM_FEATURES,GLOBAL_FEATURES
V72_FILTER_FORMAT='v72-learned-variable-support-filter-v1'
V72_FILTER_SIGNS=(-1,0,1)

def soft_sign(q):
 z=np.asarray(q,float);z=z-z.max(axis=-1,keepdims=True);p=np.exp(z);return p/p.sum(axis=-1,keepdims=True)
def logits_linear(a,x):return np.clip((np.asarray(x,float)-np.asarray(a['mean']))/np.asarray(a['std']),-8.,8.)@np.asarray(a['coef']).T+np.asarray(a['intercept'])
def sign_prob(a,x):
 z=logits_linear(a['sign'],x)
 if len(a['sign']['classes'])==2 and z.shape[-1]==1:z=np.concatenate([np.zeros_like(z),z],axis=-1)
 p=soft_sign(z);out=np.full((*p.shape[:-1],3),1e-12)
 out[...,np.asarray(a['sign']['classes'],int)]=p;return out/out.sum(axis=-1,keepdims=True)
def rate(a,x):
 if 'constant' in a:return np.full(np.asarray(x).shape[:-1],float(a['constant']))
 z=np.clip((np.asarray(x,float)-np.asarray(a['mean']))/np.asarray(a['std']),-8.,8.)@np.asarray(a['coef'])+float(a['intercept']);return np.exp(np.clip(z,-12.,8.))
def sign_rates(a,x):return sign_prob(a,x),rate(a['negative_magnitude'],x),rate(a['positive_magnitude'],x)
def log_poisson(k,lam):
 k=np.asarray(k,int);lam=np.maximum(np.asarray(lam,float),1e-12);mx=int(np.max(np.maximum(k,0))) if k.size else 0;lg=np.array([math.lgamma(j+1) for j in range(mx+1)],float);return -lam+np.maximum(k,0)*np.log(lam)-lg[np.maximum(k,0)]

def initial_dist(R,N):
 N=int(N)
 if N==0:return np.ones((R,1))
 if R==1:q=np.zeros((1,N+1));q[0,N]=1.;return q
 k=np.arange(N+1);lg=np.array([math.lgamma(j+1) for j in range(N+1)]);p=np.exp(lg[N]-lg[k]-lg[N-k]+k*math.log(1./R)+(N-k)*math.log1p(-1./R));p/=p.sum();return np.broadcast_to(p,(R,N+1)).copy()

class FilterFeatures:
 """Event likelihood uses only causal thermal features plus learned-scale
 high-pass prior observation. Transition context uses raw public calendar,
 aggregate history and public room area; no inferred cap or native schedule.
 """
 def __init__(self):
  self.rf=list(ROOM_FEATURES);self.gf=list(GLOBAL_FEATURES);self.r={k:i for i,k in enumerate(self.rf)};self.g={k:i for i,k in enumerate(self.gf)};self.ef=EventFeatures(self.rf,self.gf);self.reset()
 def reset(self):self.ef.reset();self.last=None;self.older=None;self.prev_total=None;self.peak=0.;self.elapsed_empty=0;self.elapsed_active=0;self.R=None
 def step(self,X,G,X_valid=None,G_valid=None,raw_schedule=None,reset=False):
  X=np.asarray(X,float);G=np.asarray(G,float);R=len(X)
  if reset or self.R!=R:self.reset();self.R=R
  xv=np.isfinite(X) if X_valid is None else np.asarray(X_valid,bool)&np.isfinite(X);gv=np.isfinite(G) if G_valid is None else np.asarray(G_valid,bool)&np.isfinite(G)
  N=float(G[self.g['headcount_gateway']]);sched=v72_schedule_pair(raw_schedule);hour=float(G[self.g['clock_hour']]);weekday=float(G[self.g['weekday']]);ok=v72_valid_total(N) and sched is not None and math.isfinite(hour) and math.isfinite(weekday) and bool(gv[self.g['headcount_gateway']])
  e,room_support=self.ef.one(X,xv,G,gv,reset=reset);i=self.r['innovation_centered_kW'];j=self.r['innovation_kW'];values=np.stack([X[:,i],X[:,j]],1);mask=np.stack([xv[:,i],xv[:,j]],1);v=np.zeros((R,2));valid=np.zeros((R,2),bool)
  if self.last is not None and self.older is not None:
   x1,m1=self.last;x2,m2=self.older;valid=mask&m1&m2;v=np.where(valid,x1-.5*(x2+values),0.)
  self.older=self.last;self.last=(values.copy(),mask.copy());event=np.column_stack([e,v,valid.astype(float)]).astype(np.float32)
  if not ok:
   self.prev_total=None;self.elapsed_empty=self.elapsed_active=0;return event,room_support,np.zeros((R,13),np.float32),N,False
  delta=0. if self.prev_total is None else N-self.prev_total;self.peak=max(self.peak,N);self.elapsed_empty=self.elapsed_empty+1 if N==0 else 0;self.elapsed_active=self.elapsed_active+1 if N>0 else 0;self.prev_total=N
  area=X[:,self.r['area_cells']];area=np.where(np.isfinite(area)&(area>0),area,1.);area=area/area.mean()
  glob=np.array([math.sin(2*math.pi*hour/24),math.cos(2*math.pi*hour/24),math.sin(2*math.pi*weekday/7),math.cos(2*math.pi*weekday/7),float(sched[0]),float(sched[1]),N/R,delta/R,self.peak/R,math.log1p(self.elapsed_empty),math.log1p(self.elapsed_active),float(N>0)],float)
  context=np.column_stack([np.broadcast_to(glob[None,:],(R,len(glob))),area]).astype(np.float32);return event,room_support,context,N,True

def state_features(context,counts):
 c=np.asarray(counts,float);base=np.asarray(context,float);assert base.shape[:-1]==c.shape;N_per_room=base[...,6];return np.concatenate([base,c[...,None],np.log1p(c)[...,None],(c>0).astype(float)[...,None],(c/(1+N_per_room))[...,None]],axis=-1)

def observation_likelihood(model,event,supported,N0,N1,strength):
 R=len(event);d=np.arange(-N0,N1+1);neg=d<0;pos=d>0;cl=np.where(neg,0,np.where(pos,2,1));q,ln,lp=sign_rates(model,event);prior=np.asarray(model['weighted_sign_prior']);lr=np.log(np.maximum(q[:,cl],1e-12))-np.log(np.maximum(prior[cl],1e-12))[None,:]
 for m,lam,base in ((neg,ln,model['negative_base_rate']),(pos,lp,model['positive_base_rate'])):
  if m.any():k=np.abs(d[m])-1;lr[:,m]+=log_poisson(k[None,:],lam[:,None])-log_poisson(k[None,:],float(base))
 return np.where(np.asarray(supported,bool)[:,None],np.exp(np.clip(strength*lr,-30.,30.)),1.)

def fast_condition(p,N):
 """Same exact conditional marginals by direct prefix/suffix convolution.
 Use robust tilted reference fallback when direct numerical mass is tiny."""
 p=np.asarray(p,float);R,Q=p.shape;N=int(N)
 if N==0:
  if np.all(p[:,0]>0):q=np.zeros_like(p);q[:,0]=1.;return q
  return _condition_nonnegative_columns(p,float(N))
 if N==R*(Q-1) and np.all(p[:,-1]>0):q=np.zeros_like(p);q[:,-1]=1.;return q
 if np.any(p.sum(1)<=0) or not np.isfinite(p).all():return None
 p=p/p.sum(1,keepdims=True);pre=np.zeros((R+1,N+1));post=pre.copy();pre[0,0]=post[R,0]=1.
 for i in range(R):
  v=np.convolve(pre[i],p[i])[:N+1];vsum=v.sum()
  j=R-i-1;w=np.convolve(post[j+1],p[j])[:N+1];wsum=w.sum()
  if min(vsum,wsum)<1e-250:return _condition_nonnegative_columns(p,float(N))
  pre[i+1]=v/vsum;post[j]=w/wsum
 out=np.zeros_like(p)
 for i in range(R):
  for k in np.flatnonzero(p[i,:min(Q-1,N)+1]>0):
   t=N-k;out[i,k]=p[i,k]*np.dot(pre[i,:t+1],post[i+1,t::-1])
 den=out.sum(1,keepdims=True)
 if np.any(den<1e-250):return _condition_nonnegative_columns(p,float(N))
 out/=den
 if abs(float((out@np.arange(Q)).sum())-N)>1e-7*max(1,N):return _condition_nonnegative_columns(p,float(N))
 return out

def transition_joint(prior,N0,N1,context,model,likelihood=None):
 """Approximate factorized previous count state; exact aggregate-constrained
 signed events then exact present-count marginals, variable support 0..N.
 """
 R=len(prior);N0=int(N0);N1=int(N1)
 if N1==0:return np.ones((R,1)),True
 q0=np.asarray(prior,float);assert q0.shape==(R,N0+1)
 old=np.broadcast_to(np.arange(N0+1)[None,:],(R,N0+1));base=np.broadcast_to(np.asarray(context)[:,None,:],(R,N0+1,context.shape[-1]));features=state_features(base,old);p,ln,lp=sign_rates(model,features)
 p=p.copy();p[:,0,0]=0.;p/=p.sum(-1,keepdims=True)
 d=np.arange(N1+1)[None,:]-np.arange(N0+1)[:,None];neg=d<0;pos=d>0;zero=d==0;K=np.maximum(np.abs(d)-1,0)
 # Negative event magnitude truncated to physical previous count, normalize
 # over all feasible departures (even if N1 truncates a subset of new states).
 mg=np.arange(1,N0+1);neg_norm=np.ones((R,N0+1))
 if N0>0:
  dep=np.exp(np.clip(log_poisson(mg[None,None,:]-1,ln[...,None]),-700.,0.))* (mg[None,None,:]<=old[...,None]);neg_norm=np.where(old>0,np.maximum(dep.sum(-1),1e-300),1.)
 wneg=np.exp(np.clip(log_poisson(K[None,:,:],ln[...,None]),-700.,0.))/neg_norm[...,None]
 wpos=np.exp(np.clip(log_poisson(K[None,:,:],lp[...,None]),-700.,0.));w=p[...,0,None]*wneg*neg[None,:,:]+p[...,1,None]*zero[None,:,:]+p[...,2,None]*wpos*pos[None,:,:]
 # Positive transitions beyond observed aggregate cannot be present in
 # conditioned state; no per-room cap. Exact signed likelihood lookup.
 j=q0[...,None]*w;idx=d+N0
 if likelihood is not None:j*=np.asarray(likelihood)[:,idx]
 ev=np.zeros((R,N0+N1+1))
 for k in range(ev.shape[1]):ev[:,k]=j[:,idx==k].sum(1)
 conditioned=fast_condition(ev,N1-N0+R*N0) if N0>0 else None
 if conditioned is not None:
  factor=np.divide(conditioned,ev,out=np.zeros_like(ev),where=ev>0);j=j*factor[:,idx]
 present=fast_condition(j.sum(1),N1)
 if present is None:return initial_dist(R,N1),False
 return present,True

def future_summary(prior,context,model):
 R,Q=prior.shape;N0=Q-1;old=np.broadcast_to(np.arange(Q)[None,:],(R,Q));base=np.broadcast_to(np.asarray(context)[:,None,:],(R,Q,context.shape[-1]));x=state_features(base,old);p,ln,lp=sign_rates(model,x);p=p.copy();p[:,0,0]=0.;p/=p.sum(-1,keepdims=True);en=np.zeros((R,Q));at0=np.zeros((R,Q));at0[:,0]=p[:,0,1]
 if N0>0:
  mg=np.arange(1,N0+1);a=np.exp(np.clip(log_poisson(mg[None,None,:]-1,ln[...,None]),-700.,0.))*(mg[None,None,:]<=old[...,None]);a=np.divide(a,a.sum(-1,keepdims=True),out=np.zeros_like(a),where=a.sum(-1,keepdims=True)>0);en=(a*mg[None,None,:]).sum(-1);at0[:,1:]=p[:,1:,0]*a[:,np.arange(1,Q),np.arange(N0)]
 mu=old+p[...,2]*(1.+lp)-p[...,0]*en;return (prior*at0).sum(1),(prior*mu).sum(1),prior[:,0]*at0[:,0]

class LearnedStateFilter:
 def __init__(self,artifact):self.art=artifact;self.features=FilterFeatures();self.reset()
 def reset(self):self.features.reset();self.p_lag=None;self.older_total=None;self.prev_total=None;self.older_context=None;self.prev_context=None
 def step_prepared(self,event,event_support,context,N,ok=True):
  if not ok:
   self.p_lag=None;self.older_total=self.prev_total=None;self.older_context=self.prev_context=None;return None
  N=int(round(N));R=len(event);initial=initial_dist(R,N);actual_ok=True
  if self.prev_total is None:now=initial;self.p_lag=now;self.prev_total=N;self.prev_context=context.copy()
  else:
   if self.older_total is None:previous=self.p_lag
   else:
    like=observation_likelihood(self.art['event_model'],event,event_support,self.older_total,self.prev_total,float(self.art['likelihood_strength']));previous,k=transition_joint(self.p_lag,self.older_total,self.prev_total,self.older_context,self.art['transition_model'],like);actual_ok=actual_ok and k
   now,k=transition_joint(previous,self.prev_total,N,self.prev_context,self.art['transition_model']);actual_ok=actual_ok and k
   self.p_lag=previous;self.older_total=self.prev_total;self.older_context=self.prev_context.copy();self.prev_total=N;self.prev_context=context.copy()
  pn=now[:,0];mu=now@np.arange(N+1);pa,fa,pj=future_summary(now,context,self.art['future_model']);return {'p0_raw':pn,'p_action_raw':pa,'p_joint_raw':pj,'count_now':mu,'count_action':fa,'conditioning_supported':actual_ok,'posterior':now}
 def step(self,X,G,X_valid=None,G_valid=None,raw_schedule=None,*,reset=False):
  if reset:self.reset()
  e,s,c,N,ok=self.features.step(X,G,X_valid,G_valid,raw_schedule,reset=reset);v=self.step_prepared(e,s,c,N,ok);R=len(X);zeros=np.zeros(R,float)
  if v is None or not v['conditioning_supported']:
   return {'supported':False,'admit_vacant':np.zeros(R,bool),'p_vacant_now':zeros.copy(),'p_vacant_action':zeros.copy(),'p_joint_vacant':zeros.copy(),'p_vacant_now_count_distribution':zeros.copy(),'admission_score':zeros.copy(),'expected_count_now':zeros.copy(),'expected_count_action':zeros.copy(),'p_building_occupied_action':None,'p_opening_within_30m':None,'opening_applicable':False,'opening_deployment_enabled':False}
  out=filter_predict(self.art,v,c,N);out['room_supported']=np.asarray(s,bool).copy();out['admit_vacant'] &= out['room_supported'];return out

def logit(p):return np.log(np.clip(p,1e-9,1-1e-9)/np.clip(1.-p,1e-9,1-1e-9))
def filter_predict(artifact,v,context,N):
 cal=artifact['calibration'];direct=[v72_calibrate(logit(v[k]),cal[z]) for k,z in [('p0_raw','vacant_now'),('p_action_raw','vacant_action'),('p_joint_raw','vacant_joint')]];pn,pa,pj=direct
 if N==0:pn=np.ones_like(pn)
 score=pj if artifact['admission_score_mode']=='direct_joint' else np.minimum(np.minimum(pn,pa),np.minimum(pj,v['p0_raw']))
 a=v72_admission(score,N,artifact['admission_threshold']);gb=float(N>0) # persistence reference, not a learned replacement
 op=float(v72_calibrate(logits_linear(artifact['opening_model'],np.mean(context,axis=0))[0],cal['opening_within_30m'])) if artifact.get('opening_model') else None
 return {'supported':True,'admit_vacant':a,'p_vacant_now':pn,'p_vacant_action':pa,'p_joint_vacant':pj,'p_vacant_now_count_distribution':v['p0_raw'],'admission_score':score,'expected_count_now':v['count_now'],'expected_count_action':v['count_action'],'p_building_occupied_action':gb,'p_opening_within_30m':op,'opening_applicable':bool(N==0),'opening_deployment_enabled':False}
