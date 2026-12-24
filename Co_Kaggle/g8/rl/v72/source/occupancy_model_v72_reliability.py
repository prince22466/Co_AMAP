"""Cross-fitted learned reliability of variable-support occupancy filtering.
Only public causal raw features and inferred posterior/transition state enter.
Rejection score is distinct from calibrated room count and vacancy forecasts.
"""
import numpy as np
from occupancy_model_v72_filter import (
    LearnedStateFilter, filter_predict, sign_prob, state_features, logit,
    logits_linear, V72_FILTER_FORMAT,
)
from occupancy_model_v72 import v72_admission, v72_calibrate
from event_filter import EVENT_ROOM

RELIABILITY_FORMAT='v72-filter-cross-fitted-reliability-v1'
EVENT_FIELDS=['centered_residual','raw_residual','stable','temperature_delta','gain',
              'memory','prediction_sigma','observed_power','pending_power','last_power']
RELIABILITY_NAMES=tuple([
 'raw_p_vacant_now','raw_p_vacant_action','raw_p_joint_vacancy',
 'logit_now','logit_action','logit_joint','expected_count_now','expected_count_action',
 'posterior_std','posterior_entropy','normalized_entropy','effective_support',
 'posterior_mode_probability','posterior_positive_count_tail_gt1','relative_vacancy_score',
 'relative_count_mean','aggregate_marginal_error_per_room','aggregate_reserve_per_room',
 'observation_p_departure','observation_p_same','observation_p_arrival','observation_entropy',
 'transition_p_departure','transition_p_same','transition_p_arrival','obs_transition_JS',
 'previous_posterior_count_mean','previous_posterior_vacant','lag_revision_mean_change',
 'lag_revision_vacancy_change','lag_state_valid','event_valid','elapsed_since_valid_observation',
 'elapsed_since_stable_observation','elapsed_since_aggregate_change',
 'public_headcount_per_room','public_headcount_delta_per_room','public_peak_per_room',
 'public_elapsed_empty','public_elapsed_active','raw_schedule_now','raw_schedule_soon',
 'relative_public_area', 'centered_3pt_innovation','raw_3pt_innovation',
 'centered_3pt_valid','raw_3pt_valid'] + EVENT_FIELDS + [x+'_valid' for x in EVENT_FIELDS])

def entropy(p):
 return -np.sum(np.where(p>0,p*np.log(np.maximum(p,1e-300)),0.),axis=-1)

class ReliabilityFeatures:
 def __init__(self):self.reset()
 def reset(self):self.R=None;self.since_valid=None;self.since_stable=None;self.since_aggregate_change=0;self.prev_total=None
 def step(self,model,event,es,ct,N,ok=True):
  """Advance primary filter once; extract reliability features without labels."""
  R=len(event)
  if self.R!=R:self.reset();self.R=R;self.since_valid=np.zeros(R,int);self.since_stable=np.zeros(R,int)
  if not ok:
   v=model.step_prepared(event,es,ct,N,False);self.reset();return v,None
  event=np.asarray(event,float);es=np.asarray(es,bool);ct=np.asarray(ct,float);N=int(round(N))
  stable=es&(event[:,2]>.5)&(event[:,len(EVENT_ROOM)+2]>.5)
  self.since_valid=np.where(es,0,self.since_valid+1);self.since_stable=np.where(stable,0,self.since_stable+1)
  self.since_aggregate_change=0 if self.prev_total is None or self.prev_total!=N else self.since_aggregate_change+1;self.prev_total=N
  qold=model.p_lag;co=model.older_context;tprior=np.zeros((R,3));tprior[:,1]=1.;oldmean=np.zeros(R);oldp0=np.ones(R);lagvalid=np.zeros(R)
  if qold is not None and co is not None:
   Q=qold.shape[1];old=np.broadcast_to(np.arange(Q)[None,:],(R,Q));base=np.broadcast_to(np.asarray(co)[:,None,:],(R,Q,co.shape[-1]));pr=sign_prob(model.art['transition_model'],state_features(base,old));pr=pr.copy();pr[:,0,0]=0.;pr/=pr.sum(-1,keepdims=True)
   tprior=np.sum(qold[...,None]*pr,axis=1);oldmean=qold@np.arange(Q);oldp0=qold[:,0];lagvalid[:]=1.
  obs=sign_prob(model.art['event_model'],event);prior=np.asarray(model.art['event_model']['weighted_sign_prior'])
  # Prior-adjusted likelihood compared to latent-state transition prediction.
  obs=obs/np.maximum(prior[None,:],1e-12);obs/=obs.sum(1,keepdims=True);obs=np.where(es[:,None],obs,tprior)
  js=entropy(.5*(obs+tprior))-.5*(entropy(obs)+entropy(tprior))
  v=model.step_prepared(event,es,ct,N,True)
  if v is None or not v['conditioning_supported']:return v,None
  p=np.asarray(v['posterior']);k=np.arange(p.shape[1]);pn=v['p0_raw'];pa=v['p_action_raw'];pj=v['p_joint_raw'];mu=v['count_now'];fu=v['count_action'];h=entropy(p)
  lag_delta=np.zeros(R);lagp_delta=np.zeros(R)
  if qold is not None and co is not None and model.p_lag is not None:
   lag_delta=(model.p_lag@np.arange(model.p_lag.shape[1]))-oldmean;lagp_delta=model.p_lag[:,0]-oldp0
  F=np.column_stack([pn,pa,pj,logit(pn),logit(pa),logit(pj),mu,fu,
   np.sqrt(np.maximum(p@(k*k)-mu*mu,0.)),h,h/max(np.log(N+1),1.),np.exp(h),p.max(1),p[:,2:].sum(1),
   pj-np.median(pj),mu-np.median(mu),np.full(R,abs(mu.sum()-N)/R),np.full(R,N/R),
   obs,entropy(obs),tprior,js,oldmean,oldp0,lag_delta,lagp_delta,lagvalid,es,
   np.log1p(self.since_valid),np.log1p(self.since_stable),np.full(R,np.log1p(self.since_aggregate_change)),
   ct[:,[6,7,8,9,10,4,5,12]],event[:,-4:],event[:,:10],event[:,len(EVENT_ROOM):len(EVENT_ROOM)+10]])
  if F.shape!=(R,len(RELIABILITY_NAMES)) or not np.isfinite(F).all():raise ValueError('reliability feature shape/finite mismatch')
  return v,F.astype(np.float32)

def reliability_score(artifact,F):
 return v72_calibrate(logits_linear(artifact['reliability_model'],F)[...,0],artifact['reliability_calibration'])

class V72ReliabilityInference:
 def __init__(self,artifact):
  if artifact['format']!=RELIABILITY_FORMAT or artifact['base_filter']['format']!=V72_FILTER_FORMAT or tuple(artifact['reliability_feature_names'])!=RELIABILITY_NAMES:raise ValueError('reliability artifact schema')
  self.art=artifact;self.base=LearnedStateFilter(artifact['base_filter']);self.rf=ReliabilityFeatures()
 def reset(self):self.base.reset();self.rf.reset()
 def step(self,X,G,X_valid=None,G_valid=None,raw_schedule=None,*,reset=False):
  if reset:self.reset()
  e,s,c,N,ok=self.base.features.step(X,G,X_valid,G_valid,raw_schedule,reset=reset);v,F=self.rf.step(self.base,e,s,c,N,ok);R=len(X)
  if F is None:
   z=np.zeros(R,float);return {'supported':False,'admit_vacant':np.zeros(R,bool),'p_vacant_now':z.copy(),'p_vacant_action':z.copy(),'p_joint_vacant':z.copy(),'p_vacant_now_count_distribution':z.copy(),'admission_score':z.copy(),'expected_count_now':z.copy(),'expected_count_action':z.copy(),'p_building_occupied_action':None,'p_opening_within_30m':None,'opening_applicable':False,'opening_deployment_enabled':False}
  out=filter_predict(self.art['base_filter'],v,c,N);score=reliability_score(self.art,F);out['admission_score']=score;out['room_supported']=np.asarray(s,bool).copy();out['admit_vacant']=v72_admission(score,N,self.art['admission_threshold'],True)&out['room_supported'];return out
