"""Deployment-safe extraction library. This module imports no simulator, truth or reward API."""
import math
import numpy as np
from spec import ROOM_FEATURES, GLOBAL_FEATURES

def _vector(v,n):
 return np.asarray(v,dtype=float).copy() if v is not None else np.full(n,np.nan)
def _attr(x,k,n):return _vector(getattr(x,k,None),n)
def _finite(v):return float(v) if v is not None and math.isfinite(float(v)) else np.nan

def capture_predict_inputs(response,skip_adapt):
 """Immediately before native ZoneResponse.predict; copy causal t-2 observed/t-1 pending commands."""
 n=len(response.gain)
 o1,a1=(_vector(v,n) for v in response.observed)
 o2,a2=(_vector(v,n) for v in response.pending)
 return dict(obs_intercept=o1,obs_air=a1,pending_intercept=o2,pending_air=a2,skip=bool(skip_adapt))
def finish_prediction(c,result,n):
 c['cur']=_vector(result[0],n);c['idle']=_vector(result[1],n);return c

def static_actor_mapping(actor,baseline):
 """Only public notebook metadata and native actor room order."""
 zones=[z for u in baseline.ahus for z in u['zones']]
 n=len(zones);area=actor._room_areas(baseline,zones)
 area=_vector(area,n)
 ahu_index=np.concatenate([np.full(len(u['zones']),i,np.int32) for i,u in enumerate(baseline.ahus)])
 return area,ahu_index

def previous_commands(baseline,history,lag):
 n=sum(len(u['zones']) for u in baseline.ahus)
 if len(history)<lag:return [np.full(n,np.nan) for _ in range(9)]
 c,d=history[-lag];out=[[] for _ in range(9)]
 for u in baseline.ahus:
  for z in u['zones']:
   for ar,v in zip(out,(c[z['damper']],c[z['valve']],d[u['run']],c[u['supply']],c[u['pressure']],c[u['recirc']],d[baseline.water_run],c[baseline.water_supply],c[baseline.water_pressure])):ar.append(float(v))
 return list(map(lambda v:_vector(v,n),out))

def features_from_actor(actor,baseline,observation,now,soon,people,prediction,previous_count,action_history,mapping=None):
 """Call immediately before V68.targets; prediction is a copy from its causal predict call.
 Pass physical gateway observation, not any V71 virtual tank observation.
 No new observation/action, no env truth required. Return X[R,F], G[G] float32 (missing NaNs).
 `action_history` is the preceding at-most-two actual emitted actions, never the action being selected.
 `mapping` may cache static actor room areas and AHU indices for the same building.
 """
 r=actor.response;n=len(r.gain);T=_attr(r,'last',n);assert T.shape==(n,)
 p=prediction;b=baseline
 raw=b._value(observation,b.fields.get('num_occupants'))
 if mapping is None:mapping=static_actor_mapping(actor,b)
 area,ahu_index=mapping
 outside=_vector(np.asarray(actor.ctx_outdoor)[ahu_index],n);exp=_attr(actor,'wall_exposure',n)
 au=np.concatenate([actor.areas[id(u)] for u in b.ahus])
 attr=lambda k:_attr(r,k,n)
 vals=[T,attr('last_delta'),attr('innovation'),attr('innovation')-np.nanmedian(attr('innovation')),attr('stable'),
       attr('gain'),attr('memory'),attr('sigma'),p['cur'],p['idle'],attr('slab_temp'),attr('slab_coupling'),attr('ua_env'),attr('slab_gap'),attr('last_power'),
       p['obs_intercept'],p['obs_air'],p['obs_intercept']-p['obs_air']*T,p['pending_intercept'],p['pending_air'],p['pending_intercept']-p['pending_air']*T,
       outside,area,exp,au,*previous_commands(b,action_history,1),*previous_commands(b,action_history,2)]
 X=np.stack(vals,axis=-1).astype('float32');assert X.shape==(n,len(ROOM_FEATURES))
 G=np.asarray([float(people),float(people)-previous_count,float(now),float(soon),_finite(actor.ctx_hod),_finite(actor._decode_time(b,observation)[1]),_finite(b._value(observation,b.fields.get('hws_supply_water_temperature_sensor'))),actor._inferred_room_cap(),
       actor.peak_people,n,actor.day_steps,_finite(actor.hours_until_next_occupancy),float(p['skip']),r.steps,*b.comfort,len(action_history),raw],dtype='float32')
 assert G.shape==(len(GLOBAL_FEATURES),)
 return X,G
