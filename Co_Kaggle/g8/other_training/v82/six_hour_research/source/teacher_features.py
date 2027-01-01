"""Public observation + own command history feature stream, geometry-free
normalized features, shared by archive replay and live controller.
No room identifier, date, exact trajectory action lookup or evaluator fields.
"""
from collections import deque
import numpy as np
import math
class TeacherStream:
 def __init__(self,baseline,decode):
  self.b=baseline;self.decode=decode;self.zones=[z for u in baseline.ahus for z in u['zones']]
  self.groups=[];s=0
  for u in baseline.ahus:self.groups.append(slice(s,s+len(u['zones'])));s+=len(u['zones'])
  self.n=s;self.history=deque(maxlen=13);self.last_clock=None
 def frame(self,obs,prev):
  b=self.b;states=[b._read_zone(obs,z,b.comfort)for z in self.zones]
  if any(s is None for s in states):self.history.clear();return None
  T=np.array([s['temperature_k']for s in states]);lo,hi=b.comfort;w=max(1.,hi-lo)
  hod,dow=self.decode(b,obs);head=b._value(obs,b.fields.get('num_occupants'))
  now=b._value(obs,b.fields.get('comfort_mode_now'));soon=b._value(obs,b.fields.get('comfort_mode_soon'))
  if not np.isfinite(np.r_[T,hod,head,now,soon]).all() or dow is None:self.history.clear();return None
  tick=(dow*288+round(hod*12))%2016
  if self.last_clock is not None and (tick-self.last_clock)%2016!=1:self.history.clear()
  self.last_clock=tick
  if prev is None:ca,da=b._make_idle_actions()
  else:ca,da=(np.asarray(prev[k])for k in ('continuous_action','discrete_action'))
  if ca.shape!=(b.n_continuous,) or da.shape!=(b.n_discrete,):self.history.clear();return None
  past_d=(1+ca[[z['damper']for z in self.zones]])*.5
  past_v=(1+ca[[z['valve']for z in self.zones]])*.5
  h=list(self.history)
  def prior(k):return h[-k]if len(h)>=k else (T,head,past_d)
  t1,n1,d1=prior(1);t3,n3,d3=prior(3);t6,n6,d6=prior(6);t12,n12,d12=prior(12)
  self.history.append((T.copy(),float(head),past_d.copy()))
  X=[];groupX=[];outdoors=[]
  for u,sl in zip(b.ahus,self.groups):
   x=T[sl];n=len(x);o=b._value(obs,u['outdoor']);o=o if 210<=o<=330 else b._outdoor_temperature(obs,u['outdoor'])
   if not math.isfinite(o):return None
   outdoors.append(o)
   sat=295+10*float(ca[u['supply']]);pk=math.sqrt(max(0.,5*(1+float(ca[u['pressure']]))));rc=(1+float(ca[u['recirc']]))*.5
   common=np.array([(o-hi)/w,head/max(1,self.n),(head-n1)/max(1,self.n),(head-n6)/max(1,self.n),(head-n12)/max(1,self.n),(hod-b.morning)/12.,(b.evening-hod)/12.,float(dow<5),float(now>=.5),float(soon>=.5),(np.mean(x)-hi)/w,(np.max(x)-hi)/w,np.std(x)/w,(np.mean(T)-hi)/w,n/self.n,(sat-285.)/20.,pk,rc,float(da[u['run']]),np.mean(past_d[sl]),np.min(past_d[sl]),np.max(past_d[sl]),np.mean((x-t6[sl])/w),np.mean((x-t1[sl])/w)])
   local=np.c_[(x-hi)/w,(x-lo)/w,(x-x.mean())/w,(x-T.mean())/w,(x-t1[sl])/w,(x-t3[sl])/w,(x-t6[sl])/w,(x-t12[sl])/w,past_d[sl],past_v[sl],d3[sl],d6[sl],d12[sl],past_d[sl]-d3[sl],np.full(n,len(h)/12.)]
   X.append(np.c_[local,np.broadcast_to(common,(n,len(common)))])
   groupX.append(common)
  X=np.concatenate(X);G=np.stack(groupX)
  if not np.isfinite(X).all() or not np.isfinite(G).all():return None
  return dict(X=X,G=G,T=T,out=np.array(outdoors),head=head,hod=hod,weekday=dow<5,now=now>=.5,soon=soon>=.5)
def teacher_target(frame,baseline,action):
 # Exact action-derived service coefficient in kW/K for dry airflow.
 # Use observed return temperature as causal approximation, same in live.
 ca=np.asarray(action['continuous_action']);da=np.asarray(action['discrete_action'])
 T=frame['T'];g=[];sat=[];s=0;AIR=1.2*1.006*2*math.sqrt(.1)
 for j,u in enumerate(baseline.ahus):
  n=len(u['zones']);x=T[s:s+n];s+=n
  ss=295+10*float(ca[u['supply']]);pk=math.sqrt(max(0.,5*(1+float(ca[u['pressure']]))));rr=min(.7,max(0.,(1+float(ca[u['recirc']]))*.5))
  S=min(ss,rr*x.mean()+(1-rr)*frame['out'][j]);dp=(1+ca[[z['damper']for z in u['zones']]])*.5
  ar=AIR*pk*dp if da[u['run']] else np.zeros(n)
  g.extend((np.maximum(0.,ar*(x-S))/(AIR*max(1.,baseline.comfort[1]-285.))).tolist());sat.append((ss-285.)/20.)
 return np.asarray(g,float),np.asarray(sat,float)
