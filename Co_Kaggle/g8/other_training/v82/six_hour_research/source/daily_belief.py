"""Causal building-specific room usage prior from the controller's own
unaltered public-sensor posterior. Only completed previous days enter
the calendar prior; no measured per-room occupancy is required or stored.
"""
import numpy as np
from collections import deque
class DailyBelief:
 def __init__(self,n,history=10,days_min=1,span=2,blend=.35,trend=.3,projection=False,mode='linear',floor=.01):
  self.n=int(n);self.history=deque(maxlen=int(history));self.days_min=int(days_min);self.span=int(span);self.blend=float(blend);self.trend=float(trend);self.projection=bool(projection);self.mode=mode;self.floor=float(floor)
  self.day=None;self.last_slot=None;self.last=None;self._clear()
 def _clear(self):
  self.P=np.full((288,self.n),np.nan,np.float32);self.M=self.P.copy();self.N=np.full(288,np.nan,np.float32);self.day_peak=0.
 def begin(self,slot,weekday):
  slot=int(slot)%288;weekday=bool(weekday)
  if self.last_slot is not None and (slot<self.last_slot or weekday!=self.day):
   # Do not keep a partial trace with no useful evidence.
   if np.isfinite(self.N).sum()>=24:
    self.history.append((self.day,self.P.copy(),self.M.copy(),self.N.copy(),float(self.day_peak)))
   self._clear();self.last=None
  self.day=weekday;self.last_slot=slot
 def prior(self,slot,weekday,N=None,forecast=False):
  # Near-clock kernel only over completed previous days of the same class.
  # Headcount matching is useful after a delayed/early arrival or departure.
  slot=int(slot)%288;ps=[];ms=[];ws=[];nref=[]
  day_rows=[r for r in self.history if r[0]==bool(weekday)]
  if len(day_rows)<self.days_min:return None
  for age,r in enumerate(reversed(day_rows)):
   _,P,M,head,peak=r;idx=np.arange(max(0,slot-self.span),min(288,slot+self.span+1))
   good=np.isfinite(head[idx])&np.isfinite(P[idx]).all(1)&np.isfinite(M[idx]).all(1)
   idx=idx[good]
   if not len(idx):continue
   w=np.exp(-.5*((idx-slot)/max(1.,self.span))**2)
   if N is not None and not forecast:
    w*=np.exp(-.5*((head[idx]-N)/max(2.,.18*max(N,peak,1.)))**2)
   if w.sum()<1.e-6:continue
   w/=w.sum();ps.append(w@P[idx]);ms.append(w@M[idx]);nref.append(float(w@head[idx]));ws.append(.86**age)
  if len(ps)<self.days_min:return None
  ps=np.asarray(ps);ms=np.asarray(ms);w=np.asarray(ws);w/=w.sum();p=w@ps;m=w@ms
  # Confidence measured by repeatability, not certainty of the inferred label.
  var=w@((ps-p)**2);confidence=np.clip(1.-4.*var,0.,1.)*min(1.,len(ps)/3.)
  return p,m,confidence,float(w@np.asarray(nref))
 @staticmethod
 def _project(p,m,N,floor=.01):
  if N is None or not np.isfinite(N) or N<=0:return p,m
  # Solve shared log-odds intercept to respect aggregate people count,
  # preserving the room-specific conditional-count ratio.
  ratio=np.clip(m/np.maximum(p,1.e-5),1.,12.);logit=np.log(np.clip(p,floor,1-floor)/np.clip(1-p,floor,1-floor))
  if N>ratio.sum():return p,m
  lo=-20.;hi=20.
  for _ in range(40):
   c=(lo+hi)*.5;q=1/(1+np.exp(np.clip(-logit-c,-40,40)))
   if q@ratio<N:lo=c
   else:hi=c
  q=1/(1+np.exp(np.clip(-logit-(lo+hi)*.5,-40,40)));return q,q*ratio
 def update(self,slot,weekday,p,m,N,*,future=None,horizons=None,forecast_mix=0.):
  self.begin(slot,weekday);slot=int(slot)%288
  p=np.asarray(p,float);m=np.asarray(m,float)
  if p.shape!=m.shape or p.shape!=(self.n,) or not np.isfinite(np.r_[p,m,N]).all():return p,m,future
  nativep=p.copy();nativem=m.copy();p=np.clip(p,self.floor,1-self.floor);m=np.maximum(m,p)
  # The original independent model is the only evidence ever committed.
  rawp=p.copy();rawm=m.copy();pred=self.prior(slot,weekday,N)
  if pred is not None and N>0 and (self.blend>0 or self.projection):
   p0,m0,conf,n0=pred;beta=self.blend*conf
   if self.last is not None:
    lastp,lastN=self.last
    # When total headcount changes abruptly, trust current evidence more.
    beta*=np.exp(-self.trend*abs(N-lastN)/max(1.,N*.12))
   if self.mode=='logit':
    f=lambda q:np.log(np.clip(q,self.floor,1-self.floor)/np.clip(1-q,self.floor,1-self.floor))
    p=1./(1.+np.exp(np.clip(-((1-beta)*f(p)+beta*f(p0)),-40,40)))
   else:p=(1-beta)*p+beta*p0
   m=np.maximum(p,(1-beta)*m+beta*m0*min(2.,N/max(1.,n0)))
   if self.projection:p,m=self._project(p,m,N,self.floor)
  else:p,m=nativep,nativem
  pf=None if future is None else np.asarray(future,float).copy()
  if pf is not None and pf.ndim==2 and pf.shape[1]==self.n and horizons is not None and len(horizons)==len(pf):
   for j,h in enumerate(horizons):
    if h==0:pf[j]=p;continue
    dest=slot+int(h)
    if dest>=288:continue
    q=self.prior(dest,weekday,forecast=True)
    if q is None:continue
    ph,_,conf,_=q;b=float(forecast_mix)*conf
    # Shrink or expand current future posterior according to repeated room
    # patterns while preserving nonzero risk floor.
    pf[j]=np.clip((1-b)*pf[j]+b*ph,self.floor,1-self.floor)
  self.P[slot]=rawp;self.M[slot]=rawm;self.N[slot]=N;self.day_peak=max(self.day_peak,float(N));self.last=(rawp,float(N))
  return p,m,pf
