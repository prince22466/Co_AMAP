"""Empirical hazard of reoccupancy conditional on inferred vacancy.
Only completed previous days' original public model outputs. Repeated
room-time patterns provide a soft prior; no future current-day observation.
"""
import numpy as np
from collections import deque
class HazardHistory:
 def __init__(self,n,history=10,min_days=2,span=2):
  self.n=int(n);self.history=deque(maxlen=history);self.min_days=int(min_days);self.span=int(span)
  self.day=None;self.slot=None;self.raw=np.full((288,n),np.nan,np.float32);self.N=np.full(288,np.nan,np.float32)
 def observe(self,slot,weekday,p,N):
  slot=int(slot)%288;weekday=bool(weekday)
  if self.slot is not None and (slot<self.slot or self.day!=weekday):
   if np.isfinite(self.N).sum()>=24:self.history.append((self.day,self.raw.copy(),self.N.copy(),{}))
   self.raw.fill(np.nan);self.N.fill(np.nan)
  self.day=weekday;self.slot=slot
  p=np.asarray(p,float)
  if p.shape==(self.n,) and np.isfinite(p).all() and np.isfinite(N):
   self.raw[slot]=np.clip(p,0.,1.);self.N[slot]=N
 def _future(self,P,N,cache,h):
  if h not in cache:
   v=np.lib.stride_tricks.sliding_window_view(P,h+1,axis=0)
   nv=np.lib.stride_tricks.sliding_window_view(N,h+1)
   ok=np.isfinite(v).all(-1)&np.isfinite(nv).all(-1)[:,None]
   # Missing observations never become evidence of absence.
   f=np.max(np.where(np.isfinite(v[...,1:]),v[...,1:],1.),axis=-1)
   cache[h]=(f,ok)
  return cache[h]
 def predict(self,horizons=(3,6,12,24),vacancy_cut=.3):
  if self.slot is None or not np.isfinite(self.N[self.slot]):return None
  ds=[d for d in self.history if d[0]==self.day]
  if len(ds)<self.min_days:return None
  s=self.slot;risks=np.zeros((len(horizons),self.n));weights=np.zeros_like(risks);support=np.zeros_like(risks)
  # For each room, condition on previous-day vacancy at this clock time.
  # Each completed day contributes at most one unit of evidence.
  for age,(_,P,N,cache) in enumerate(reversed(ds)):
   for j,h in enumerate(horizons):
    ks=np.arange(max(0,s-self.span),min(288-h,s+self.span+1))
    if not len(ks):continue
    future,valid=self._future(P,N,cache,h)
    w=np.clip(1.-P[ks]/vacancy_cut,0.,1.)
    w=np.where(valid[ks],w,0.)
    head_weight=np.exp(-.5*((N[ks]-self.N[s])/np.maximum(2.,.20*np.maximum.reduce([N[ks],np.full(len(ks),self.N[s]),np.ones(len(ks))])))**2)
    w*=np.where(np.isfinite(head_weight),head_weight,0.)[:,None]
    den=w.sum(0);usable=den>.05
    avg=np.sum(future[ks]*w,axis=0)/np.maximum(den,1.e-9)
    dw=.88**age*np.minimum(1.,den)
    risks[j]+=avg*dw;weights[j]+=dw;support[j]+=usable
  pred=np.divide(risks,weights,out=np.full_like(risks,1.),where=weights>1.e-8)
  # Weak evidence remains unknown. Monotone in horizon.
  pred=np.maximum.accumulate(np.clip(pred,0.,1.),axis=0)
  return pred,support
