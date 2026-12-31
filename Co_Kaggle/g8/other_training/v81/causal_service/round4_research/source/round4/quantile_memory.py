"""Online causal distribution of signed room temperature forecast errors.
Update only matured t+2 outcomes for actually issued commands. Empirical
expected overshoot replaces hand-tuned symmetric margin when supported.
"""
import numpy as np
class ThermalErrorMemory:
 def __init__(self,n,step=.01,limit=.6,decay=.985):
  self.n=n;self.bins=np.arange(-limit,limit+step/2,step);self.step=step;self.decay=decay
  self.hist=np.zeros((3,n,len(self.bins)),np.float32);self.count=np.zeros((3,n),np.float32);self.pending={};self.last=None
 def phase(self,a):
  # The predicted room-service phase is causal (headcount trend and schedule).
  if not a.ctx_now:return 0
  return 2 if getattr(a,'_r3_phase',None)=='close'else 1
 def observe(self,key,temp):
  if self.last==key:return
  if self.last is not None and (key-self.last)%2016!=1:self.pending.clear();self.hist.fill(0);self.count.fill(0)
  self.last=key;old=self.pending.pop(key,None)
  if old is None:return
  ph,pred,mask=old;err=np.asarray(temp,float)-pred
  ok=mask&np.isfinite(err);ix=np.flatnonzero(ok)
  if not len(ix):return
  j=np.clip(np.rint((err[ix]-self.bins[0])/self.step).astype(int),0,len(self.bins)-1)
  self.hist[ph,ix]*=self.decay;self.hist[ph,ix,j]+=1.;self.count[ph,ix]+=1.
 def enqueue(self,key,ph,pred,mask):
  self.pending[(key+2)%2016]=(int(ph),np.asarray(pred,float).copy(),np.asarray(mask,bool).copy())
 def expectation(self,ph,sl,T,hi,min_n=24,fallback_sigma=None):
  """T shape (...,room). Expected max(T+error-hi,0), empirical suffix.
  Cold-start fallback retains original uncertainty model. """
  h=self.hist[ph,sl].astype(float);mass=h.sum(1);supported=(self.count[ph,sl]>=min_n)&(mass>4.)
  p=h/np.maximum(mass[:,None],1.e-12);tail=np.cumsum(p[:,::-1],axis=1)[:,::-1];moment=np.cumsum((p*self.bins)[...,::-1],axis=1)[:,::-1]
  # Include only bins strictly above threshold. Append zeros at right edge.
  tail=np.pad(tail,((0,0),(0,1)));moment=np.pad(moment,((0,0),(0,1)))
  T=np.asarray(T,float);shape=T.shape;flat=T.reshape(-1,len(mass));u=hi-flat;j=np.searchsorted(self.bins,u,side='right');ix=np.arange(len(mass))[None,:]
  e=np.maximum(0.,moment[ix,j]-u*tail[ix,j]);sig=np.zeros(len(mass))if fallback_sigma is None else np.asarray(fallback_sigma,float)
  fallback=.5*np.maximum(0.,flat-hi)+.5*np.maximum(0.,flat+sig-hi)
  return np.where(supported[None],e,fallback).reshape(shape),supported
