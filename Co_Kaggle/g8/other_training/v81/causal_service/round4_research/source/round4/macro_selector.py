"""Conservative context-to-macro selection learned from offline matched
counterfactual outcomes. Runtime receives only current causal normalized
building features. No room/date identifiers, hidden score or service queries.
"""
import numpy as np
FEATURES=['people_per_room','hours_to_close','outside_mean','pocc_mean','pocc_low','vstrong','vstrong8','temp_mean_diff','temp_max_diff','temp_std']
class MacroSelector:
 def __init__(self,model):
  self.X=np.asarray(model['X'],float);self.Y=np.asarray(model['Y'],float);self.ph=np.asarray(model['phase'],int);self.scale=np.asarray(model['scale'],float);self.variants=list(model['variants']);self.k=int(model['k']);self.penalty=float(model['penalty']);self.min_gain=float(model['min_gain']);self.radius=float(model['radius'])
 def predict(self,f):
  x=np.array([f[k]for k in FEATURES]);g=int(f['phase_close']>.5);d=np.sqrt(np.mean(((self.X-x)/self.scale)**2,axis=1));d=np.where(self.ph==g,d,d+1.5)
  ix=np.argsort(d)[:min(self.k,len(d))];dist=d[ix]
  if len(ix)<3 or dist[0]>self.radius:return None,None,None
  w=np.exp(-dist**2/2);ess=w.sum()**2/np.sum(w*w);w/=w.sum();Y=self.Y[ix];mu=w@Y;var=w@((Y-mu)**2);upper=mu+self.penalty*np.sqrt(var/max(1.,ess));return upper,mu,dist[0]
 def choose(self,f):
  u,mu,d=self.predict(f)
  if u is None:return None
  j=int(np.argmin(u));return self.variants[j]if u[j]<-self.min_gain else None
