# Execute after all compact controller classes; daily_belief.py already exec'd.
class AdaptiveBuildingActor(AdaptiveBuildingActor):
 def reset(self):
  super().reset()
  self._daily_belief=None
 def _v73_plan_targets(self,baseline,now,soon,people,low,high,current,idle):
  result=super()._v73_plan_targets(baseline,now,soon,people,low,high,current,idle)
  cfg=globals().get('DAILY_BELIEF_CONFIG',{})
  if not cfg:return result
  try:
   p=np.asarray(getattr(self,'_v83_pocc',None),float);m=np.asarray(getattr(self,'_v83_count_forecast',None),float)
   if p.shape!=m.shape or p.shape!=(self.total_zones,) or not np.isfinite(p).all() or not np.isfinite(m).all():return result
   if self._daily_belief is None:self._daily_belief=DailyBelief(self.total_zones,**{k:v for k,v in cfg.items() if k not in ('forecast_mix','forecast_count')})
   pf=getattr(self,'_v83_pocc_future',None);hs=getattr(self,'_v83_horizons',None)
   q,mu,future=self._daily_belief.update(round(self.ctx_hod*12),self.ctx_weekday,p,m,float(people),future=pf,horizons=hs,forecast_mix=cfg.get('forecast_mix',0.))
   if np.max(abs(p-q))>1.e-7:V82_COUNTER['daily_belief_changed']+=1
   self._v83_pocc=q;self._v83_count_forecast=mu
   if future is not None:self._v83_pocc_future=future
   cf=np.asarray(getattr(self,'_v83_count_future',None),float)
   if cfg.get('forecast_count',False) and cf.ndim==2 and cf.shape[1]==self.total_zones and np.isfinite(cf).all() and hs is not None and len(hs)==len(cf):
    copy=cf.copy();slot=round(self.ctx_hod*12)%288
    for j,h in enumerate(hs):
     if h==0:copy[j]=mu;continue
     dest=slot+int(h)
     if dest>=288:continue
     hprior=self._daily_belief.prior(dest,self.ctx_weekday,forecast=True)
     if hprior is None:continue
     _,hm,conf,hn=hprior
     b=cfg.get('forecast_mix',0.)*conf
     # Opening prior uses only completed days' inferred headcount pattern.
     copy[j]=np.maximum(.003,(1-b)*copy[j]+b*hm)
    self._v83_count_future=copy
  except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError):V82_COUNTER['daily_belief_error']+=1
  return result
