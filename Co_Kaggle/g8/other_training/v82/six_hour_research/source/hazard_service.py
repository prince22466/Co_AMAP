"""Public-history-conditioned room thermal debt budget.
A vacant room may spend thermal reserve only if historical conditional
reoccupancy hazard and legal projected recovery both support it. Crucially
the permitted debt is local, varies with room-specific gain, current
headcount regime, recovery airflow, and prior same-clock usage.
"""
def _hazard_update(a,people):
    cfg=globals().get('HAZARD_CONFIG',{})
    p=np.asarray(getattr(a,'_v83_pocc',None),float)
    if p.shape!=(a.total_zones,) or not np.isfinite(p).all():return
    if not hasattr(a,'_hazard_history') or a._hazard_history is None:
        a._hazard_history=HazardHistory(a.total_zones,min_days=cfg.get('min_days',2),span=cfg.get('span',2))
    t=int(getattr(a,'_v72_call_tick',-1))
    if t<0:return
    last=getattr(a,'_hazard_last',None)
    if last is not None and (t-last)%2016 not in (0,1):
        a._hazard_history=HazardHistory(a.total_zones,min_days=cfg.get('min_days',2),span=cfg.get('span',2))
    a._hazard_last=t
    a._hazard_history.observe(round(a.ctx_hod*12),a.ctx_weekday,p,float(people))
    # Store only causal completed-day forecast, not current-day future truth.
    a._hazard_forecast=a._hazard_history.predict((3,6,12,24))

def _hazard_service(a,u,out,x,demand,lower,low,high,c,d,base,flush):
    cfg=globals().get('HAZARD_CONFIG',{});C=V82_COUNTER
    if not cfg or not a.ctx_now or a.ctx_people<=0:return base
    z=context(a,u,out,x,demand,lower,low,high,c,d,base,flush)
    if z is None:return base
    F,g,m,sig,p,air,ret,r0,s0,pk0,S0,T0=(z[k]for k in ('F','g','m','sig','p','air','ret','r0','s0','pk0','S0','T0'))
    lo,hi=a.baseline.comfort;n=len(x);sl=z['sl']
    ph=getattr(a,'_r3_phase',None);closing=ph=='close'
    if cfg.get('close_only',False) and not closing:return base
    flow_gap=np.asarray(getattr(a,'_r3_flow_gap',None),float);flow_count=np.asarray(getattr(a,'_r3_flow_count',None),float);heat=np.asarray(getattr(a,'_r3_heat_prob',None),float)
    shape=(a.total_zones,)
    if flow_gap.shape!=shape or flow_count.shape!=shape or heat.shape!=shape:return base
    confirmed=(flow_count[sl]==0)&(flow_gap[sl]>=float(cfg.get('gap',6.)))&(heat[sl]<float(cfg.get('heat_max',.4)))
    if cfg.get('require_confirmed',True):eligible=confirmed&(p<float(cfg.get('pmax',.15)))
    else:eligible=(p<float(cfg.get('pmax',.15)))&(confirmed|(p<.035))
    # A room already at its legal damper floor can still save cooling
    # when the common SAT is raised and other rooms retain service.
    if not cfg.get('allow_floor',True):eligible&=(air>z['pmin']*a.AIR*z['dmin']+1.e-6)
    else:eligible&=air>0.
    if not eligible.any():return base
    q=getattr(a,'_hazard_forecast',None)
    if q is None:
        if cfg.get('history_required',True):return base
        hprob=np.tile(p,(4,1));support=np.zeros_like(hprob)
    else:hprob,support=(np.asarray(v,float)[:,sl]for v in q)
    if hprob.shape!=(4,n) or not np.isfinite(hprob).all():return base
    native_future=np.asarray(getattr(a,'_v83_pocc_future',None),float)
    nativefuture=native_future[-1,sl]if native_future.ndim==2 and native_future.shape[1]==a.total_zones and np.isfinite(native_future).all()else p
    # Short horizon uncertainty is high if the native predictor expects a
    # return. Long-horizon prior may lower excessive uniform conservatism
    # only with independent support across completed previous days.
    risk=np.maximum(p[None],hprob)
    risk[0]=np.maximum(risk[0],nativefuture*float(cfg.get('native_mix',.45)))
    risk=np.maximum.accumulate(risk,axis=0)
    thresholds=float(cfg.get('risk_cut',.20))
    okay=(risk<thresholds)&(support>=float(cfg.get('min_days',2)))
    if not cfg.get('history_required',True):
        okay[0]|=confirmed&(p<.04)&(nativefuture<.20)
    # Forecast supported recovery interval per room. User requested shorter
    # windows at opening/closing, not a calendar-specific frozen schedule.
    Hs=np.array([3,6,12,24])
    allowed=np.max(np.where(okay,Hs[:,None],0),axis=0)
    eligible&=allowed>0
    if not eligible.any():return base
    # Allocate legal recovery air simultaneously to all candidate rooms,
    # after preserving service of the other rooms. No room may assume the
    # entire fan flow independently. Native physical cap remains binding.
    cap=z['cap'];rmax=z['rmax'];pmin=z['pmin'];dmin=z['dmin'];cold=min(285.,rmax*ret+(1-rmax)*out)
    available=max(0.,cap-float(air[~eligible].sum()))
    recover_air=min(a.AIR*1.6,available/max(1,int(eligible.sum())))
    if recover_air<a.AIR*pmin*dmin:return base
    robust=np.maximum(.02,float(cfg.get('sigma_mult',1.25))*sig)
    # Enumerate recoverable warmer targets. Earliest plausible occupancy
    # horizon must exceed the worst-case return duration plus reporting lag.
    maxK=float(cfg.get('max_K',1.0));maxK*=1. if closing else float(cfg.get('core_scale',.65))
    best_delta=np.zeros(n);recovery_ticks=np.full(n,99,int)
    for K in np.linspace(.10,max(.10,maxK),max(2,int(round(maxK*10))+1)):
        temp=np.maximum(T0,hi+K);free=F+m*(temp-x)+robust
        y=temp.copy();steps=np.full(n,99,int)
        for k in range(1,13):
            yy=(free+g*recover_air*cold)/(1+g*recover_air)
            steps=np.where((steps==99)&(yy<=hi-robust*.35),k,steps)
            free=free+m*(yy-y);y=yy
        good=eligible&(steps+2<=allowed)&(temp>=T0)&(K<=maxK+1.e-9)
        best_delta=np.where(good,np.maximum(best_delta,temp-T0),best_delta)
        recovery_ticks=np.where(good,steps,recovery_ticks)
    eligible&=best_delta>.005
    if not eligible.any():return base
    # Limit new service debt when geography/observed cross-coupling is
    # uncertain. Thermal response itself is building-adaptive.
    best_delta*=float(cfg.get('release_fraction',.85))
    target=T0+best_delta
    qload=np.maximum(0.,(F-target)/g)
    C['hazard_eligible']+=int(eligible.sum());C['hazard_candidates']+=1
    we,*_=a._step_weights(a.horizon,a.ctx_now,a.ctx_soon);ew=float(we[0])
    fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP)
    def energy(s,r,pk,ar):return ew*float(ar.sum()*(fan*pk*pk*(2-r)+max(0.,r*ret+(1-r)*out-s)/a.COOL_COP))
    e0=energy(s0,r0,pk0,air);best=None;bs=0.
    probs=np.maximum(p,.01);mu=np.maximum(z['mu'],probs);denom=max(1.,a.ctx_people)
    # A building's own current and forecast observed occupancy, never actual
    # hidden room counts, weight potential discomfort.
    hazard12=risk[2]
    for s in np.unique(np.clip([s0,285.,s0+1.,s0+3.,s0+5.,np.min(np.where(qload>0,target-qload/(a.AIR*pmin),np.inf))],285.,305.)):
      for rr in sorted(set([r0,rmax]+([0.]if out<ret-.5 else []))):
        S=min(s,rr*ret+(1-rr)*out)
        if S>=np.min(x) or np.any((qload>0)&(target<=S+.02)):continue
        ar=qload/np.maximum(target-S,.05)
        row=_v82_quant_row(a,ar,s,rr,low,lower,ret,out,z['lim'],cap,'hazard')
        if row is None:continue
        ss,rr,pp,dd,aa,vv,_=row;su=min(ss,rr*ret+(1-rr)*out)
        tt=(F+g*aa*su)/(1+g*aa)
        hot=(F+robust+g*aa*min(ss,rr*(ret+.1)+(1-rr)*out))/(1+g*aa)
        oldhot=(F+robust+g*air*min(s0,r0*(ret+.1)+(1-r0)*out))/(1+g*air)
        if np.any(hot>np.where(eligible,np.maximum(oldhot,target+robust*.5),oldhot+1.e-5)) or np.any(tt<np.minimum(lo,T0)-1.e-6):continue
        debt=np.maximum(0.,tt-T0)
        # Expected thermal restoration and residual comfort penalty. More
        # probable returns / short forecast windows price debt more heavily.
        rec=ew/a.COOL_COP*np.sum(debt/g*np.maximum(hazard12,p))*float(cfg.get('recovery_weight',.30))
        riskloss=(.6/5.)*np.dot(mu/denom,np.maximum(0.,hot-hi)-np.maximum(0.,oldhot-hi))*float(cfg.get('discomfort_risk',1.))
        leak=ew/a.COOL_COP*np.sum(debt/g)*float(cfg.get('leak',.05))
        net=energy(ss,rr,pp,aa)-e0+rec+riskloss+leak
        if net<bs-max(1.e-8,e0*.0005):bs=net;best=dict(off=False,air=aa,S=su,sat=ss,recirc=rr,peak=pp,dampers=dd)
    if best is None:return base
    C['hazard_selected']+=1;C['hazard_rooms']+=int(np.sum(best['air']<air-1e-6));C['hazard_proxy_gain']-=float(bs)
    return emit(best,a,u,c,d,base)

class AdaptiveBuildingActor(AdaptiveBuildingActor):
 def reset(self):
  super().reset();self._hazard_history=None;self._hazard_forecast=None;self._hazard_last=None
 def _v73_plan_targets(self,baseline,now,soon,people,low,high,current,idle):
  res=super()._v73_plan_targets(baseline,now,soon,people,low,high,current,idle)
  if globals().get('HAZARD_CONFIG',{}):
   try:_hazard_update(self,people)
   except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError):V82_COUNTER['hazard_update_error']+=1;self._hazard_forecast=None
  return res
 def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
  res=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
  if globals().get('HAZARD_CONFIG',{}):
   try:return _hazard_service(self,unit,outside,current,demand,lower,low,high,continuous,discrete,res,flush_only)
   except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError,np.linalg.LinAlgError):V82_COUNTER['hazard_service_error']+=1
  return res
