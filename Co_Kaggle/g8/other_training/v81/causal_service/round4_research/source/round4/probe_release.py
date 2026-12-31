"""Evaluator-only alternative causal candidate configuration. Uses current
public inferred room risk, native thermal state and legal dampers. No hidden
labels or scores. Not enabled in any deployed or ordinary benchmark actor.
"""
def _r4_probe(a,u,out,current,demand,lower,low,high,c,d,base,flush):
 cfg=globals().get('V83_CONFIG',{});sl=a.slices.get(id(u));C=V82_COUNTER
 if not cfg.get('r4_probe',False) or sl is None or flush or not a.ctx_now or a.ctx_eod_off or a.ctx_empty or a.holiday_mode or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not d[u['run']] or np.any(base[2]>1.e-8) or np.any(demand>1.e-8):return base
 g=a.response.gain[sl];F=low-g*lower;lo,hi=a.baseline.comfort;vac=(low<lo-.5)&(high>hi+.5)
 if any(a._emergency_risk(current,F,~vac,lo,hi,True)) or out<lo or np.any(current<lo+.03) or np.any(F<lo+.03):return base
 p=np.asarray(getattr(a,'_v83_pocc',None),float)
 if p.shape!=(a.total_zones,) or not np.isfinite(p).all():return base
 P=p[sl];air=base[0].copy();lim=a._running_limits();dmin=lim.min_damper if lim else .10;pmin=lim.min_peak if lim else 1.
 s=295+10*float(c[u['supply']]);r=min(lim.max_recirc if lim else .7,(1+float(c[u['recirc']]))*.5);pk=math.sqrt(max(0.,5*(1+float(c[u['pressure']]))));ret=float(a.areas[id(u)]@current);S=min(s,r*ret+(1-r)*out);T=(F+g*air*S)/(1+g*air)
 if not np.allclose(base[1],air*S,rtol=2e-6,atol=2e-6):return base
 cut=float(cfg.get('r4_probe_p',.4));eligible=(P<cut)&(air>a.AIR*pk*dmin+1e-6);slack=float(cfg.get('r4_probe_K',.4))*np.clip(1-P/max(.01,cut),0.,1.)
 # This diagnostic permits bounded additional room drift in likely vacant
 # rooms so we can measure actual recovery debt, not claim safety proven.
 target=np.maximum(T,hi+slack);req=np.maximum(0.,(F-target)/(g*np.maximum(target-S,.1)));new=np.where(eligible,np.maximum(a.AIR*pk*dmin,np.maximum(req,air*float(cfg.get('r4_probe_frac',.7)))),air)
 if not np.any(new<air-1e-6):return base
 cv=a.MAX_FLOW_M3_S
 if a.adaptive_hvac and a.hvac_id is not None:cv=a.hvac_id.get_ahu_max_flow(a._ahu_index(u),emergency=False)
 cap=cv*a.AIR_RHO_CP;row=_v82_quant_row(a,new,s,r,low,lower,ret,out,lim,cap,'r4_probe',requested_pressure=pk)
 if row is None:return base
 ss,rr,pn,dd,aa,vv,ll=row
 if not np.any(aa<air-1e-6):return base
 for z0,dd0 in zip(u['zones'],dd):c[z0['damper']]=2*dd0-1
 C['r4_probe_selected']+=1
 return aa,aa*min(ss,rr*ret+(1-rr)*out),vv
class AdaptiveBuildingActor(AdaptiveBuildingActor):
 def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
  b=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
  if globals().get('V83_CONFIG',{}).get('r4_probe',False):
   try:return _r4_probe(self,unit,outside,current,demand,lower,low,high,continuous,discrete,b,flush_only)
   except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError):V82_COUNTER['r4_probe_error']+=1
  return b
