"""Physical equivalent-service economic projection. Preserve airflow and
supply temperature for both return-air uncertainty corners. Lower fan
pressure and optimize recirculation by the exact fan/chiller slope when these
changes cannot change thermal service. Native action otherwise unchanged.
"""
def _r4_project_equiv(a,u,out,current,demand,lower,low,high,c,d,base,flush):
 cfg=globals().get('V83_CONFIG',{});sl=a.slices.get(id(u));C=V82_COUNTER
 if not cfg.get('r4_equiv',False) or sl is None or flush or a.ctx_eod_off or a.ctx_empty or a.holiday_mode or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not d[u['run']] or np.any(base[2]>1.e-8)or np.any(demand>1.e-8):return base
 lo,hi=a.baseline.comfort;g=a.response.gain[sl];F=low-g*lower;vac=(low<lo-.5)&(high>hi+.5)
 if any(a._emergency_risk(current,F,~vac,lo,hi,a.ctx_now)):return base
 lim=a._running_limits();pmin=lim.min_peak if lim else 1.;dmin=lim.min_damper if lim else .10;rmax=min(.7,lim.max_recirc if lim else .7)
 cv=a.MAX_FLOW_M3_S
 if a.adaptive_hvac and a.hvac_id is not None:cv=a.hvac_id.get_ahu_max_flow(a._ahu_index(u),emergency=False)
 cap=cv*a.AIR_RHO_CP;area=a.areas[id(u)];ret=float(area@current);fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP);r0=min(rmax,(1+float(c[u['recirc']]))*.5);s0=295+10*float(c[u['supply']]);p0=math.sqrt(max(0.,5*(1+float(c[u['pressure']]))));ar0=base[0].copy();S0=min(s0,r0*ret+(1-r0)*out)
 if not np.allclose(base[1],ar0*S0,rtol=2e-6,atol=2e-6) or np.any(ar0<=0) or p0>1.6:return base
 if S0>np.min(current):return base
 # For fixed actual room flow, smallest legal peak is exactly determined
 # by the maximum required damper; check floor feasibility too.
 p_req=max(pmin,float(np.max(ar0))/a.AIR)
 if p_req>p0+1.e-7 or p_req>1.6:return base
 margin=float(cfg.get('r4_equiv_return_margin',.25));retv=np.array([ret-margin,ret,ret+margin]);outv=np.array([out,out,out]);mixed0=r0*retv+(1-r0)*outv;sup0=np.minimum(s0,mixed0)
 def e(r,p,s,ar):
  mix=r*retv+(1-r)*outv
  return ar.sum()*(fan*p*p*(2-r)+np.maximum(0.,mix-s)/a.COOL_COP)
 e0=e(r0,p0,s0,ar0);R=[r0,0.,rmax]
 if abs(ret-out)>.01:R.append(np.clip((s0-out)/(ret-out),0.,rmax))
 best=None;bs=0.
 C['r4_equiv_calls']+=1
 for rv in np.unique(R):
  row=_v82_quant_row(a,ar0,s0,float(rv),low,lower,ret,out,lim,cap,'r4_equiv',requested_pressure=p_req)
  if row is None:continue
  ss,rr,pn,dd,ar,vv,ll=row;Sx=np.minimum(ss,rr*retv+(1-rr)*outv)
  if np.max(np.abs(Sx-sup0))>1.e-6 or np.max(np.abs(ar-ar0))>2.e-6:continue
  de=e(rr,pn,ss,ar)-e0
  if np.max(de)>-max(1.e-8,float(cfg.get('r4_equiv_gain',.0001))*float(e0[1])):continue
  if float(np.mean(de))<bs:bs=float(np.mean(de));best=row
 if best is None:return base
 ss,rr,pn,dd,ar,vv,ll=best;c[u['supply']]=(ss-295.)/10.;c[u['pressure']]=np.clip(.2*pn*pn-1,-1,1);c[u['recirc']]=2*rr-1
 for zz,dv in zip(u['zones'],dd):c[zz['damper']]=2*dv-1
 C['r4_equiv_selected']+=1;C['r4_equiv_gain_kw']-=bs
 return ar,ar*min(ss,rr*ret+(1-rr)*out),vv
class AdaptiveBuildingActor(AdaptiveBuildingActor):
 def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
  b=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
  if globals().get('V83_CONFIG',{}).get('r4_equiv',False):
   try:return _r4_project_equiv(self,unit,outside,current,demand,lower,low,high,continuous,discrete,b,flush_only)
   except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError):V82_COUNTER['r4_equiv_error']+=1
  return b
