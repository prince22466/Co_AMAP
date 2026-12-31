"""Room-first marginal cooling allocation at a shared AHU. Enumerate shared
supply and legal pressure; optimize room thermal service with expected actual
person-weighted loss and explicit short/long recovery charge. Candidate must
reduce first-step physical energy, and no new heating/safety bypass.
"""
def _r4_economic(a,u,out,current,demand,lower,low,high,c,d,base,flush):
 cfg=globals().get('V83_CONFIG',{});sl=a.slices.get(id(u));C=V82_COUNTER
 if not cfg.get('r4_econ',False)or sl is None or flush or not a.ctx_now or a.ctx_eod_off or a.ctx_empty or a.holiday_mode or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not d[u['run']] or np.any(base[2]>1.e-8) or np.any(demand>1.e-8):return base
 ph=getattr(a,'_r3_phase',None)
 if cfg.get('r4_econ_phase','all') not in ('all',ph):return base
 # Exclude first-arrival uncertainty even if phase heuristic misclassifies.
 if a.ctx_hod<a.baseline.morning+float(cfg.get('r4_econ_open_skip',1.0)):return base
 lo,hi=a.baseline.comfort;g=a.response.gain[sl];m=a.response.memory[sl];F=low-g*lower;n=len(current)
 if not np.isfinite(np.r_[current,F,g,m]).all() or np.any(g<=0.) or np.any(current<lo+.03) or np.any(F<lo+.03) or out<lo:return base
 vac=(low<lo-.5)&(high>hi+.5)
 if any(a._emergency_risk(current,F,~vac,lo,hi,True)):return base
 P=np.asarray(getattr(a,'_v83_pocc',None),float);M=np.asarray(getattr(a,'_v83_count_forecast',None),float)
 if P.shape!=(a.total_zones,) or M.shape!=P.shape or not np.isfinite(P).all() or not np.isfinite(M).all() or M.sum()<=1.e-8:return base
 p=P[sl];mu=M[sl];p=np.clip(p,0.,1.);future=np.asarray(getattr(a,'_v83_pocc_future',None),float)
 fprob=np.maximum(p,future[-1,sl])if future.ndim==2 and future.shape[1]==a.total_zones and np.isfinite(future).all() else p.copy()
 lim=a._running_limits();pmin=lim.min_peak if lim else 1.;dmin=lim.min_damper if lim else .10;rmax=min(.7,lim.max_recirc if lim else .7)
 cv=a.MAX_FLOW_M3_S
 if a.adaptive_hvac and a.hvac_id is not None:cv=a.hvac_id.get_ahu_max_flow(a._ahu_index(u),emergency=False)
 cap=cv*a.AIR_RHO_CP;area=a.areas[id(u)];ret=float(area@current);fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP);r0=min(rmax,(1+float(c[u['recirc']]))*.5);s0=295+10*float(c[u['supply']]);pk0=math.sqrt(max(0.,5*(1+float(c[u['pressure']]))));ar0=base[0].copy();S0=min(s0,r0*ret+(1-r0)*out)
 if not np.allclose(base[1],ar0*S0,rtol=2e-6,atol=2e-6)or np.any(S0>current):return base
 T0=(F+g*ar0*S0)/(1+g*ar0);G=g.copy();FF=F.copy();use_rom=cfg.get('r4_econ_rom',False);z=getattr(a,'_r3_rom',None)
 if use_rom and z is not None:
  # Correct differential gain without altering the incumbent model endpoint;
  # full independent ROM prediction used only for the conservative guard.
  gd=np.diag(z['G'])[sl];ok=(z['nerr'][sl]>=10)&(z['err'][sl]<z['native_err'][sl]*1.2)&np.isfinite(gd)&(gd>.03)&(gd<2.)
  G=np.where(ok,gd,g);FF=T0-G*ar0*(S0-T0)
 # Matched conservative risk envelope: thermal event high-confidence vacancy
 # reduces estimated occupancy risk, but it does not erase future arrivals.
 gap=np.asarray(getattr(a,'_r3_flow_gap',None),float);cc=np.asarray(getattr(a,'_r3_flow_count',None),float);hp=np.asarray(getattr(a,'_r3_heat_prob',None),float);strong=np.zeros(n,bool)
 if gap.shape==P.shape and cc.shape==P.shape and hp.shape==P.shape:
  th=float(cfg.get('r4_econ_gap_close',4.) if ph=='close'else cfg.get('r4_econ_gap_core',6.));strong=(cc[sl]==0)&(gap[sl]>=th)&(hp[sl]<float(cfg.get('r4_econ_heat',.5)))&(p<=float(cfg.get('r4_econ_p',.3)))
 floor=float(cfg.get('r4_econ_floor',.035));w=(np.maximum(mu,0.)+floor)/(M.sum()+floor*a.total_zones)
 # Preserve nonzero count weight even with near-certain inferred vacancy.
 # Do not use any simulator labels here; risk floor limits confident release.
 risk=float(cfg.get('r4_econ_risk',1.));sigma=np.clip(a.response.sigma[sl]*float(cfg.get('r4_econ_sigma',.7)),.006,.15)
 close=ph=='close';wide=float(cfg.get('r4_econ_K_close',1.5)if close else cfg.get('r4_econ_K_core',.35));unconf=float(cfg.get('r4_econ_unconf',.08));cut=max(.01,float(cfg.get('r4_econ_p',.3)))
 slack=np.where(strong,wide*np.clip(1-p/cut,0.,1.),unconf*np.clip(1-p/cut,0.,1.))
 slack=np.where(vac,np.maximum(slack,np.minimum(high-hi,wide)),slack);maxhot=np.maximum(T0,hi+slack);mincold=np.minimum(T0,lo+.025)
 if cfg.get('r4_latch',False):
  ll=getattr(a,'_r4_latch_state',None)
  if ll is not None:maxhot=np.where(ll['latch'][sl],np.maximum(T0,hi-.025),maxhot)
 # Cold-side and independent two-step legal recovery capacity retained.
 cold=min(285.,rmax*ret+(1-rmax)*out);recair=min(a.AIR*1.6,cap/n)
 recT=(F+g*recair*cold)/(1+g*recair);ability=np.maximum(0.,hi-recT)
 maxhot=np.minimum(maxhot,np.maximum(T0,hi+np.minimum(slack,ability*.8)))
 horizon=max(3,min(12,int(cfg.get('r4_econ_horizon',6))));we,wg,occ,te,tg,ts=a._step_weights(horizon,a.ctx_now,a.ctx_soon);ew=float(we[0]);futew=float(np.mean(we[1:horizon]));
 # Pay a thermal service debt for warmer endpoint compared to the same
 # incumbent state; future probability and room memory shape the repayment.
 # Near the end of day, the next opening risk remains nonzero.
 fprob=np.maximum(fprob,float(cfg.get('r4_econ_return_floor',.08)));rec_w=float(cfg.get('r4_econ_debt_close',.3)if close else cfg.get('r4_econ_debt_core',.75));debt=futew/a.COOL_COP*rec_w*fprob/G
 if cfg.get('r4_econ_impulse_debt',False) and z is not None:
  # Physical response of every affected room to ONE unit of avoided cooling
  # service in this room at k intervals later, including shared thermal mass.
  alpha=np.asarray(z['alpha'],float);slow=np.asarray(z['slowG'],float);allg=np.maximum(np.diag(z['G']),.05);idx=np.arange(a.total_zones)[sl]
  def imp(k):return np.maximum(0.,np.einsum('kij,k->ij',slow,alpha*(1-alpha)**max(0,k-1)))[:,idx]
  short=imp(int(cfg.get('r4_econ_short_lag',3)))
  # Marginal energy per delivered thermal kW, includes outdoor air/fan.
  mixr=rmax*ret+(1-rmax)*out;unit_energy=futew*(fan*pmin*pmin*(2-rmax)+max(0.,mixr-285.)/a.COOL_COP)/max(1.,hi-285.)
  allp=np.maximum(P,.03)
  if future.ndim==2 and future.shape[1]==a.total_zones and np.isfinite(future).all():allp=np.maximum(allp,future[-1])
  sc=unit_energy*(allp/allg)@short
  # Same command's non-immediate retained heat at next plausible opening.
  hours=(24-a.ctx_hod+a.baseline.morning)%24;hours=max(1.,hours);lag=max(12,round(12*hours));long=imp(lag)
  morning=np.array([int(a.baseline.morning)%24]);we_open,_=a._elec_gas_weights(morning,True);longcoef=float(we_open[0])*(fan*pmin*pmin*(2-rmax)+max(0.,mixr-285.)/a.COOL_COP)/max(1.,hi-285.)
  lc=longcoef*((1-allp)/allg)@long
  debt=(float(cfg.get('r4_econ_short_scale',1.))*sc+float(cfg.get('r4_econ_long_scale',1.))*lc)/G
  # Keep a modest conservative marginal floor on model-unsupported debt.
  debt=np.maximum(debt,float(cfg.get('r4_econ_debt_floor',.02))*futew/a.COOL_COP/G)
  C['r4_econ_debt_calls']+=1;C['r4_econ_debt_long_sum']+=float(np.sum(lc));C['r4_econ_debt_short_sum']+=float(np.sum(sc))

 # Factorize each fixed shared mode. For each room choose from physical
 # inverse-service breakpoints: incumbent, comfort edge, bounded warmer,
 # damper floor and available recovery limit.
 Sats=[s0,285.]
 if cfg.get('r4_econ_joint',True):
  # Every breakpoint where target can be met at floor or max damper can
  # change which room bottlenecks the common SAT, avoiding coarse grid only.
  for tar in (T0,np.minimum(maxhot,hi),maxhot):
   req=np.maximum(0.,(FF-tar)/G);Sats.extend((tar-req/(a.AIR*pmin)).tolist());Sats.extend((tar-req/(a.AIR*pmin*dmin)).tolist())
  Sats.extend(np.arange(285.,305.01,float(cfg.get('r4_econ_sat_grid',.5))).tolist())
 Sats=np.unique(np.clip(Sats,285.,305.));rvals=np.unique([r0,rmax]+([0.]if out<ret-1. else []));pvals=np.unique([pmin,pk0])
 # For core near-optimal cold SAT, allow a room-only mode and skip warm
 # enumerations if all rooms have nonzero service and no slack opportunity.
 if not cfg.get('r4_econ_joint',True):Sats=np.array([s0]);rvals=np.array([r0]);pvals=np.array([pk0])
 S,R,K=np.meshgrid(Sats,rvals,pvals,indexing='ij');S=S.ravel();R=R.ravel();K=K.ravel();mix=R*ret+(1-R)*out;sup=np.minimum(S,mix);cpa=ew*(fan*K*K*(2-R)+np.maximum(0.,mix-S)/a.COOL_COP)
 # Exact candidate temperature relative to native endpoint. Small slopes
 # near comfort edge rewarded; hard bounds never violated.
 tt=np.stack([T0,np.maximum(T0,hi-sigma),np.maximum(T0,hi),maxhot]+[T0+(maxhot-T0)*x for x in (.25,.5,.75)],axis=0);q=np.maximum(0.,(FF[None]-tt)/G[None]);A=q[None]/np.maximum(tt[None]-sup[:,None,None],.1)
 amin=a.AIR*K[:,None,None]*dmin;amax=a.AIR*K[:,None,None];A=np.maximum(A,amin)
 # explicitly consider minimum damper for every room and supply mode
 A=np.concatenate([A,np.broadcast_to(amin,(len(S),1,n))],axis=1);T=(FF+G*A*sup[:,None,None])/(1+G*A)
 feasible=(A<=amax+1.e-8)&(T<=maxhot+1.e-6)&(T>=mincold-1.e-6)&(sup[:,None,None]<=current[None,None,:]);hot=.5*np.maximum(0.,T-hi)+.5*np.maximum(0.,T+sigma-hi);dis=risk*(.6/5.)*w*hot;recovery=debt*np.maximum(0.,T-T0)
 obj=cpa[:,None,None]*A+dis+recovery;obj=np.where(feasible,obj,np.inf);k=np.argmin(obj,axis=1);idx=np.arange(len(S))[:,None];jj=np.arange(n)[None,:];aa=A[idx,k,jj];vv=T[idx,k,jj];v=obj[idx,k,jj].sum(1);ok=np.isfinite(v)&(aa.sum(1)<=cap+1.e-8)
 if not ok.any():return base
 C['r4_econ_calls']+=1
 def score(s,r,pk,ar,t):
  # Recompute actual mixed-return estimate using the predicted room state.
  meter=r*float(area@t)+(1-r)*out;energy=ew*float(ar.sum())*(fan*pk*pk*(2-r)+max(0.,meter-s)/a.COOL_COP)
  dis=float(np.dot((.6/5.)*risk*w,.5*np.maximum(0.,t-hi)+.5*np.maximum(0.,t+sigma-hi)))
  rec=float(np.sum(debt*np.maximum(0.,t-T0)));return energy,energy+dis+rec
 en0,e0=score(s0,r0,pk0,ar0,T0)
 best=None;bs=e0;bestroom=None;brs=e0
 roommode=(np.abs(S-s0)<1.e-6)&(np.abs(R-r0)<1.e-6)&(np.abs(K-pk0)<1.e-6)
 order=np.unique(np.r_[np.argsort(np.where(ok,v,np.inf))[:min(len(v),20)],np.flatnonzero(roommode&ok)])
 for i in order:
  if not ok[i]:break
  row=_v82_quant_row(a,aa[i],float(S[i]),float(R[i]),low,lower,ret,out,lim,cap,'r4_econ',requested_pressure=float(K[i]))
  if row is None:continue
  ss,rr,pn,dd,ar,vv0,ll=row;Sx=min(ss,rr*ret+(1-rr)*out);Tn=(FF+G*ar*Sx)/(1+G*ar);native=(F+g*ar*Sx)/(1+g*ar)
  if np.any(Tn>maxhot+1.e-6)or np.any(Tn<mincold-1.e-6)or np.any(native>maxhot+float(cfg.get('r4_econ_native_tol',.03)))or np.any(native<np.minimum(lo,T0)-1.e-7):continue
  en,sc=score(ss,rr,pn,ar,Tn)
  if en>=en0-max(1.e-9,en0*float(cfg.get('r4_econ_egain',.001))):continue
  if sc<bs-1.e-9:bs=sc;best=(row,en)
  if roommode[i]and sc<brs-1.e-9:brs=sc;bestroom=(row,en)
 # Whole AHU coast is another legal option only if every possible occupant
 # risk and native recovery are strong enough. High-confidence group vacancy
 # is rare, so no extrapolation to unsampled room/AHU combinations.
 if cfg.get('r4_econ_off',False)and close and np.all(strong)and np.max(p)<.12 and np.sum(p)<.25:
  Tn=FF;nat=F;en,sc=score(305.,rmax,pmin,np.zeros(n),Tn)
  if np.all(Tn<=maxhot+1.e-6)and np.all(nat<=maxhot+.03)and sc<bs-1.e-9:best=('off',en);bs=sc
 if cfg.get('r4_room_priority',False) and best is not None and bestroom is not None and best[0]!='off':
  # Prefer room-only allocation unless changing a shared actuator yields a
  # meaningful additional saving after thermal debt, not numerical noise.
  if brs-bs<max(1.e-8,float(cfg.get('r4_joint_margin',.003))*e0):best=bestroom;bs=brs;C['r4_room_priority']+=1
 if best is None or bs>=e0-max(1.e-8,float(cfg.get('r4_econ_gain',.001))*e0):return base
 if best[0]=='off':
  d[u['run']]=0;c[u['pressure']]=-1.;c[u['supply']]=1.;c[u['recirc']]=1.
  for zz in u['zones']:c[zz['damper']]=-1.
  _r4_latch_mark(a,sl,T0,FF);C['r4_econ_off']+=1;C['r4_econ_proxy_gain']+=e0-bs;return np.zeros(n),np.zeros(n),np.zeros(n)
 row,en=best;ss,rr,pn,dd,ar,vv0,ll=row;d[u['run']]=1;c[u['supply']]=(ss-295.)/10.;c[u['pressure']]=np.clip(.2*pn*pn-1,-1,1);c[u['recirc']]=2*rr-1
 for zz,dv in zip(u['zones'],dd):c[zz['damper']]=2*dv-1
 _r4_latch_mark(a,sl,T0,(FF+G*ar*min(ss,rr*ret+(1-rr)*out))/(1+G*ar));C['r4_econ_selected']+=1;C['r4_econ_proxy_gain']+=e0-bs;C['r4_econ_energy_saving']+=en0-en
 return ar,ar*min(ss,rr*ret+(1-rr)*out),vv0
class AdaptiveBuildingActor(AdaptiveBuildingActor):
 def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
  b=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
  if globals().get('V83_CONFIG',{}).get('r4_econ',False):
   try:return _r4_economic(self,unit,outside,current,demand,lower,low,high,continuous,discrete,b,flush_only)
   except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError,np.linalg.LinAlgError):V82_COUNTER['r4_econ_error']+=1
  return b
