"""Opening deadline heat-service LP. Different room airflow at EACH future
step, not fixed amplitude; full post-opening recovery in common objective.
Uses public clock, schedule, prior observed first-opening history, and current
causal thermal state. No labels or scores supplied to actor.
"""
from round4.lp_thermal import native_model,rom_model,post_model,q_from_flow,solve as r4_solve
from round4.lp_soft import solve_soft

def _r4_open(a,u,out,current,demand,lower,low,high,c,d,base,flush):
 cfg=globals().get('V83_CONFIG',{});sl=a.slices.get(id(u));C=V82_COUNTER
 if not cfg.get('r4_open',False) or sl is None or flush or a.ctx_now or not a.ctx_soon or a.ctx_people!=0. or a.ctx_empty or a.holiday_mode or a.ctx_eod_off or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not a.mpc_enabled:return base
 if np.any(base[2]>1.e-8) or np.any(demand>1.e-8):return base
 lo,hi=a.baseline.comfort;g=a.response.gain[sl];m=a.response.memory[sl];F=low-g*lower;n=len(current)
 if out<lo or np.any(current<lo+.03) or np.any(F<lo+.03) or any(a._emergency_risk(current,F,np.ones(n,bool),lo,hi,False)):return base
 slot=int(round(a.ctx_hod*12));deadline=int(round(a.baseline.morning*12));hist=getattr(a,'_v77_history',None)
 if hist is not None:
  for day in hist.days[int(not a.ctx_weekday)]:deadline=min(deadline,int(day['slot'])-1)
 N=deadline-slot
 if not 1<=N<=12:return base
 if cfg.get('r4_open_require_history',False) and (hist is None or not len(hist.days[int(not a.ctx_weekday)])):return base
 C['r4_open_calls']+=1
 H=N+int(cfg.get('r4_open_tail',6));H=min(18,H);cur=np.asarray(current,float);B=np.diag(g);sig=np.clip(a.response.sigma[sl],.003,.25)
 model=cfg.get('r4_open_model','native');z=getattr(a,'_r3_rom',None)
 if model=='rom':
  if z is None:return base
  ids=np.arange(a.total_zones)[sl];others=np.setdiff1d(np.arange(a.total_zones),ids);B=z['G'][np.ix_(ids,ids)];cur=z['cur'][sl];E=z['E1'][:,sl];slow=z['slowG'][:,ids][:,:,ids];cross=np.einsum('kij,kj->i',z['slowG'][:,ids][:,:,others],z['E1'][:,others])+z['G'][np.ix_(ids,others)]@z['q1'][others];H0=z['H2'][sl]+cross;drift=np.clip(z['drift'][sl],-.06,.06)
  trust=(z['nerr'][sl]>=int(cfg.get('r4_open_min_n',8)))&(z['err'][sl]<z['native_err'][sl]*float(cfg.get('r4_open_trust',1.25)))
  if trust.mean()<float(cfg.get('r4_open_trust_share',.4)):return base
  if not np.isfinite(np.r_[cur,H0,B.ravel(),E.ravel(),drift]).all():return base
  Z,A=rom_model(cur,H0,drift,E,B,slow,z['alpha'],H);extras=dict(B=B,slow=slow,alpha=z['alpha']);err=np.maximum(.015,z['err'][sl]);margin=np.maximum(float(cfg.get('r4_open_margin',.04)),np.minimum(.30,err*1.5))
 else:
  Z,A=native_model(cur,F,g,m,H);extras=dict(g=g,m=m);margin=np.maximum(float(cfg.get('r4_open_margin',.06)),np.minimum(.25,sig))
  # Include observed opening rebound as disturbance on the occupied horizon,
  # not a new hidden truth or an independent prediction.
  bias=getattr(hist,'forecast',None)
  if bias is not None and np.shape(bias)[1]==a.total_zones:
   for k in range(min(H,len(bias))):Z[k]+=np.clip(bias[k,sl],0.,.5)*float(cfg.get('r4_open_rebound',.5))
 lim=a._running_limits();pmin=lim.min_peak if lim else 1.;dmin=lim.min_damper if lim else .10;rmax=min(.7,lim.max_recirc if lim else .7)
 cv=a.MAX_FLOW_M3_S
 if a.adaptive_hvac and a.hvac_id is not None:cv=a.hvac_id.get_ahu_max_flow(a._ahu_index(u),emergency=False)
 cap=cv*a.AIR_RHO_CP;area=a.areas[id(u)];fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP);r0=min(rmax,(1+float(c[u['recirc']]))*.5);s0=295+10*float(c[u['supply']]);on0=bool(d[u['run']]);p0=math.sqrt(max(0.,5*(1+float(c[u['pressure']]))))if on0 else pmin;a0=base[0].copy()
 if on0 and (np.any(a0<=0) or not np.allclose(base[1],a0*min(s0,r0*float(area@current)+(1-r0)*out),rtol=2e-6,atol=2e-6)):return base
 q0,T0=q_from_flow(Z[0],B,a0,min(s0,r0*float(area@cur)+(1-r0)*out))if on0 else (np.zeros(n),Z[0])
 # Occupied first interval at N-1; no strict comfort before then. All rooms
 # must be ready except a small bounded relaxation for low predicted arrival
 # risk. Stronger schedule uncertainty expands readiness risk, not savings.
 UA=np.broadcast_to(np.maximum(cur,np.max(Z,axis=0))+.5,(H,n)).copy();LA=np.full((H,n),lo+.025)
 UA[N-1:]=hi-margin
 relax=float(cfg.get('r4_open_relax',0.))
 if relax>0:
  pf=np.asarray(getattr(a,'_v83_pocc_future',None),float);ps=np.asarray(getattr(a,'_v83_pocc',None),float);hs=np.asarray(getattr(a,'_v83_horizons',None))
  if pf.ndim==2 and pf.shape[1]==a.total_zones and np.isfinite(pf).all() and len(hs)==len(pf):
   j=min(len(hs)-1,int(np.searchsorted(hs,max(0,N-1))));pr=np.maximum(pf[j,sl],pf[min(j+1,len(hs)-1),sl]);relative=pr/max(.1,float(np.max(pr)));UA[N-1:]+=relax*np.clip(1-relative,0.,1.)
  else:UA[N-1:]+=min(relax,.08)
 soft=cfg.get('r4_open_soft',False) and hist is not None and len(hist.days[int(not a.ctx_weekday)])>=int(cfg.get('r4_open_risk_days',1))
 if soft:
  # At first arrival prior weight is deliberately diffuse: only actual past
  # public experience may concentrate it. No teacher-specific room identity.
  pf=np.asarray(getattr(a,'_v83_count_future',None),float);hs=np.asarray(getattr(a,'_v83_horizons',None));cf=np.asarray(getattr(a,'_v83_count_forecast',None),float);W=np.zeros((H,n));soft_hi=np.full((H,n),hi);soft_sigma=np.broadcast_to(np.minimum(.18,sig),(H,n)).copy()
  for k in range(N-1,H):
   v=np.ones(a.total_zones)
   if pf.ndim==2 and pf.shape[1]==a.total_zones and np.isfinite(pf).all() and len(hs)==len(pf):v=np.maximum(0.,pf[min(len(hs)-1,int(np.searchsorted(hs,k,side='right')-1))])+float(cfg.get('r4_open_floor',.15))
   W[k]=v[sl]/v.sum()*(.6/5.)*float(cfg.get('r4_open_risk',1.))
  UA[N-1:]=np.maximum(UA[N-1:],hi+float(cfg.get('r4_open_soft_K',.35)))
 # If baseline misses readiness on last action, allow its first predicted
 # outcome for comparison, not for admitting a worse alternative.
 UA[0]=np.maximum(UA[0],T0+1.e-7);LA[0]=np.minimum(LA[0],T0-1.e-7)
 slots=(slot+np.arange(1,H+1))%288;we,_=a._elec_gas_weights(slots//12,a.ctx_weekday)
 tt=np.arange(H);pats=[tt>=k for k in range(N+int(soft))]
 if cfg.get('r4_open_sparse',True) and on0 and N>2:pats.extend([(tt==0)|(tt>=k)for k in range(2,N)])
 pvals=sorted(set([pmin,min(1.6,max(pmin,1.25)),1.6]))if cfg.get('r4_open_pressure',True)else [pmin]
 # Minimize run prefix length but permit adaptive pulse early, and independent
 # per-step flow amplitude. Later occupied slots use same min pressure.
 def mode(pat,p,fix,terminal=None):
  S=np.full(H,285.);R=np.full(H,rmax);P=np.full(H,pmin);P[:N]=p
  if fix:
   if bool(pat[0])!=on0:return None
   S[0]=s0;R[0]=r0;P[0]=p0
  if np.any(pat & (S>=R*float(area@cur)+(1-R)*out-.1)):return None
  C['r4_open_lp']+=1
  if soft:return solve_soft(Z,A,pat,S,R,P,area,out,cur,we,fan,a.COOL_COP,cap,a.AIR,dmin,UA,LA,first_q=q0 if fix else None,terminal_extra=terminal,soft_hi=soft_hi,soft_weight=W,soft_sigma=soft_sigma)
  return r4_solve(Z,A,pat,S,R,P,area,out,cur,we,fan,a.COOL_COP,cap,a.AIR,dmin,UA,LA,first_q=q0 if fix else None,terminal_extra=terminal)
 refs=[]
 for pat in pats:
  for p in pvals:
   b=mode(pat,p,True)
   if b is not None:refs.append(b)
 if not refs:C['r4_open_no_ref']+=1;return base
 ref=min(refs,key=lambda b:b['cost']);refcost=float(ref['cost']);C['r4_open_ref']+=1
 M=post_model(n,H,[1,3,12],**extras);rref=ref['q'].ravel();tol=float(cfg.get('r4_open_debt_tol',.05));term=(np.vstack([A[-n:],M]),np.r_[A[-n:]@rref+tol,M@rref+tol])
 opts=[]
 for pat in pats:
  for p in pvals:
   b=mode(pat,p,False,term)
   if b is not None:opts.append(b)
 if not opts:return base
 opt=min(opts,key=lambda b:b['cost']);saving=refcost-float(opt['cost'])
 if saving<=max(1.e-8,refcost*float(cfg.get('r4_open_gain',.005))):return base
 run=bool(opt['pattern'][0]);ar=opt['air'][0];s=float(opt['sat'][0]);rr=float(opt['recirc'][0]);pp=float(opt['pressure'][0]);T=opt['temperature'][0]
 if not run:
  if not on0 or (N<=1 and not soft):return base
  # Independently verify native all-room legal recoverability from deferred
  # state. No fallback override due to an optimistic learned model.
  f=F.copy();y=current.copy();armax=np.full(n,min(a.AIR*1.6,cap/n))
  for k in range(N):
   aa=np.zeros(n)if k==0 else armax;Sx=min(285.,rmax*float(area@y)+(1-rmax)*out);Tn=(f+g*aa*Sx)/(1+g*aa);f=f+m*(Tn-y);y=Tn
  if soft:
   # Native recoverability still required; price weighted readiness risk
   # rather than treating every room as certain to be occupied. On the
   # final deadline interval, verify that legal next-interval service can
   # recover every room, independent of the optimistic LP solution.
   w=W[N-1]/max(float(W[N-1].sum()),1.e-12)
   over=np.maximum(0.,y-hi+np.minimum(sig,.12))
   f2=f.copy();Sx=min(285.,rmax*float(area@y)+(1-rmax)*out);rec=(f2+g*armax*Sx)/(1+g*armax)
   if float(w@over)>float(cfg.get('r4_open_risk_budget',.04)) or np.max(over)>float(cfg.get('r4_open_soft_K',.65)) or np.any(rec>hi+.06):C['r4_open_risk_veto']+=1;return base
  elif np.any(y>hi+.05):C['r4_open_native_veto']+=1;return base
  d[u['run']]=0;c[u['pressure']]=-1.;c[u['supply']]=1.;c[u['recirc']]=1.
  for z0 in u['zones']:c[z0['damper']]=-1.
  C['r4_open_off']+=1;C['r4_open_saving']+=saving;return np.zeros(n),np.zeros(n),np.zeros(n)
 row=_v82_quant_row(a,ar,s,rr,np.full(n,lo),np.full(n,-1.e6),float(area@current),out,lim,cap,'r4_open',requested_pressure=pp)
 if row is None:return base
 ss,rr,pn,dd,aa,vv,ll=row;Sx=min(ss,rr*float(area@cur)+(1-rr)*out);qn,Tn=q_from_flow(Z[0],B,aa,Sx)
 nat=(F+g*aa*min(ss,rr*float(area@current)+(1-rr)*out))/(1+g*aa)
 if np.any(nat<lo+.01) or np.max(np.abs(qn-opt['q'][0]))>1.e-4 or np.any(Tn>UA[0]+1.e-5):return base
 if N<=1:
  old=(F+g*a0*min(s0,r0*float(area@current)+(1-r0)*out))/(1+g*a0)
  if np.any(nat>np.maximum(hi+(float(cfg.get('r4_open_soft_K',.35))if soft else .03),old)):return base
  if soft:
   w=W[N-1]/max(float(W[N-1].sum()),1.e-12);ov=np.maximum(0.,nat-hi+np.minimum(sig,.12));baseov=np.maximum(0.,old-hi+np.minimum(sig,.12))
   if float(w@(ov-baseov))>float(cfg.get('r4_open_risk_budget',.04)):return base
 if on0 and np.max(np.abs(aa-a0))<1.e-7 and abs(ss-s0)<1.e-7 and abs(rr-r0)<1.e-7 and abs(pn-p0)<1.e-7:return base
 d[u['run']]=1;c[u['supply']]=(ss-295.)/10.;c[u['pressure']]=np.clip(.2*pn*pn-1,-1,1);c[u['recirc']]=2*rr-1
 for z0,dd0 in zip(u['zones'],dd):c[z0['damper']]=2*dd0-1
 C['r4_open_on']+=1;C['r4_open_saving']+=saving
 return aa,aa*min(ss,rr*float(area@current)+(1-rr)*out),vv
class AdaptiveBuildingActor(AdaptiveBuildingActor):
 def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
  b=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
  if globals().get('V83_CONFIG',{}).get('r4_open',False):
   try:return _r4_open(self,unit,outside,current,demand,lower,low,high,continuous,discrete,b,flush_only)
   except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError,np.linalg.LinAlgError):V82_COUNTER['r4_open_error']+=1
  return b
