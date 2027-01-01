"""Soft-occupancy deadline corridor across both sides of first opening.
Native all-room recovery is a reference, not a requirement to treat all
rooms as occupied. Compare identical common optimized continuation for
native, sparse delay, weighted local reductions, and free LP candidates.
No hindsight room labels. Explicit recoverable risk and terminal debt.
"""
def _opening_corridor(a,u,out,x,demand,lower,low,high,c,d,base,flush):
    cfg=globals().get('OPENING_CORRIDOR_CONFIG',{});C=V82_COUNTER
    if not cfg or flush or a.holiday_mode or a.ctx_eod_off or a.ctx_empty or not (a.ctx_now or a.ctx_soon):return base
    h=float(a.ctx_hod);mor=float(a.baseline.morning)
    if not math.isfinite(h)or h<mor-1.0 or h>mor+float(cfg.get('hours_after',.75)):return base
    if cfg.get('pre_only',False) and a.ctx_now:return base
    if cfg.get('post_only',False) and not a.ctx_now:return base
    if a.ctx_now and a.ctx_people/a.total_zones>float(cfg.get('head_max',.65)):return base
    z=context(a,u,out,x,demand,lower,low,high,c,d,base,flush)
    if z is None:return base
    F,g,m,sig,p,air,ret,r0,s0,pk0,S0,T0=(z[k]for k in ('F','g','m','sig','p','air','ret','r0','s0','pk0','S0','T0'))
    lo,hi=a.baseline.comfort;n=len(x);sl=z['sl'];slot=round(h*12);deadline=round(mor*12)
    hist=getattr(a,'_v77_history',None)
    if hist is not None:
     for day in hist.days[int(not a.ctx_weekday)]:deadline=min(deadline,int(day['slot'])-1)
    N=0 if a.ctx_now else max(1,deadline-slot)
    H=min(18,max(4,N+int(cfg.get('tail',8))))
    Z,A=native_model(x,F,g,m,H)
    bias=getattr(hist,'forecast',None)
    if bias is not None and np.shape(bias)[1:]==(a.total_zones,):
     for k in range(1,min(H,len(bias))):Z[k]+=np.clip(bias[k,sl],0.,.5)*float(cfg.get('rebound',.35))
    if not np.isfinite(np.r_[Z.ravel(),A.ravel()]).all():return base
    q0=air*(T0-S0);pmin=z['pmin'];dmin=z['dmin'];rmax=z['rmax'];cap=z['cap'];area=a.areas[id(u)];fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP)
    # Forecast count weights only from user-visible history. When all
    # room estimates are diffuse, use a diffuse risk distribution rather
    # than inventing which room receives the first occupants.
    CF=np.asarray(getattr(a,'_v83_count_future',None),float);PF=np.asarray(getattr(a,'_v83_pocc_future',None),float);hs=np.asarray(getattr(a,'_v83_horizons',None))
    P=np.asarray(getattr(a,'_v83_pocc',None),float);M=np.asarray(getattr(a,'_v83_count_forecast',None),float)
    W=np.zeros((H,n));soft_hi=np.full((H,n),hi)
    sigma=np.broadcast_to(np.minimum(float(cfg.get('sigma_cap',.15)),sig),(H,n)).copy()*float(cfg.get('sigma_mult',1.))
    upper=np.broadcast_to(np.maximum(x,np.max(Z,axis=0))+.5,(H,n)).copy();lowerT=np.full((H,n),lo+.025)
    softK=float(cfg.get('soft_K',.4));risk_weight=float(cfg.get('risk_weight',1.))
    for k in range(max(0,N-1),H):
     mu=M.copy() if M.shape==(a.total_zones,) and np.isfinite(M).all()else np.ones(a.total_zones)
     prob=P.copy() if P.shape==(a.total_zones,) and np.isfinite(P).all()else np.ones(a.total_zones)*.3
     if CF.ndim==2 and CF.shape[1]==a.total_zones and np.isfinite(CF).all() and len(hs)==len(CF):
      jj=min(len(CF)-1,max(0,int(np.searchsorted(hs,k,side='right')-1)));mu=np.maximum(mu if a.ctx_now else 0.,CF[jj])
      if PF.shape==CF.shape and np.isfinite(PF).all():prob=np.maximum(prob,PF[jj])
     v=np.maximum(mu,prob)+float(cfg.get('count_floor',.06))
     W[k]=v[sl]/v.sum()*(.6/5)*risk_weight
     # High occupancy probability gets a narrower hard risk envelope.
     allowance=softK*np.clip(1.-prob[sl]*.85,.10,1.)
     upper[k]=hi+allowance
    upper[0]=np.maximum(upper[0],T0+1.e-7);lowerT[0]=np.minimum(lowerT[0],T0-1.e-7)
    slots=(slot+np.arange(1,H+1))%288;we,_=a._elec_gas_weights(slots//12,a.ctx_weekday)
    tt=np.arange(H)
    # Fixed shared modes. Native first command uses identical optimized
    # continuation menu, avoiding optimism from a stronger alternative tail.
    patterns=[np.ones(H,bool)]
    if not a.ctx_now:
     for k in range(1,min(N,4)+1):patterns.append(tt>=k)
     if N>2:patterns.append((tt==0)|(tt>=min(N-1,3)))
    elif cfg.get('post_off',False):patterns.append(tt>=1)
    pressures=sorted(set([pmin,min(1.6,max(pmin,1.3)),1.6]))if cfg.get('pressure',True)else [pmin]
    satoptions=sorted(set([285.,min(305.,max(285.,s0))]+([288.]if cfg.get('warm_sat',False)else [])))
    def solve(pat,pk,sat,first=None,fix_native=False,term=None):
      S=np.full(H,sat);R=np.full(H,rmax);P=np.full(H,pmin);P[:max(1,N)]=pk
      if fix_native:
       if not pat[0]:return None
       S[0]=s0;R[0]=r0;P[0]=pk0
      if np.any(pat & (S>=R*float(area@x)+(1-R)*out-.1)):return None
      C['opening_corridor_lp']+=1
      return solve_soft(Z,A,pat,S,R,P,area,out,x,we,fan,a.COOL_COP,cap,a.AIR,dmin,upper,lowerT,first_q=first,terminal_extra=term,soft_hi=soft_hi,soft_weight=W,soft_sigma=sigma)
    refs=[]
    for pat in patterns:
     for pp in pressures:
      for ss in satoptions:
       b=solve(pat,pp,ss,q0,True)
       if b is not None:refs.append(b)
    if not refs:C['opening_corridor_no_ref']+=1;return base
    ref=min(refs,key=lambda b:b['cost']);refcost=float(ref['cost']);C['opening_corridor_ref']+=1
    post=post_model(n,H,[1,3,12],g=g,m=m);qref=ref['q'].ravel();tol=float(cfg.get('debt_tol',.10))
    term=(np.vstack([A[-n:],post]),np.r_[A[-n:]@qref+tol,post@qref+tol])
    opts=[]
    for pat in patterns:
     for pp in pressures:
      for ss in satoptions:
       b=solve(pat,pp,ss,term=term)
       if b is not None:opts.append(b)
    # Add explicit native-room proportional reduction candidates. Common
    # tail reoptimizes rather than treating independent commands.
    if cfg.get('scale_menu',True):
     strength=np.clip((.7-p)/.7,0,1)
     for scale in (.45,.65,.82,.93):
      q=q0*(1.-(1.-scale)*strength)
      b=solve(patterns[0],pmin,s0,q,True,term)
      if b is not None:opts.append(b)
    if not opts:return base
    opt=min(opts,key=lambda b:b['cost']);saving=refcost-float(opt['cost'])
    if saving<=max(1.e-8,refcost*float(cfg.get('gain_frac',.003))):return base
    run=bool(opt['pattern'][0]);ar=opt['air'][0];s=float(opt['sat'][0]);rr=float(opt['recirc'][0]);pp=float(opt['pressure'][0])
    maxar=min(a.AIR*1.6,cap/n);cold=min(285.,rmax*ret+(1-rmax)*out)
    if not run:
     nat=F.copy();wa=nat.copy();ff=F+m*(wa-x)+np.minimum(sig,.12)
     for _ in range(max(1,N-1)):
      yy=(ff+g*maxar*cold)/(1+g*maxar);ff=ff+m*(yy-wa);wa=yy
     if N<=1:wa=nat
     # Risk budget across AHU rooms conditional on a sparse arrival.
     w=np.maximum(W[max(0,min(H-1,N-1))],1.e-8);w/=w.sum()
     over=np.maximum(0.,wa-hi)
     if np.max(over)>softK or w@over>float(cfg.get('risk_budget',.15)):return base
     back=(ff+g*maxar*cold)/(1+g*maxar)
     if np.any(back>hi+.08):return base
     C['opening_corridor_off']+=1;C['opening_corridor_gain']+=saving
     return emit(dict(off=True,air=np.zeros_like(air),S=0.),a,u,c,d,base)
    row=_v82_quant_row(a,ar,s,rr,np.full(n,lo),np.full(n,-1.e6),ret,out,z['lim'],cap,'opening_corridor',requested_pressure=pp)
    if row is None:return base
    ss,rr,pn,dd,aa,vv,_=row;su=min(ss,rr*ret+(1-rr)*out)
    qn,Tn=q_from_flow(Z[0],np.diag(g),aa,su);nat=(F+g*aa*su)/(1+g*aa)
    if np.max(abs(qn-opt['q'][0]))>1.e-4 or np.any(nat<lo+.01)or np.any(Tn>upper[0]+1.e-5):return base
    if a.ctx_now or N<=1:
     w=np.maximum(W[0],1.e-8);w/=w.sum();over=np.maximum(0.,nat-hi+np.minimum(sig,.10));old=np.maximum(0.,T0-hi+np.minimum(sig,.10))
     if np.max(over)>max(softK,np.max(old))+1.e-5 or float(w@(over-old))>float(cfg.get('risk_budget',.15)):return base
     ff=F+m*(nat-x)+np.minimum(sig,.10);back=(ff+g*maxar*cold)/(1+g*maxar)
     if np.any((nat>T0+.01)&(back>np.maximum(hi+.08,T0))):return base
    if np.max(abs(aa-air))<1.e-7 and abs(ss-s0)<1.e-7 and abs(rr-r0)<1.e-7 and abs(pn-pk0)<1.e-7:return base
    C['opening_corridor_on']+=1;C['opening_corridor_gain']+=saving
    return emit(dict(off=False,air=aa,S=su,sat=ss,recirc=rr,peak=pn,dampers=dd),a,u,c,d,base)

class AdaptiveBuildingActor(AdaptiveBuildingActor):
 def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
  res=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
  if globals().get('OPENING_CORRIDOR_CONFIG',{}):
   try:return _opening_corridor(self,unit,outside,current,demand,lower,low,high,continuous,discrete,res,flush_only)
   except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError,np.linalg.LinAlgError):V82_COUNTER['opening_corridor_error']+=1
  return res
