"""Joint building opening planner executed after native per-unit dispatch and
BEFORE pending-action/thermal/plant state commit. Optimizes all room flows
with shared wall coupling and independent AHU schedules.
"""
from round4.lp_thermal import native_model,rom_model,post_model,q_from_flow
from round4.lp_global_solver import solve_global

def _r4_global_open(a,baseline,outdoor,current,idle,low,high,air,intercept,valves,c,d):
 cfg=globals().get('V83_CONFIG',{});C=V82_COUNTER
 if not cfg.get('r4_global_open',False) or a.ctx_now or not a.ctx_soon or a.ctx_people!=0. or a.ctx_empty or a.holiday_mode or a.ctx_eod_off or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not a.mpc_enabled or np.any(valves>1.e-8):return air,intercept,valves
 lo,hi=baseline.comfort;n=len(current);units=baseline.ahus;G=len(units);g=a.response.gain;m=a.response.memory;F=np.array(idle,float);out=np.asarray(outdoor,float)
 if n==0 or G==0 or np.any(out<lo)or np.any(current<lo+.03)or np.any(F<lo+.03)or not np.isfinite(np.r_[current,F,g,m,out]).all():return air,intercept,valves
 if any(a._emergency_risk(current,F,np.ones(n,bool),lo,hi,False)):return air,intercept,valves
 slot=int(round(a.ctx_hod*12));deadline=int(round(baseline.morning*12));hist=getattr(a,'_v77_history',None)
 if hist is not None:
  for day in hist.days[int(not a.ctx_weekday)]:deadline=min(deadline,int(day['slot'])-1)
 N=deadline-slot
 if not 1<=N<=12:return air,intercept,valves
 if cfg.get('r4_global_history',False) and (hist is None or not len(hist.days[int(not a.ctx_weekday)])):return air,intercept,valves
 H=N+int(cfg.get('r4_global_tail',4));H=min(16,H);cur=np.asarray(current,float);B=np.diag(g);sig=np.clip(a.response.sigma,.003,.25)
 model=cfg.get('r4_global_model','rom');z=getattr(a,'_r3_rom',None)
 if model=='rom':
  if z is None:return air,intercept,valves
  cur=z['cur'];B=z['G'];E=z['E1'];slow=z['slowG'];drift=np.clip(z['drift'],-.06,.06)
  trust=(z['nerr']>=int(cfg.get('r4_global_min_n',8)))&(z['err']<z['native_err']*float(cfg.get('r4_global_trust',1.25)))
  if trust.mean()<float(cfg.get('r4_global_share',.4)):return air,intercept,valves
  Z,A=rom_model(cur,z['H2'],drift,E,B,slow,z['alpha'],H);extras=dict(B=B,slow=slow,alpha=z['alpha']);margin=np.maximum(float(cfg.get('r4_global_margin',.04)),np.minimum(.30,z['err']*1.5))
 else:
  Z,A=native_model(cur,F,g,m,H);extras=dict(g=g,m=m);margin=np.maximum(float(cfg.get('r4_global_margin',.06)),np.minimum(.25,sig))
 if not np.isfinite(np.r_[Z.ravel(),A.ravel()]).all():return air,intercept,valves
 C['r4_global_calls']+=1
 group=np.empty(n,int);areas=[];pmin=[];dmin=[];rmax=[];caps=[];on0=[];s0=[];r0=[];p0=[];sup0=[]
 for j,u in enumerate(units):
  sl=a.slices.get(id(u));lim=a._running_limits();group[sl]=j;areas.append(a.areas[id(u)]);pmin.append(lim.min_peak if lim else 1.);dmin.append(lim.min_damper if lim else .10);rmax.append(min(.7,lim.max_recirc if lim else .7));cv=a.MAX_FLOW_M3_S
  if a.adaptive_hvac and a.hvac_id is not None:cv=a.hvac_id.get_ahu_max_flow(j,emergency=False)
  caps.append(cv*a.AIR_RHO_CP);on0.append(bool(d[u['run']]));s0.append(295+10*float(c[u['supply']]));r0.append(min(rmax[-1],(1+float(c[u['recirc']]))*.5));p0.append(math.sqrt(max(0.,5*(1+float(c[u['pressure']]))))if on0[-1]else pmin[-1]);sup0.append(min(s0[-1],r0[-1]*float(areas[-1]@cur[sl])+(1-r0[-1])*out[j]))
 pmin=np.asarray(pmin);dmin=np.asarray(dmin);rmax=np.asarray(rmax);caps=np.asarray(caps);on0=np.asarray(on0);s0=np.asarray(s0);r0=np.asarray(r0);p0=np.asarray(p0);sup0=np.asarray(sup0)
 if not np.allclose(intercept,air*np.asarray([min(s0[j],r0[j]*float(areas[j]@current[group==j])+(1-r0[j])*out[j])for j in range(G)])[group],rtol=2e-6,atol=2e-6):return air,intercept,valves
 # q_from_flow handles vector supply; exact joint response including coupling.
 q0,T0=q_from_flow(Z[0],B,air,sup0[group]);UA=np.broadcast_to(np.maximum(cur,np.max(Z,axis=0))+.5,(H,n)).copy();LA=np.full((H,n),lo+.025);UA[N-1:]=hi-margin
 soft=cfg.get('r4_global_soft',False);W=None;soft_hi=None;soft_sigma=None
 if soft:
  UA[N-1:]=np.maximum(UA[N-1:],hi+float(cfg.get('r4_global_soft_K',.3)));soft_hi=np.full((H,n),hi);soft_sigma=np.broadcast_to(np.minimum(.15,sig),(H,n)).copy();W=np.zeros((H,n));pf=np.asarray(getattr(a,'_v83_count_future',None),float);hs=np.asarray(getattr(a,'_v83_horizons',None))
  for k in range(N-1,H):
   v=np.ones(n)
   if pf.ndim==2 and pf.shape[1]==n and np.isfinite(pf).all() and len(hs)==len(pf):v=np.maximum(pf[min(len(hs)-1,int(np.searchsorted(hs,k,side='right')-1))],0.)+float(cfg.get('r4_global_floor',.15))
   W[k]=v/v.sum()*(.6/5)*float(cfg.get('r4_global_risk',1.))
 UA[0]=np.maximum(UA[0],T0+1.e-7);LA[0]=np.minimum(LA[0],T0-1.e-7)
 slots=(slot+np.arange(1,H+1))%288;we,_=a._elec_gas_weights(slots//12,a.ctx_weekday);fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP)
 # Coordinate-search over group mode schedules, with joint flows re-solved
 # against full building thermal coupling every time. Fixed and free first
 # action have the same menu and are cross-evaluated to reduce search bias.
 tt=np.arange(H);S=np.full((H,G),285.);R=np.broadcast_to(rmax,(H,G)).copy();baseP=np.broadcast_to(pmin,(H,G)).copy();options=[]
 for j in range(G):
  pairs=[]
  for delay in range(N):
   for pp in sorted(set([pmin[j],min(1.6,max(pmin[j],1.3)),1.6])):pairs.append((tt>=delay,pp))
  options.append(pairs)
 cache={}
 def solve_modes(modes,fix,term=None):
  key=(tuple(modes),bool(fix),term is not None)
  if key in cache:return cache[key]
  pat=np.column_stack([options[j][i][0]for j,i in enumerate(modes)]);P=baseP.copy()
  for j,i in enumerate(modes):P[:N,j]=options[j][i][1]
  SS=S.copy();RR=R.copy()
  if fix:pat[0]=on0;P[0]=p0;SS[0]=s0;RR[0]=r0
  if np.any(pat & (SS>=RR*np.asarray([cur[group==j]@areas[j]for j in range(G)])+(1-RR)*out-.1)):return None
  C['r4_global_lp']+=1
  v=solve_global(Z,A,pat,SS,RR,P,group,areas,out,cur,we,fan,a.COOL_COP,a.AIR,dmin,caps,UA,LA,first_q=q0 if fix else None,term=term,soft_hi=soft_hi,soft_weight=W,soft_sigma=soft_sigma)
  if v is not None:v['modes']=modes
  cache[key]=v;return v
 def optimize(fix,starting,term=None):
  best=None
  for sm in starting:
   v=solve_modes(sm,fix,term)
   if v is not None and (best is None or v['cost']<best['cost']):best=v
  if best is None:return None
  modes=list(best['modes'])
  for _ in range(int(cfg.get('r4_global_sweeps',1))):
   for j in range(G):
    zbest=best
    for k in range(len(options[j])):
     cand=list(modes);cand[j]=k;v=solve_modes(cand,fix,term)
     if v is not None and v['cost']<zbest['cost']-1.e-9:zbest=v
    best=zbest;modes=list(best['modes'])
  return best
 seeds=[tuple(0 for _ in units),tuple(2 for _ in units),tuple(len(options[j])-1 for j in range(G))]
 ref=optimize(True,seeds)
 if ref is None:C['r4_global_no_ref']+=1;return air,intercept,valves
 C['r4_global_ref']+=1;M=post_model(n,H,[1,3,12],**extras);rref=ref['q'].ravel();tol=float(cfg.get('r4_global_debt_tol',.05));term=(np.vstack([A[-n:],M]),np.r_[A[-n:]@rref+tol,M@rref+tol])
 opt=optimize(False,seeds+[tuple(ref['modes'])],term)
 if opt is None:return air,intercept,valves
 # Improve baseline constrained plan using candidate mode schedule too.
 other=solve_modes(tuple(opt['modes']),True,None);refcost=min(ref['cost'],other['cost']if other is not None else np.inf);saving=refcost-opt['cost']
 if saving<=max(1.e-8,float(cfg.get('r4_global_gain',.005))*refcost):return air,intercept,valves
 # All commands atomic: quantize each unit, then reject any joint model or
 # independent native safety violation. No water valve or plant alteration.
 newair=np.zeros(n);newint=np.zeros(n);cc=c.copy();dd=d.copy();Sfirst=np.zeros(n)
 for j,u in enumerate(units):
  sl=a.slices[id(u)];run=bool(opt['patterns'][0,j]);s=float(opt['sat'][0,j]);rr=float(opt['recirc'][0,j]);pp=float(opt['pressure'][0,j]);ar=opt['flow'][0,sl]
  if not run:
   if on0[j] and N<=1:return air,intercept,valves
   dd[u['run']]=0;cc[u['pressure']]=-1.;cc[u['supply']]=1.;cc[u['recirc']]=1.
   for zz in u['zones']:cc[zz['damper']]=-1.
   continue
  lim=a._running_limits();row=_v82_quant_row(a,ar,s,rr,np.full(len(ar),lo),np.full(len(ar),-1.e6),float(areas[j]@current[sl]),out[j],lim,caps[j],'r4_global',requested_pressure=pp)
  if row is None:return air,intercept,valves
  ss,rr,pn,dam,aa,vv,ll=row;dd[u['run']]=1;cc[u['supply']]=(ss-295.)/10.;cc[u['pressure']]=np.clip(.2*pn*pn-1,-1,1);cc[u['recirc']]=2*rr-1
  for zz,dv in zip(u['zones'],dam):cc[zz['damper']]=2*dv-1
  Sfirst[sl]=min(ss,rr*float(areas[j]@cur[sl])+(1-rr)*out[j]);newair[sl]=aa;newint[sl]=aa*min(ss,rr*float(areas[j]@current[sl])+(1-rr)*out[j])
 qn,Tn=q_from_flow(Z[0],B,newair,Sfirst);nat=(F+g*newint)/(1+g*newair);oldnat=(F+g*intercept)/(1+g*air)
 if np.max(np.abs(qn-opt['q'][0]))>1.e-4 or np.any(Tn>UA[0]+1.e-5) or np.any(nat<lo+.01):return air,intercept,valves
 if N<=1 and np.any(nat>np.maximum(hi+(float(cfg.get('r4_global_soft_K',.3))if soft else .03),oldnat)):return air,intercept,valves
 # Independent native reachability if any originally running AHU is deferred.
 for j,u in enumerate(units):
  if not on0[j] or dd[u['run']]:continue
  sl=a.slices[id(u)];f=F[sl].copy();y=current[sl].copy();gg=g[sl];mm=m[sl];armax=np.full(len(y),min(a.AIR*1.6,caps[j]/len(y)))
  for k in range(N):
   aa=np.zeros(len(y))if k==0 else armax;Sx=min(285.,rmax[j]*float(areas[j]@y)+(1-rmax[j])*out[j]);T=(f+gg*aa*Sx)/(1+gg*aa);f=f+mm*(T-y);y=T
  if np.any(y>hi+.05):return air,intercept,valves
 if np.array_equal(cc,c)and np.array_equal(dd,d):return air,intercept,valves
 c[:]=cc;d[:]=dd;C['r4_global_selected']+=1;C['r4_global_saving']+=saving;C['r4_global_off']+=int(np.sum(on0&~opt['patterns'][0]));C['r4_global_on']+=int(np.sum(~on0&opt['patterns'][0]));return newair,newint,np.zeros_like(valves)
