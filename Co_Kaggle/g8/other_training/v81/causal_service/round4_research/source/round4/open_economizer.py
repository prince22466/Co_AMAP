"""Opening stage optimization: OFF, outside-air-only flush, then chilled
service, with per-room heat service optimized at every step. Uses observed
outside temperature and current modeled thermal state. Never changes
running ventilation constraints, heating, or emergency paths.
"""
from round4.lp_thermal_econ import native_model,rom_model,post_model,q_from_flow,solve as r4_econ_solve

def _r4_free_open(a,u,out,current,F,air,intercept,valves,c,d,sl):
 cfg=globals().get('V83_CONFIG',{});C=V82_COUNTER
 if not cfg.get('r4_free_open',False) or sl is None or a.ctx_now or not a.ctx_soon or a.ctx_people!=0. or a.ctx_empty or a.holiday_mode or a.ctx_eod_off or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not a.mpc_enabled or np.any(valves>1.e-8):return air,intercept,valves
 lo,hi=a.baseline.comfort;g=a.response.gain[sl];m=a.response.memory[sl];n=len(current)
 if n==0 or out<lo+.03 or np.any(current<lo+.03) or np.any(F<lo+.03)or any(a._emergency_risk(current,F,np.ones(n,bool),lo,hi,False)):return air,intercept,valves
 # A meaningful free-air thermal gradient must exist for all rooms. Avoid
 # inadvertently heating a cooler room, and use current outside reading.
 if out>float(np.min(current))-float(cfg.get('r4_free_gradient',.5)):return air,intercept,valves
 slot=int(round(a.ctx_hod*12));deadline=int(round(a.baseline.morning*12));hist=getattr(a,'_v77_history',None)
 if hist is not None:
  for day in hist.days[int(not a.ctx_weekday)]:deadline=min(deadline,int(day['slot'])-1)
 N=deadline-slot
 if not 2<=N<=12:return air,intercept,valves
 H=N+int(cfg.get('r4_free_tail',5));H=min(18,H);cur=np.asarray(current,float);B=np.diag(g);sig=np.clip(a.response.sigma[sl],.003,.25)
 model=cfg.get('r4_free_model','native');z=getattr(a,'_r3_rom',None)
 if model=='rom':
  if z is None:return air,intercept,valves
  ids=np.arange(a.total_zones)[sl];others=np.setdiff1d(np.arange(a.total_zones),ids);B=z['G'][np.ix_(ids,ids)];cur=z['cur'][sl];E=z['E1'][:,sl];slow=z['slowG'][:,ids][:,:,ids];cross=np.einsum('kij,kj->i',z['slowG'][:,ids][:,:,others],z['E1'][:,others])+z['G'][np.ix_(ids,others)]@z['q1'][others];H0=z['H2'][sl]+cross;drift=np.clip(z['drift'][sl],-.06,.06)
  trust=(z['nerr'][sl]>=8)&(z['err'][sl]<z['native_err'][sl]*1.3)
  if trust.mean()<.4:return air,intercept,valves
  Z,A=rom_model(cur,H0,drift,E,B,slow,z['alpha'],H);extras=dict(B=B,slow=slow,alpha=z['alpha']);margin=np.maximum(.04,np.minimum(.3,z['err'][sl]*1.5))
 else:Z,A=native_model(cur,F,g,m,H);extras=dict(g=g,m=m);margin=np.maximum(.04,np.minimum(.25,sig))
 if not np.isfinite(np.r_[Z.ravel(),A.ravel()]).all():return air,intercept,valves
 C['r4_free_calls']+=1
 lim=a._running_limits();pmin=lim.min_peak if lim else 1.;dmin=lim.min_damper if lim else .10;rmax=min(.7,lim.max_recirc if lim else .7)
 cv=a.MAX_FLOW_M3_S
 if a.adaptive_hvac and a.hvac_id is not None:cv=a.hvac_id.get_ahu_max_flow(a._ahu_index(u),emergency=False)
 cap=cv*a.AIR_RHO_CP;area=a.areas[id(u)];fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP);r0=min(rmax,(1+float(c[u['recirc']]))*.5);s0=295+10*float(c[u['supply']]);on0=bool(d[u['run']]);p0=math.sqrt(max(0.,5*(1+float(c[u['pressure']]))))if on0 else pmin;ar0=air.copy();S0=min(s0,r0*float(area@cur)+(1-r0)*out)
 if on0 and not np.allclose(intercept,air*min(s0,r0*float(area@current)+(1-r0)*out),rtol=2e-6,atol=2e-6):return air,intercept,valves
 q0,T0=q_from_flow(Z[0],B,ar0,S0)if on0 else (np.zeros(n),Z[0]);UA=np.broadcast_to(np.maximum(cur,np.max(Z,axis=0))+.5,(H,n)).copy();LA=np.full((H,n),lo+.025);UA[N-1:]=hi-margin;UA[0]=np.maximum(UA[0],T0+1.e-6);LA[0]=np.minimum(LA[0],T0-1.e-6)
 slots=(slot+np.arange(1,H+1))%288;we,_=a._elec_gas_weights(slots//12,a.ctx_weekday)
 tt=np.arange(H);modes=[]
 # Modes: OFF prefix, zero-chiller outdoor-air flush, then mechanical cooling.
 # Also consider usual no-flush mechanical delayed starts.
 for delay in range(N):
  modes.append((delay,delay))
  for end in range(delay+1,N):
   # Avoid spending a prolonged sequence of fan electricity for too little
   # delta-T. Exact post-LP airflow and thermal constraints remain checked.
   modes.append((delay,end))
 pvals=[pmin,1.3,1.6]if cfg.get('r4_free_pressure',True)else [pmin]
 cache={}
 def solve_mode(delay,end,pp,fix,term=None):
  key=(delay,end,pp,fix,term is not None)
  if key in cache:return cache[key]
  pat=tt>=delay;free=(tt>=delay)&(tt<end);S=np.where(free,out,285.);R=np.where(free,0.,rmax);P=np.full(H,pmin);P[:N]=max(pmin,pp);U=UA.copy();L=LA.copy()
  if fix:
   pat[0]=on0;S[0]=S0;R[0]=r0;P[0]=p0;free[0]=on0 and S0>=out-.15 and r0<.05
  # Temporarily warmed fresh-air supply cannot forcibly heat a closed room.
  # The LP uses exact T(q) and nonnegative service; use a tighter lower
  # envelope during economizer slots. Capacity estimated near free trajectory
  # then independently validated after the solve.
  if np.any(free):L[free]=np.maximum(L[free],out+.03)
  if fix:L[0]=np.minimum(L[0],T0-1.e-7)
  if np.any(U-L<.01):return None
  capacity_reference=L.copy();capacity_reference[free]=np.maximum(L[free],np.minimum(U[free],Z[free])-.2)
  C['r4_free_lp']+=1
  v=r4_econ_solve(Z,A,pat,S,R,P,area,out,cur,we,fan,a.COOL_COP,cap,a.AIR,dmin,U,L,first_q=q0 if fix else None,terminal_extra=term,capacity_reference=capacity_reference)
  if v is not None:v['freepat']=free.copy();v['mode']=(delay,end,pp)
  cache[key]=v;return v
 refs=[];candidates=[]
 for delay,end in modes:
  for pp in pvals:
   v=solve_mode(delay,end,pp,True)
   if v is not None:refs.append(v)
 if not refs:C['r4_free_no_ref']+=1;return air,intercept,valves
 ref=min(refs,key=lambda v:v['cost']);refcost=float(ref['cost']);C['r4_free_ref']+=1
 M=post_model(n,H,[1,3,12],**extras);rref=ref['q'].ravel();tol=.05;term=(np.vstack([A[-n:],M]),np.r_[A[-n:]@rref+tol,M@rref+tol])
 for delay,end in modes:
  for pp in pvals:
   v=solve_mode(delay,end,pp,False,term)
   if v is not None:candidates.append(v)
 if not candidates:return air,intercept,valves
 opt=min(candidates,key=lambda v:v['cost']);saving=refcost-float(opt['cost'])
 if saving<=max(1.e-8,refcost*float(cfg.get('r4_free_gain',.005))):return air,intercept,valves
 on=bool(opt['pattern'][0]);rr=float(opt['recirc'][0]);s=float(opt['sat'][0]);pp=float(opt['pressure'][0]);ar=opt['air'][0]
 if not on:
  if not on0:return air,intercept,valves
  f=F.copy();y=current.copy();armax=np.full(n,min(a.AIR*1.6,cap/n))
  for k in range(N):
   aa=np.zeros(n)if k==0 else armax;Sx=min(285.,rmax*float(area@y)+(1-rmax)*out);Tn=(f+g*aa*Sx)/(1+g*aa);f=f+m*(Tn-y);y=Tn
  if np.any(y>hi+.05):return air,intercept,valves
  d[u['run']]=0;c[u['pressure']]=-1.;c[u['supply']]=1.;c[u['recirc']]=1.
  for zz in u['zones']:c[zz['damper']]=-1.
  C['r4_free_off']+=1;C['r4_free_saving']+=saving;return np.zeros(n),np.zeros(n),np.zeros(n)
 # If actual planned mode is outside-air-only, command a SAT above outside
 # to guarantee no chiller in the modeled condition. Still quantize legally.
 s_cmd=305. if opt['freepat'][0]else s
 row=_v82_quant_row(a,ar,s_cmd,rr,np.full(n,lo),np.full(n,-1.e6),float(area@current),out,lim,cap,'r4_free',requested_pressure=pp)
 if row is None:return air,intercept,valves
 ss,rr,pn,dd,aa,vv,ll=row;Sx=min(ss,rr*float(area@cur)+(1-rr)*out);qn,Tn=q_from_flow(Z[0],B,aa,Sx);nat=(F+g*aa*min(ss,rr*float(area@current)+(1-rr)*out))/(1+g*aa)
 if np.any(nat<lo+.01)or np.max(np.abs(qn-opt['q'][0]))>1.e-4 or np.any(Tn>UA[0]+1.e-5):return air,intercept,valves
 if on0 and np.max(np.abs(aa-ar0))<1.e-7 and abs(ss-s0)<1.e-7 and abs(rr-r0)<1.e-7 and abs(pn-p0)<1.e-7:return air,intercept,valves
 d[u['run']]=1;c[u['supply']]=(ss-295.)/10.;c[u['pressure']]=np.clip(.2*pn*pn-1,-1,1);c[u['recirc']]=2*rr-1
 for zz,dv in zip(u['zones'],dd):c[zz['damper']]=2*dv-1
 C['r4_free_on']+=1;C['r4_free_flush']+=int(opt['freepat'][0]);C['r4_free_saving']+=saving
 return aa,aa*min(ss,rr*float(area@current)+(1-rr)*out),vv

def _r4_free_building(a,baseline,outdoor,current,idle,air,intercept,valves,c,d):
 for u,out in zip(baseline.ahus,outdoor):
  sl=a.slices.get(id(u))
  if sl is None:continue
  aa,ii,vv=_r4_free_open(a,u,out,current[sl],idle[sl],air[sl],intercept[sl],valves[sl],c,d,sl);air[sl]=aa;intercept[sl]=ii;valves[sl]=vv
 return air,intercept,valves
