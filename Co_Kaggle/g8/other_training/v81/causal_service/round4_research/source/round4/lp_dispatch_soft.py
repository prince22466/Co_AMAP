"""Experimental receding-horizon room/AHU controller. Heat-service LP
separates room thermal needs from shared actuator choices, includes explicit
ON/OFF sequences and matched first-action-constrained continuation.
No external state, evaluator input, or scenario identifier.
"""
from round4.lp_thermal import native_model,rom_model,post_model,q_from_flow,solve as r4_solve
from round4.lp_soft import solve_soft

def _r4_dispatch(a,u,out,current,demand,lower,low,high,c,d,base,flush):
    cfg=globals().get('V83_CONFIG',{});sl=a.slices.get(id(u));C=V82_COUNTER
    if not cfg.get('r4_lp',False) or sl is None or flush or not a.ctx_now or a.ctx_eod_off or a.ctx_empty or a.holiday_mode or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False) or not a.mpc_enabled:return base
    if np.any(base[2]>1.e-8) or np.any(demand>1.e-8):return base
    if cfg.get('r4_phase') not in (None,'all',getattr(a,'_r3_phase',None)):return base
    lo,hi=a.baseline.comfort;g=np.asarray(a.response.gain[sl]);m=np.asarray(a.response.memory[sl]);F=low-g*lower;n=len(current)
    if n==0 or not np.isfinite(np.r_[current,F,g,m]).all() or np.any(g<=0.) or np.any(current<lo+.03) or np.any(F<lo+.03) or out<lo:return base
    vac=(low<lo-.5)&(high>hi+.5)
    if any(a._emergency_risk(current,F,~vac,lo,hi,True)):return base
    lim=a._running_limits();pmin=lim.min_peak if lim else 1.;dmin=lim.min_damper if lim else .10;rmax=min(.7,lim.max_recirc if lim else .7)
    cv=a.MAX_FLOW_M3_S
    if a.adaptive_hvac and a.hvac_id is not None:cv=a.hvac_id.get_ahu_max_flow(a._ahu_index(u),emergency=False)
    cap=cv*a.AIR_RHO_CP;area=a.areas[id(u)];fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP);r0=min(rmax,(1+float(c[u['recirc']]))*.5);s0=295+10*float(c[u['supply']]);on0=bool(d[u['run']]);p0=math.sqrt(max(0.,5*(1+float(c[u['pressure']]))))if on0 else pmin
    a0=np.asarray(base[0],float).copy();cur=np.asarray(current,float);supply0=min(s0,r0*float(area@cur)+(1-r0)*out)
    if on0 and (np.any(a0<=0) or not np.allclose(base[1],a0*supply0,rtol=2e-6,atol=2e-6)):return base
    if supply0>np.min(cur) and on0:return base
    if not on0 and np.any(a0>1.e-9):return base
    H=max(3,min(12,int(cfg.get('r4_horizon',6))));we,wg,occ,te,tg,ts=a._step_weights(H,a.ctx_now,a.ctx_soon);we=np.asarray(we[:H],float);active=np.asarray(occ[:H],bool)
    if not active[0] or not active.all():return base # separate final closing policy
    # 285 K at min legal pressure and max recirculation is already common;
    # attempt pulses only where spare room capacity and minimum flow overhead
    # make a real reduction plausible. Native always retained otherwise.
    gate=float(cfg.get('r4_floor_share',.04));floor_share=float(np.sum(a0[a0<=a.AIR*p0*dmin*1.0001])/max(a0.sum(),1.e-8))
    if on0 and (floor_share<gate or np.max(a0)>float(cfg.get('r4_max_damper',.8))*a.AIR*p0):return base
    C['r4_eligible']+=1
    p=np.asarray(getattr(a,'_v83_pocc',None),float);ps=p[sl]if p.shape==(a.total_zones,) and np.isfinite(p).all()else np.ones(n)
    sig=np.clip(a.response.sigma[sl],.003,.25);margin=np.maximum(.015,np.minimum(.10,sig*float(cfg.get('r4_sigma_mult',.6))))
    U=np.full(n,hi)-margin;L=np.full(n,lo)+.025
    # Existing vacancy is permitted only as much as the prior controller did;
    # any newly admitted risk must be independent of this optimizer.
    max_vac=float(cfg.get('r4_vac_K',.4));gap=np.asarray(getattr(a,'_r3_flow_gap',None),float);cc=np.asarray(getattr(a,'_r3_flow_count',None),float);hp=np.asarray(getattr(a,'_r3_heat_prob',None),float)
    strong=np.zeros(n,bool)
    if gap.shape==(a.total_zones,) and cc.shape==gap.shape and hp.shape==gap.shape and getattr(a,'_r3_phase',None)=='close':strong=(cc[sl]==0)&(gap[sl]>=8)&(hp[sl]<.4)&(ps<.15)
    U=np.where(vac,np.maximum(U,np.minimum(high,hi+max_vac)),U);U=np.where(strong,np.maximum(U,hi+max_vac),U)
    soft_enabled=cfg.get('r4_soft',False)
    if soft_enabled:
        relax=float(cfg.get('r4_soft_relax',.4));probcut=float(cfg.get('r4_soft_pcut',.4))
        U=np.maximum(U,hi+np.where(strong,max_vac,relax*np.clip(1-ps/max(.01,probcut),0.,1.)))
        # Every possible occupant gets nonzero normalized expected count.
        cf=np.asarray(getattr(a,'_v83_count_forecast',None),float);ff=np.asarray(getattr(a,'_v83_count_future',None),float);hs=np.asarray(getattr(a,'_v83_horizons',None))
        if cf.shape!=(a.total_zones,) or not np.isfinite(cf).all() or cf.sum()<=0:return base
        weights=[]
        for k in range(H):
            v=cf.copy()
            if ff.ndim==2 and ff.shape[1]==a.total_zones and np.isfinite(ff).all() and len(hs)==len(ff):
                j=int(np.clip(np.searchsorted(hs,k,side='right')-1,0,len(hs)-1));v=np.maximum(v,ff[j]) if k>0 else v
            v=np.maximum(v,0.)+float(cfg.get('r4_soft_floor',.06));weights.append(v[sl]/v.sum())
        W=np.stack(weights)*(.6/5.)*float(cfg.get('r4_soft_risk',1.));soft_hi=np.full((H,n),hi);soft_sigma=np.broadcast_to(np.minimum(.15,sig*float(cfg.get('r4_soft_sigma',.7))),(H,n)).copy()
    else:W=soft_hi=soft_sigma=None
    # Native first step must never be scored against harsher bounds than the
    # alternative. Both use the same free-response forecast.
    use_rom=cfg.get('r4_model','native')=='rom';z=getattr(a,'_r3_rom',None)
    extras={};B=np.diag(g)
    if use_rom:
        if z is None:return base
        ids=np.arange(a.total_zones)[sl];others=np.setdiff1d(np.arange(a.total_zones),ids);B=z['G'][np.ix_(ids,ids)];cur=z['cur'][sl]
        E=z['E1'][:,sl];slow=z['slowG'][:,ids][:,:,ids];cross=np.einsum('kij,kj->i',z['slowG'][:,ids][:,:,others],z['E1'][:,others])+z['G'][np.ix_(ids,others)]@z['q1'][others];H0=z['H2'][sl]+cross;drift=np.clip(z['drift'][sl],-.06,.06)
        trust=(z['nerr'][sl]>=int(cfg.get('r4_rom_n',8)))&(z['err'][sl]<z['native_err'][sl]*float(cfg.get('r4_trust',1.25)))
        if trust.mean()<float(cfg.get('r4_trust_share',.5)):return base
        if np.any(np.diag(B)<.03) or not np.isfinite(np.r_[cur,H0,B.ravel(),E.ravel(),drift]).all():return base
        Z,A=rom_model(cur,H0,drift,E,B,slow,z['alpha'],H)
        extras=dict(B=B,slow=slow,alpha=z['alpha'])
    else:
        Z,A=native_model(cur,F,g,m,H);extras=dict(g=g,m=m)
    q0,T0=q_from_flow(Z[0],B,a0,min(s0,r0*float(area@cur)+(1-r0)*out)) if on0 else (np.zeros(n),Z[0])
    if np.any(q0 < -1e-8) or np.any(np.abs(T0-current)>2.):return base
    naT=(F+g*a0*supply0)/(1+g*a0)if on0 else F
    if use_rom and np.max(np.abs(T0-naT))>float(cfg.get('r4_rom_native_max',.35)):return base
    # Tighten the envelope at later ticks; baseline first excursion is allowed
    # at slot zero so comparisons do not penalize the already committed state.
    UA=np.broadcast_to(U,(H,n)).copy();LA=np.broadcast_to(L,(H,n)).copy()
    UA[0]=np.maximum(UA[0],T0+1.e-6);LA[0]=np.minimum(LA[0],T0-1.e-6)
    if np.any(UA-LA<.05):return base
    # Fixed legal cooling modes. Warm SAT choices are useful at closing when
    # dampers hit their floors. Occupied core usually already saturates cold SAT.
    ttl=np.arange(H);pats=[np.ones(H,bool)]
    if cfg.get('r4_duty',True):
        pats.extend([ttl!=0,ttl!=1,ttl!=2])
        if cfg.get('r4_long_patterns',False):pats.extend([ttl%2==0,ttl%2==1,ttl%3!=1,ttl>=2])
    if not on0:pats.append(ttl>=1)
    pats=np.unique(np.stack(pats),axis=0);pats=[v for v in pats if v.any()]
    allon=np.ones(H,bool);satvals=[285.]
    if cfg.get('r4_joint_sat',True) and getattr(a,'_r3_phase','')=='close':satvals.extend([s0,289.,293.])
    satvals=np.unique(np.clip(satvals,285.,305.));rvals=[rmax]
    if cfg.get('r4_economizer',False) and out<float(area@cur)-1.:rvals.append(0.)
    def mode(pat,s,r,p,fix,terminal=None):
        S=np.full(H,s);R=np.full(H,r);P=np.full(H,p)
        if fix:
            if bool(pat[0])!=on0:return None
            S[0]=s0;R[0]=r0;P[0]=p0
        # This version handles dry chilled-air service only; do not model
        # unverified economizer clipping as if SAT could be imposed exactly.
        if np.any(pat & (S>=R*float(area@cur)+(1-R)*out-.1)):return None
        C['r4_lp_solves']+=1
        if soft_enabled:return solve_soft(Z,A,pat,S,R,P,area,out,cur,we,fan,a.COOL_COP,cap,a.AIR,dmin,UA,LA,first_q=q0 if fix else None,terminal_extra=terminal,soft_hi=soft_hi,soft_weight=W,soft_sigma=soft_sigma)
        return r4_solve(Z,A,pat,S,R,P,area,out,cur,we,fan,a.COOL_COP,cap,a.AIR,dmin,UA,LA,first_q=q0 if fix else None,terminal_extra=terminal)
    # Baseline first action gets the SAME future modes as alternatives. Native
    # reference first state is fixed, not re-evaluated with idealized flow.
    refs=[];candidates=[]
    for pat in pats:
        for s in satvals:
            for rr in rvals:
                z0=mode(pat,float(s),rr,pmin,True)
                if z0 is not None:refs.append(z0)
    if not refs:C['r4_no_reference']+=1;return base
    ref=min(refs,key=lambda v:v['cost']);refcost=float(ref['cost']);C['r4_ref_feasible']+=1
    # Match passive temperature at future horizons, relative to the strongest
    # baseline-constrained plan. This guards latent heat debt, not just T_end.
    offsets=cfg.get('r4_terminal_offsets',[1,3,12]);M=post_model(n,H,offsets,**extras)
    debt=float(cfg.get('r4_terminal_tol',.03));qref=ref['q'].ravel();extra=np.full(n,debt)
    if soft_enabled:
        extra+=float(cfg.get('r4_debt_relax',.15))*np.clip(1-ps/.4,0.,1.)
    term=(M,M@qref+np.tile(extra,len(offsets)))
    if cfg.get('r4_terminal',True):
        # Explicit end temperature equivalence plus recovery tail.
        term=(np.vstack([A[-n:],M]),np.r_[A[-n:]@qref+extra,M@qref+np.tile(extra,len(offsets))])
    else:term=None
    for pat in pats:
        for s in satvals:
            for rr in rvals:
                z1=mode(pat,float(s),rr,pmin,False,term)
                if z1 is not None:candidates.append(z1)
    if not candidates:C['r4_no_alt']+=1;return base
    C['r4_alt_feasible']+=1
    # Keep a plan's immediate coast if the promised interval arrives and
    # remains independently safe, unless a cheaper plan already exists.
    selected=sorted(candidates,key=lambda v:v['cost']);best=selected[0]
    gain_frac=float(cfg.get('r4_gain',.005));saving=refcost-float(best['cost'])
    if saving<=max(1.e-8,refcost*gain_frac):C['r4_no_gain']+=1;return base
    # Post-optimization physical guard and float32 actuator quantization.
    ar=best['air'][0];run=bool(best['pattern'][0]);s=float(best['sat'][0]);rr=float(best['recirc'][0]);pp=float(best['pressure'][0]);T=best['temperature'][0]
    nativeT=(F+g*ar*min(s,rr*float(area@current)+(1-rr)*out))/(1+g*ar) if run else F
    tol=float(cfg.get('r4_native_tol',.035));native_upper=np.where(strong,np.maximum(hi+max_vac,naT),np.maximum(hi+tol,naT))
    native_upper=np.where(vac,np.maximum(native_upper,np.minimum(high,hi+max_vac)),native_upper)
    if soft_enabled:native_upper=np.maximum(native_upper,hi+float(cfg.get('r4_soft_relax',.4))*np.clip(1-ps/max(.01,float(cfg.get('r4_soft_pcut',.4))),0.,1.))
    if np.any(nativeT>native_upper+1.e-7) or np.any(nativeT<np.minimum(lo,naT)-1.e-7):C['r4_native_guard']+=1;return base
    # Strictly no first-action overheating relative to possible occupancy,
    # unless the existing confidence-qualified wider target permits it.
    if not run:
        if not on0:return base
        d[u['run']]=0;c[u['pressure']]=-1.;c[u['supply']]=1.;c[u['recirc']]=1.
        for z0 in u['zones']:c[z0['damper']]=-1.
        C['r4_off_selected']+=1;C['r4_proxy_gain']+=saving
        return np.zeros(n),np.zeros(n),np.zeros(n)
    row=_v82_quant_row(a,ar,s,rr,low,lower,float(area@current),out,lim,cap,'r4_lp',requested_pressure=pp)
    if row is None:C['r4_quant_reject']+=1;return base
    ss,rr,pn,dd,aa,vv,ll=row;Sx=min(ss,rr*float(area@cur)+(1-rr)*out)
    qn,Tn=q_from_flow(Z[0],B,aa,Sx)
    if np.max(np.abs(qn-best['q'][0]))>1.e-4 or np.any(Tn>UA[0]+1.e-5) or np.any(Tn<LA[0]-1.e-5):C['r4_quant_reject']+=1;return base
    if np.max(np.abs(aa-a0))<1.e-7 and abs(ss-s0)<1.e-7 and abs(rr-r0)<1.e-7 and abs(pn-p0)<1.e-7 and on0:return base
    d[u['run']]=1;c[u['supply']]=(ss-295.)/10.;c[u['pressure']]=np.clip(.2*pn*pn-1,-1,1);c[u['recirc']]=2*rr-1
    for z0,dd0 in zip(u['zones'],dd):c[z0['damper']]=2*dd0-1
    C['r4_on_selected']+=1;C['r4_proxy_gain']+=saving
    if np.any(~best['pattern'][1:]):C['r4_precharge_selected']+=1
    return aa,aa*min(ss,rr*float(area@current)+(1-rr)*out),vv

class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
        b=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
        if globals().get('V83_CONFIG',{}).get('r4_lp',False):
            try:return _r4_dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,b,flush_only)
            except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,MemoryError,AssertionError,np.linalg.LinAlgError):V82_COUNTER['r4_error']+=1
        return b
