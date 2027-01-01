"""Causal hierarchy for selective room service. No evaluator state."""
def _a4_fast_enabled():
    return A4_MODE in ('fast','fast_immediate','fast_soft','all')
A4_SOFT_OVERRIDE=None
A4_WEIGHT_OVERRIDE=None
A4_SOFT_STRENGTH=1.
def _a4_soft_enabled():
    if A4_SOFT_OVERRIDE is not None:return A4_SOFT_OVERRIDE
    return A4_MODE in ('soft','soft_cautious','fast_soft','soft_weighted','all','soft_broad','bands_release','primary_release','soft_tail','soft_tail_mild','soft_marginal','soft_marginal_tail','native_soft','native_soft_tail','native_soft_close','native_soft_recovery')
def _a4_weight_enabled():
    if A4_WEIGHT_OVERRIDE is not None:return A4_WEIGHT_OVERRIDE
    return A4_MODE in ('weighted','weighted_full','weighted_floor','soft_weighted','all','bands_weighted','weighted_primary','primary_mild','primary_strong','primary_release','primary_bands','weighted_exact','soft_menu_weighted','soft_menu_mild','soft_menu_tail_weighted','primary_future','primary_future_mild','primary_future_terminal','soft_menu_multi_tail_weighted','soft_menu_marginal_tail_weighted','exact_expected','exact_expected_future','exact_expected_blend','exact_expected_close','exact_expected_terminal','primary_no_decline','primary_rise','primary_mild_no_decline','exact_expected_no_decline','exact_expected_rise','primary_future_no_decline')
def _a4_allowance(a,sl,prob,confirmed):
    p=np.asarray(prob,float)
    if not np.isfinite(p).all():return np.zeros_like(p)
    pf=np.asarray(getattr(a,'_v83_pocc_future',None),float)
    hs=np.asarray(getattr(a,'_v83_horizons',None))
    if pf.ndim==2 and pf.shape[1]==a.total_zones and hs.shape==(len(pf),) and np.isfinite(pf).all() and np.any(hs<=4):
        p=np.maximum(p,pf[hs<=4,sl].max(axis=0))
    p=np.clip(p,0.,1.)
    # Smooth likelihood, not a threshold. Lower support -> stronger shrinkage.
    power=3. if A4_MODE in ('soft_cautious','soft_menu_cautious') else 1. if A4_MODE=='soft_broad' else 2.
    if 'tail' in A4_MODE:
        # Continuous risk-budget taper. A high-risk posterior does not get
        # substantial permission merely because P<1. Use the existing
        # phase-dependent prior threshold as the centre; estimator noise
        # reduces willingness to release, never room identity or test time.
        cfg=globals().get('V83_CONFIG',{})
        tau=float(cfg.get('pocc_max',.08))
        sigma=np.asarray(getattr(getattr(a,'response',None),'sigma',None),float)
        if sigma.shape==(a.total_zones,) and np.isfinite(sigma).all():
            tau=tau/(1.+np.clip(sigma[sl],0.,.25)*4.)
        if A4_MODE=='soft_tail_mild':tau=tau*.60
        v=(1-p)/(1.+(p/np.maximum(.015,tau))**3)
    else:v=(1-p)**power
    floor=.12 if A4_MODE in ('soft_cautious','soft_menu_cautious') else .50 if A4_MODE=='soft_broad' else .25
    return A4_SOFT_STRENGTH*v*np.where(confirmed,1.,floor+(1-floor)*(1-p)**4)
def _a4_phase_gate(a):
    if A4_MODE.endswith('_no_decline'):return bool(getattr(a,'_a4_gate_nondec',False))
    if A4_MODE.endswith('_rise'):return bool(getattr(a,'_a4_gate_rise',False))
    return True

def _a4_update_gate(a,now,people):
    a._a4_gate_nondec=False;a._a4_gate_rise=False
    hod=getattr(a,'ctx_hod',math.nan)
    key=round(hod*12)%288 if np.isfinite(hod) else None
    h=getattr(a,'_a4_head_history',[])
    prev=getattr(a,'_a4_head_key',None)
    if key is None or prev is None or (key-prev)%288!=1 or not np.isfinite(people) or people<0:
        h=[]
    a._a4_head_key=key
    if key is None or not np.isfinite(people) or people<0:
        a._a4_head_history=[];return
    h=(h+[float(people)])[-7:];a._a4_head_history=h
    if len(h)<4 or not now or people<=0:return
    # Public count only; compare latest count with the recent 30-minute
    # window. The existing causal phase filter guards a closing plateau.
    trend=float(people-h[0])
    close=getattr(a,'_r3_phase',None)=='close'
    a._a4_gate_nondec=(trend>=0. and not close)
    a._a4_gate_rise=(trend>0. and not close)
    C=V82_COUNTER
    C['a4_gate_nondec_frames']+=int(a._a4_gate_nondec)
    C['a4_gate_rise_frames']+=int(a._a4_gate_rise)
    C['a4_gate_decline_frames']+=int(not a._a4_gate_nondec)

def _a4_score_weights(a,sl,n_occ,n_z,family='primary'):
    if not _a4_weight_enabled() or not _a4_phase_gate(a) or not a.ctx_now or a.ctx_empty or a.holiday_mode or a.ctx_eod_off or not np.isfinite(a.ctx_people) or a.ctx_people<=0:return None
    if getattr(a,'_v73_planner_blocked',False) or getattr(a,'_dayrx_failed',False):return None
    m=np.asarray(getattr(a,'_v83_count_forecast',None),float)
    if m.shape!=(a.total_zones,) or not np.isfinite(m).all() or m.sum()<=0 or np.any(m<0):return None
    exact=A4_MODE.startswith('exact_expected')
    if A4_MODE=='exact_expected_close' and getattr(a,'_r3_phase',None)!='close':return None
    frac=1. if A4_MODE in ('weighted_full','primary_strong','weighted_exact') else .25 if A4_MODE in ('weighted_floor','primary_mild','soft_menu_mild','primary_future_mild','primary_mild_no_decline') else .5
    scale=np.clip(m[sl]*n_occ/m.sum(),.10 if A4_MODE=='weighted_exact' else .25,5. if A4_MODE=='weighted_exact' else 3.)
    V82_COUNTER['a4_weight_rollouts']+=1
    V82_COUNTER['a4_weight_'+family]+=1
    native=(1-frac)+frac*scale
    if exact:
        # Expected *people* share, normalized over the building; 5% uniform
        # mass preserves a risk floor when a low-count forecast is wrong.
        native=n_occ*(.95*m[sl]/m.sum()+.05/a.total_zones)
    if A4_MODE not in ('primary_future','primary_future_mild','primary_future_terminal','exact_expected_future','exact_expected_terminal','primary_future_no_decline'):return native
    future=np.asarray(getattr(a,'_v83_count_future',None),float)
    hs=np.asarray(getattr(a,'_v83_horizons',None),float)
    if future.ndim!=2 or future.shape[1]!=a.total_zones or hs.shape!=(len(future),) or not np.isfinite(np.r_[future.ravel(),hs]).all() or np.any(future<0):return native
    q=np.flatnonzero(hs>0);q=q[np.argsort(hs[q])]
    if not len(q):return native
    knots=np.r_[0.,hs[q]];counts=np.vstack([m,future[q]])
    horizon=max(1,int(a.horizon))
    result=np.empty((horizon,n_z));result[0]=native
    for h in range(1,horizon):
        j=min(len(knots)-1,max(1,int(np.searchsorted(knots,h))))
        w=float(np.clip((h-knots[j-1])/max(1.,knots[j]-knots[j-1]),0.,1.))
        x=(1-w)*counts[j-1]+w*counts[j]
        if x.sum()<=0:result[h]=native
        elif exact:result[h]=n_occ*(.95*x[sl]/x.sum()+.05/a.total_zones)
        else:result[h]=(1-frac)+frac*np.clip(n_occ*x[sl]/x.sum(),.25,3.)
    V82_COUNTER['a4_future_weight_rollouts']+=1
    return result
def _a4_terminal_weights(a,sl,n_z,occ_mask):
    if not _a4_phase_gate(a):return None
    if (A4_MODE not in ('primary_terminal','primary_future_terminal','exact_expected_terminal','primary_terminal_no_decline') or not a.ctx_now
        or a.ctx_empty or a.holiday_mode or a.ctx_eod_off
        or getattr(a,'_v73_planner_blocked',False) or getattr(a,'_dayrx_failed',False)):return None
    pf=np.asarray(getattr(a,'_v83_pocc_future',None),float)
    hs=np.asarray(getattr(a,'_v83_horizons',None),float)
    if pf.ndim!=2 or pf.shape[0]==0 or pf.shape[1]!=a.total_zones or hs.shape!=(len(pf),) or not np.isfinite(np.r_[pf.ravel(),hs]).all():return None
    k=int(np.argmin(np.abs(hs-a.horizon)))
    if not 0<=hs[k]<=2*max(1,a.horizon):return None
    post=np.clip(pf[k,sl],0.,1.)
    native=np.ones(n_z) if occ_mask is None else occ_mask.ravel()
    V82_COUNTER['a4_terminal_weight_rollouts']+=1
    return .65*native+.35*post
def _a4_weight_shortfall(shortfall,dev_occ,x_next,real_low,real_high,weights,occ_mask,h=0):
    # Only the first 0.5 K is reweighted; the native slope above it,
    # quadratic cliff and safety barriers remain untouched.
    if weights.ndim==2:weights=weights[min(h,len(weights)-1)]
    scale=weights[None,:]
    if A4_MODE.startswith('exact_expected'):
        real=np.maximum(0.,np.maximum(real_low-x_next,x_next-real_high))
        reg=np.where(real<=5.,real,5.+.2*(real-5.)**2)
        q=scale*reg
        # Native severe barriers are added by the caller, independently of
        # expectation. Also retain a conservative cost on any native
        # vacancy whose actual-temperature violation approaches the cliff.
        if occ_mask is not None:q+=2.5*np.maximum(0.,real-2.5)**2*(1.-occ_mask)
        if A4_MODE=='exact_expected_blend':q=.5*(q+shortfall)
        return q
    budget=1. if A4_MODE=='weighted_exact' else .5
    delta=np.minimum(dev_occ,budget)*(scale-1.)
    # Native binary vacancy still has a nonzero expected cost for mild
    # discomfort. Even a low probability is not taken as known absence.
    if occ_mask is not None:
        real_dev=np.maximum(0.,np.maximum(real_low-x_next,x_next-real_high))
        delta+=np.minimum(real_dev,budget)*scale*(1.-occ_mask)*(1. if A4_MODE=='weighted_exact' else .25)
    return shortfall+delta

def _a4_fast_targets(a,b,now,soon,people,L,U,current,idle):
    if not now or not np.isfinite(people) or people!=0:return L,U,'not_zero'
    if (getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False)
        or not getattr(b,'_v73_complete_mapping',False) or a.holiday_mode):return L,U,'native_guard'
    if not np.isfinite(np.r_[current,idle,L,U]).all():return L,U,'invalid'
    elapsed=int(round((a.ctx_hod-b.morning)*12)) if np.isfinite(a.ctx_hod) else -10000
    # The live headcount is delayed by two callbacks. Do not equate opening
    # silence with future vacancy. Immediate ablation tests the guarded
    # alternative, but both retain a bounded short-horizon readiness fence.
    if A4_MODE!='fast_immediate' and (not a.arrived and elapsed<=4):return L,U,'opening_hold'
    lo,hi=b.comfort
    g=np.asarray(a.response.gain,float);m=np.asarray(a.response.memory,float);sig=np.clip(a.response.sigma,.003,.25)
    if np.shape(g)!=np.shape(current) or np.any(g<=0) or not np.isfinite(np.r_[g,m,sig]).all():return L,U,'invalid'
    if np.any(current<lo-.35) or np.any(current>hi+.35):return L,U,'current_fence'
    # All rooms must be able to coast one step and recover in the next two
    # with a conservative simultaneous legal airflow share. Warm and cold
    # sides checked independently; unsupported heating leaves native intact.
    lim=a._running_limits();rmax=min(.7,lim.max_recirc if lim else .7)
    for i,u in enumerate(b.ahus):
        sl=a.slices.get(id(u))
        if sl is None:return L,U,'mapping'
        cap=a.MAX_FLOW_M3_S
        if a.adaptive_hvac and a.hvac_id is not None:cap=a.hvac_id.get_ahu_max_flow(i,emergency=False)
        ar=min(a.AIR*1.6,cap*a.AIR_RHO_CP/len(g[sl]))
        if not np.isfinite(ar) or ar<=0:return L,U,'capacity'
        outside=a.ctx_outdoor[i];t=current[sl]
        if not np.isfinite(outside):return L,U,'invalid'
        eps=np.maximum(.02,sig[sl])
        free=idle[sl]
        # Two-call delayed-coast pessimism.
        xp=free+eps;xm=free-eps
        fp=xp+m[sl]*(xp-t);fm=xm+m[sl]*(xm-t)
        hot=fp+eps;cold=fm-eps
        if np.any(hot>hi+.5) or np.any(cold<lo-.5):return L,U,'coast_fence'
        S=min(285.,rmax*float(a.areas[id(u)]@t)+(1-rmax)*outside)
        recovered=(hot+g[sl]*ar*S)/(1+g[sl]*ar)
        if np.any(recovered>hi-.03):return L,U,'cool_recovery'
        # Heating capacity is coil-limited, not just airflow-limited.
        # Only credit reheat when a measured/identified tank is usable, and
        # reserve 20% of nominal heat delivery for estimation error.
        if np.any(cold<lo+.03):
            tank=getattr(a,'ctx_tank',math.nan)
            if not np.isfinite(tank) or not 310.<=tank<=350.:return L,U,'heat_recovery'
            tank=max(310.,tank-5.)
            mix=rmax*float(a.areas[id(u)]@t)+(1-rmax)*outside
            supply=min(305.,mix)
            coil=.8*a.WATER*max(0.,tank-supply)
            heat_air=min(ar,coil/max(1.,a.DISCHARGE-supply))
            rq=(cold+g[sl]*heat_air*a.DISCHARGE)/(1.+g[sl]*heat_air)
            if np.any(rq<lo+.03):return L,U,'heat_recovery'
    # This is an all-zone shallow setback, rather than a dangerous deep
    # eco-band override. Preserve any wider native holiday/empty bands.
    # The next positive reading returns to the native occupied path.
    L2=np.minimum(L,lo-.35);U2=np.maximum(U,hi+.35)
    return L2,U2,'qualified'

def _a4_marginal_ar(a,sl,a0,ar,idle,current,gain,mem,hotF,hotS,S,s0,r0,p0,returning,outside,lo,hi,margin,recovery_air,cold,prob,w,eligible):
    # Compare bounded release strengths per room against native flow.
    # Joint quantization and all original recovery and safety guards follow.
    grid=np.array([0.,.25,.5,.75,1.])[:,None]
    flows=a0[None,:]+grid*(ar-a0)[None,:]
    nom=(idle+gain*flows*S)/(1.+gain*flows)
    hot=(hotF+gain*flows*hotS)/(1.+gain*flows)
    sig=np.maximum(.02,np.clip(a.response.sigma[sl],.003,.25))
    coldS=min(s0,r0*(returning-.25)+(1-r0)*outside)
    coldT=(idle-sig+gain*flows*coldS)/(1.+gain*flows)
    ff=idle+mem*(hot-current)
    back=(ff+gain*recovery_air*cold)/(1.+gain*recovery_air)
    ff2=ff+mem*(back-hot)
    back2=(ff2+gain*recovery_air*cold)/(1.+gain*recovery_air)
    valid=(coldT>=np.minimum(coldT[:1],lo)-1e-8)&(back2<=hi-margin+1e-8)
    valid[0,:]=True
    we,_,_,_,_,_=a._step_weights(a.horizon,a.ctx_now,a.ctx_soon)
    ew=float(we[0]);fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP)
    marginal_energy=ew*(fan*p0*p0*(2-r0)+max(0.,r0*returning+(1-r0)*outside-s0)/a.COOL_COP)
    delta_e=marginal_energy*(flows-a0[None,:])
    # Match the containing selector's risk and recovery objective.
    delta_c=(.6/5.)*w*(np.maximum(0.,hot-hi)-np.maximum(0.,hot[:1]-hi))
    retprob=prob.copy();prediction=getattr(a,'_v72_prediction',{})
    cp=prediction.get('count_prediction',{}) if isinstance(prediction,dict) else {}
    f=cp.get('future_60min',{}) if isinstance(cp,dict) else {}
    if isinstance(f,dict) and f.get('supported'):
        dist=np.asarray(f.get('distribution'),float)
        if dist.ndim==2 and dist.shape[0]==a.total_zones and np.isfinite(dist).all():retprob=np.maximum(prob,1-dist[sl,0])
    cfg=globals().get('V83_CONFIG',{});rw=float(cfg.get('recovery_weight',1.))
    if A4_MODE=='soft_menu_marginal_guarded':rw*=1.65
    debt=ew/a.COOL_COP*np.maximum(0.,nom-nom[:1])/gain*retprob*rw
    scores=np.where(valid,delta_e+delta_c+debt,np.inf)
    ix=np.argmin(scores,axis=0);ids=np.arange(len(a0))
    V82_COUNTER['a4_marginal_room_proposals']+=int(np.sum(eligible))
    V82_COUNTER['a4_marginal_rooms_selected']+=int(np.sum(ix>0))
    V82_COUNTER['a4_marginal_strength_sum']+=float(np.sum(grid[ix,0]))
    return flows[ix,ids]

def _a4_compare_rows(a,args,reference,challenger,expected=False):
    """Same-state native robust rollout; original validity guard remains."""
    global A4_WEIGHT_OVERRIDE
    if challenger is None:return None
    (u,o,ret,x,F,g,m,L,U,lo,hi,dem,lower,vac,sm,run,sat,rc,pk,ds,air,valve,labels,costs,best,forecast)=args
    if forecast:return None
    sl=a.slices.get(id(u))
    if sl is None:return None
    native=(bool(run[best]),sat[best],rc[best],pk[best],ds[best],air[best],valve[best],labels[best])
    ref=native if reference is None else reference
    rows=(ref,challenger)
    C=V82_COUNTER
    old=A4_WEIGHT_OVERRIDE
    A4_WEIGHT_OVERRIDE=bool(expected)
    try:
        we,wg,occ,te,tg,ts=a._step_weights(a.horizon,a.ctx_now,a.ctx_soon)
        score=np.asarray(a._rollout_score(
          np.array([r[0]for r in rows],bool),np.array([r[1]for r in rows]),
          np.array([r[2]for r in rows]),np.array([r[3]for r in rows]),
          np.stack([r[5]for r in rows]),np.stack([r[6]for r in rows]),
          o,a.areas[id(u)],x,F,g,m,lo,hi,L,U,sm,vac,we,wg,occ,te,tg,ts,sl,False),float)
        C['a4_nativecheck_trials']+=1
        if score.shape!=(2,) or not np.isfinite(score).all():
            C['a4_nativecheck_invalid']+=1;return None
        gain=float(score[0]-score[1])
        if gain<=max(1e-8,abs(score[0])*.0005):
            C['a4_nativecheck_reject']+=1;return None
        C['a4_nativecheck_pass']+=1
        return gain
    except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,AssertionError,MemoryError):
        C['a4_nativecheck_error']+=1;return None
    finally:
        A4_WEIGHT_OVERRIDE=old

def _a4_group_deadline(a,sl):
    pf=np.asarray(getattr(a,'_v83_pocc_future',None),float)
    hs=np.asarray(getattr(a,'_v83_horizons',None),float)
    if pf.ndim!=2 or pf.shape[1]!=a.total_zones or hs.shape!=(len(pf),) or not len(hs) or not np.isfinite(np.r_[pf.ravel(),hs]).all():return 0
    q=np.flatnonzero(hs>0);q=q[np.argsort(hs[q])]
    if not len(q):return 0
    risk=np.sum(np.clip(pf[q,sl],0.,1.),axis=1)
    first=np.flatnonzero(risk>.35)
    end=float(hs[q[first[0]]]) if len(first) else float(hs[q[-1]])
    # Reserve two sensor-lag decisions before earliest substantial risk.
    return int(np.clip(math.floor(end)-2,0,4))
def _a4_group_slack(a,args):
    (u,o,ret,x,F,g,m,L,U,lo,hi,dem,lower,vac,sm,run,sat,rc,pk,ds,air,valve,labels,costs,best,forecast)=args
    sl=a.slices[id(u)]
    cap=a.MAX_FLOW_M3_S
    if a.adaptive_hvac and a.hvac_id is not None:cap=a.hvac_id.get_ahu_max_flow(a._ahu_index(u),emergency=False)
    recovery_air=min(a.AIR*1.6,cap*a.AIR_RHO_CP/len(g))
    limits=a._running_limits();rmax=min(.7,limits.max_recirc if limits else .7)
    supply=min(285.,rmax*ret+(1-rmax)*o)
    sigma=np.maximum(.02,np.clip(a.response.sigma[sl],.003,.25))
    recover=np.maximum(0.,g*recovery_air*np.maximum(0.,hi-supply)/(1+g*recovery_air)-np.maximum(0.,F-x)-sigma)
    p=np.asarray(a._v83_pocc,float)[sl]
    maximum=.50 if A4_MODE=='ahu_coast_adaptive_strict' else 1. if A4_MODE=='ahu_coast_adaptive_wide' else .80
    factor=1.3
    if 'deadline'in A4_MODE:
        steps=_a4_group_deadline(a,sl)
        maximum=1.25 if A4_MODE=='ahu_coast_deadline_strict' else 2.
        factor=.8*steps
    return np.minimum(maximum,factor*recover)*(1.-np.clip(p,0.,1.)),recovery_air,supply

def _a4_group_proxy(a,args,base,row):
    """Independent expected-occupancy comparison for narrowly qualified OFF
    candidates. The relative native first-step deviation veto is replaced only
    here by an absolute all-room thermal fence under both uncertainty corners.
    Mapping, plant, emergency, dry and two-step recovery gates run first."""
    (u,o,ret,x,F,g,m,L,U,lo,hi,dem,lower,vac,sm,run,sat,rc,pk,ds,air,valve,labels,costs,best,forecast)=args
    sl=a.slices[id(u)];area=a.areas[id(u)];n=len(x)
    native=(bool(run[best]),sat[best],rc[best],pk[best],ds[best],air[best],valve[best],labels[best])
    ref=native if base is None else base
    if np.any(np.asarray(ref[6])!=0.):return None
    mu=np.asarray(getattr(a,'_v83_count_forecast',None),float)
    if mu.shape!=(a.total_zones,) or not np.isfinite(mu).all() or mu.sum()<=0:return None
    w=.95*mu[sl]/mu.sum()+.05/a.total_zones
    p=np.asarray(a._v83_pocc,float)[sl]
    pf=np.asarray(getattr(a,'_v83_pocc_future',None),float)
    hs=np.asarray(getattr(a,'_v83_horizons',None),float)
    if pf.ndim==2 and pf.shape[1]==a.total_zones and hs.shape==(len(pf),) and len(pf) and np.isfinite(pf).all():
        p=np.maximum(p,np.max(pf[hs<=12,sl],axis=0)) if np.any(hs<=12) else p
    H=max(2,min(6,int(a.horizon)));we,_,occ,te,_,_=a._step_weights(H,a.ctx_now,a.ctx_soon)
    lim=a._running_limits();pmin=lim.min_peak if lim else 1.;dmin=lim.min_damper if lim else .10;rmax=min(.7,lim.max_recirc if lim else .7)
    cap=a.MAX_FLOW_M3_S
    if a.adaptive_hvac and a.hvac_id is not None:cap=a.hvac_id.get_ahu_max_flow(a._ahu_index(u),emergency=False)
    cap*=a.AIR_RHO_CP
    sigma=np.maximum(.02,np.clip(a.response.sigma[sl],.003,.25))
    fan=200./(1000.*a.FAN_EFF*a.AIR_RHO_CP)
    slack=_a4_group_slack(a,args)[0] if ('adaptive'in A4_MODE or 'passive'in A4_MODE or A4_MODE=='ahu_coast_diagnostic' or 'deadline'in A4_MODE) else np.full(n,.35)
    def forecast(q,sign):
        t=x.copy();f=F+sign*sigma;total=0.
        for h in range(H):
            r=float(q[2]);s=float(q[1]);peak=float(q[3]);a0=np.asarray(q[5],float)
            returning=float(t@area)+sign*.25
            if h:
                # Both options continue using the same minimum dry service.
                r=rmax;s=285.;S=min(s,r*returning+(1-r)*o)
                goal=hi-sm
                ar=np.maximum(0.,(f-goal)/(g*np.maximum(goal-S,.1)))
                if not occ[h] or np.max(ar)<=1.e-6:a0=np.zeros(n);peak=pmin
                else:
                    peak=max(pmin,float(np.max(ar))/a.AIR)
                    if peak>1.6:return None,None
                    a0=np.maximum(ar,a.AIR*peak*dmin)
            if np.sum(a0)>cap+1.e-8:return None,None
            mixed=r*returning+(1-r)*o;S=min(s,mixed)
            y=(f+g*a0*S)/(1.+g*a0)
            fence=np.maximum(.06,slack*(1.-h/max(2.,float(_a4_group_deadline(a,sl)) if 'deadline'in A4_MODE else 2.))) if ('adaptive'in A4_MODE or 'passive'in A4_MODE or A4_MODE=='ahu_coast_diagnostic' or 'deadline'in A4_MODE) else slack
            lower_fence=lo-(max(.10,.50*(1.-h/2.)) if 'passive'in A4_MODE else .10)
            if np.any(y<lower_fence) or np.any(y>hi+fence):return None,None
            energy=float(we[h])*a0.sum()*(fan*peak*peak*(2-r)+max(0.,mixed-s)/a.COOL_COP)
            comfort=.6/5.*float(w@np.maximum(0.,np.maximum(lo-y,y-hi))) if occ[h] else 0.
            total+=energy+comfort
            f=f+m*(y-t);t=y
        return float(total),t
    gain=[]
    for sign in (-1.,1.):
        b,t0=forecast(ref,sign);q,t1=forecast(row,sign)
        if b is None or q is None:return None
        debt=float(we[-1])/a.COOL_COP*float(np.sum(np.maximum(0.,t1-t0)/g*np.maximum(.20,p)))
        gain.append(b-q-debt)
    G=min(gain)
    return G if G>1.e-8 else None

def _a4_group_coast(a,args,base):
    """Hierarchical AHU vacancy candidate. A low sum of calibrated room
    occupancy probabilities limits the chance that ANY served room is occupied
    (union bound, no independence assumption). Robust ranking is unchanged."""
    C=V82_COUNTER
    (u,o,ret,x,F,g,m,L,U,lo,hi,dem,lower,vac,sm,run,sat,rc,pk,ds,air,valve,labels,costs,best,forecast)=args
    if (forecast or not a.ctx_now or a.ctx_empty or a.holiday_mode or a.ctx_eod_off
        or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False)
        or not getattr(a.baseline,'_v73_complete_mapping',False)
        or not run[best] or np.any(valve[best]!=0.) or np.any(dem>1e-8)):
        return base
    sl=a.slices.get(id(u))
    if sl is None:return base
    p=np.asarray(getattr(a,'_v83_pocc',None),float)
    if p.shape!=(a.total_zones,) or not np.isfinite(p).all():return base
    p=np.clip(p,0.,1.);risk=float(p[sl].sum())
    limit=.10 if A4_MODE in ('ahu_coast_strict','ahu_coast_bounded_strict','ahu_coast_adaptive_strict','ahu_coast_deadline_strict') else .35 if A4_MODE in ('ahu_coast_wide','ahu_coast_bounded_wide','ahu_coast_adaptive_wide','ahu_coast_passive_wide') else .20
    if risk>limit:return base
    C['a4_group_low_risk']+=1
    if 'deadline'in A4_MODE and _a4_group_deadline(a,sl)<3:
        C['a4_group_deadline_veto']+=1;return base
    pf=np.asarray(getattr(a,'_v83_pocc_future',None),float)
    hs=np.asarray(getattr(a,'_v83_horizons',None))
    if pf.ndim==2 and pf.shape[1]==a.total_zones and hs.shape==(len(pf),) and np.isfinite(pf).all() and np.any(hs<=4):
        future=float(np.max(np.sum(np.clip(pf[hs<=4,sl],0.,1.),axis=1)))
        if future>max(.35,2*limit):
            C['a4_group_future_veto']+=1;return base
    elif A4_MODE=='ahu_coast_future':return base
    if not np.isfinite(np.r_[x,F,g,m]).all() or np.any(g<=0):return base
    sigma=np.maximum(.02,np.clip(a.response.sigma[sl],.003,.25))
    hot=F+sigma;cold=F-sigma
    next_hot=hot+m*(hot-x)+sigma
    next_cold=cold+m*(cold-x)-sigma
    # Delayed observation: bound both current and next unserved intervals.
    relax=_a4_group_slack(a,args)[0] if ('adaptive'in A4_MODE or 'passive'in A4_MODE or A4_MODE=='ahu_coast_diagnostic' or 'deadline'in A4_MODE) else .30
    max_hot=np.maximum(hot,next_hot);min_cold=np.minimum(cold,next_cold)
    hot_excess=float(np.maximum(0.,max_hot-hi-relax).max())
    cold_excess=float(np.maximum(0.,lo-min_cold).max())
    C['a4_group_hot_excess_max_K']=max(C['a4_group_hot_excess_max_K'],hot_excess)
    C['a4_group_cold_excess_max_K']=max(C['a4_group_cold_excess_max_K'],cold_excess)
    C['a4_group_hot_veto']+=int(hot_excess>0.)
    C['a4_group_cold_veto']+=int(cold_excess>0.)
    # In a hot building, an overcooled room may passively recover if the
    # AHU stops. Do not penalize warming toward the band as new cold debt.
    cold_bad=cold_excess>0.
    if 'passive'in A4_MODE:
        cold_bad=bool(np.any(min_cold<lo-.50) or np.any(min_cold<np.minimum(x,lo)-sigma) or np.any(next_cold<cold-sigma))
    if hot_excess>0. or cold_bad:
        C['a4_group_coast_veto']+=1;return base
    cap=a.MAX_FLOW_M3_S
    if a.adaptive_hvac and a.hvac_id is not None:cap=a.hvac_id.get_ahu_max_flow(a._ahu_index(u),emergency=False)
    recovery_air=min(a.AIR*1.6,cap*a.AIR_RHO_CP/len(g))
    limits=a._running_limits();rmax=min(.7,limits.max_recirc if limits else .7)
    supply=min(285.,rmax*ret+(1-rmax)*o)
    back=(next_hot+g*recovery_air*supply)/(1.+g*recovery_air)
    if 'adaptive'in A4_MODE or 'passive'in A4_MODE or A4_MODE=='ahu_coast_diagnostic' or 'deadline'in A4_MODE:
        # Simultaneous recovery on the shared unit within at most two
        # subsequent 5-minute decisions, not a deep setback.
        steps=_a4_group_deadline(a,sl) if 'deadline'in A4_MODE else 2
        prev=next_hot
        for _ in range(max(1,steps-1)):
            ff=prev+m*(back-prev)+sigma
            prev,back=back,(ff+g*recovery_air*supply)/(1.+g*recovery_air)
    if np.any(back>hi-sm):
        C['a4_group_recovery_veto']+=1;return base
    # Reuse an existing OFF actuator row, or the native idle-equipment shape.
    k=next((i for i,v in enumerate(run)if not v),None)
    if k is None:
        z=np.zeros_like(x);row=(False,305.,rmax,1.,z,z,z,'a4_ahu_coast')
    else:row=(False,sat[k],rc[k],pk[k],ds[k],air[k],valve[k],'a4_ahu_coast')
    gain=_a4_compare_rows(a,args,base,row,expected=A4_MODE=='ahu_coast_expected')
    if gain is None and ('bounded' in A4_MODE or 'adaptive' in A4_MODE or 'passive'in A4_MODE or A4_MODE=='ahu_coast_diagnostic' or 'deadline'in A4_MODE):
        V82_COUNTER['a4_group_bounded_compares']+=1
        gain=_a4_group_proxy(a,args,base,row)
        if gain is not None:V82_COUNTER['a4_group_bounded_pass']+=1
    if gain is None:return base
    C['a4_group_off_selected']+=1;C['a4_group_off_proxy']+=gain
    return row

def _a4_confidence_budget(a,args,ref,trial):
    """Minimum incremental gain from a soft challenger is proportional to
    online thermal uncertainty and its proposed change in thermal service.
    Correlated common-state uncertainty cancels for an identical action."""
    (u,o,ret,x,F,g,m,L,U,lo,hi,dem,lower,vac,sm,run,sat,rc,pk,ds,air,valve,labels,costs,best,forecast)=args
    sl=a.slices.get(id(u))
    if sl is None:return math.inf
    if ref is None:ref=(bool(run[best]),sat[best],rc[best],pk[best],ds[best],air[best],valve[best],labels[best])
    def T(q):
        S=min(q[1],q[2]*ret+(1-q[2])*o);f=q[5]
        return (F+g*f*S)/(1.+g*f)
    d=np.abs(T(ref)-T(trial))
    p=np.asarray(a._v83_pocc,float)[sl];mu=np.asarray(a._v83_count_forecast,float)
    if not np.isfinite(np.r_[d,p,mu]).all() or mu.sum()<=0:return math.inf
    w=.95*mu[sl]/mu.sum()+.05/a.total_zones
    sig=np.clip(a.response.sigma[sl],.003,.25)
    importance=np.minimum(1.,d/np.maximum(.05,2.*sig))
    risk=.6/5.*float(np.sum(w*sig*importance))
    we,*_=a._step_weights(a.horizon,a.ctx_now,a.ctx_soon)
    recovery=.15*float(we[0])/a.COOL_COP*float(np.sum(sig*importance/g*np.maximum(.10,p)))
    scale=1. if A4_MODE=='soft_menu_confidence_strict' else .5
    return scale*(risk+recovery)

def _a4_release_menu(a,*args,**kwargs):
    global A4_SOFT_OVERRIDE,A4_SOFT_STRENGTH
    if A4_MODE=='native_soft_close' and getattr(a,'_r3_phase',None)!='close':
        old=A4_SOFT_OVERRIDE;A4_SOFT_OVERRIDE=False
        try:return _a4_release_inner(a,*args,**kwargs)
        finally:A4_SOFT_OVERRIDE=old
    if A4_MODE.startswith('ahu_coast'):
        base=_a4_release_inner(a,*args,**kwargs)
        try:return _a4_group_coast(a,args,base)
        except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,AssertionError,MemoryError):
            V82_COUNTER['a4_group_error']+=1;return base
    if not _a4_phase_gate(a):return _a4_release_inner(a,*args,**kwargs)
    if not A4_MODE.startswith('soft_menu') or (A4_MODE in ('soft_menu_close','soft_menu_tail_close','soft_menu_multi_close','soft_menu_marginal_close','soft_menu_tail_nativecheck_close') and getattr(a,'_r3_phase',None)!='close'):
        return _a4_release_inner(a,*args,**kwargs)
    C=V82_COUNTER
    # Count both candidate proposals, but only the elected row as selected.
    keys=('v83_release_selected','v83_release_rooms','v83_release_proxy_saving')
    orig={k:C[k] for k in keys}
    old=A4_SOFT_OVERRIDE;old_strength=A4_SOFT_STRENGTH;out=[]
    try:
        choices=[(False,1.),(True,1.)]
        if 'multi' in A4_MODE:choices.extend([(True,.25),(True,.60)])
        for use_soft,strength in choices:
            A4_SOFT_OVERRIDE=use_soft;A4_SOFT_STRENGTH=strength
            for k,v in orig.items():C[k]=v
            try:row=_a4_release_inner(a,*args,**kwargs)
            except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,AssertionError,MemoryError):
                C['a4_menu_errors']+=1;row=None
            inc={k:C[k]-orig[k] for k in keys}
            if row is not None and inc['v83_release_proxy_saving']>0:
                out.append((inc['v83_release_proxy_saving'],use_soft,row,inc,strength))
        for k,v in orig.items():C[k]=v
        if not out:return None
        # Stable tie: native wins exactly equal predicted savings.
        if 'confidence'in A4_MODE:
            native_entry=next((q for q in out if not q[1]),None)
            ref=native_entry[2] if native_entry is not None else None
            ng=native_entry[0] if native_entry is not None else 0.
            chosen=native_entry
            for q in out:
                if not q[1]:continue
                try:budget=_a4_confidence_budget(a,args,ref,q[2])
                except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError):budget=math.inf
                if q[0]>ng+max(1e-8,budget):
                    chosen=q;C['a4_confidence_pass']+=1
                else:C['a4_confidence_reject']+=1
            if chosen is None:return None
            value,soft,row,inc,strength=chosen
        elif 'nativecheck' in A4_MODE:
            native_entry=next((q for q in out if not q[1]),None)
            ref=native_entry[2] if native_entry is not None else None
            chosen=native_entry;best_gain=0.
            for q in out:
                if not q[1]:continue
                gain=_a4_compare_rows(a,args,ref,q[2],expected='expected'in A4_MODE)
                if gain is not None and gain>best_gain:
                    best_gain=gain;chosen=q
            if chosen is None:return None
            value,soft,row,inc,strength=chosen
        else:value,soft,row,inc,strength=max(out,key=lambda q:(q[0],not q[1],-q[4]))
        for k,v in inc.items():C[k]+=v
        C['a4_menu_soft_selected' if soft else 'a4_menu_native_selected']+=1
        if len(out)>=2:C['a4_menu_both_valid']+=1
        if soft:C['a4_menu_strength_'+str(strength)]+=1
        return row
    finally:
        A4_SOFT_OVERRIDE=old;A4_SOFT_STRENGTH=old_strength
        if not out:
            for k,v in orig.items():C[k]=v
def _a4_r3_candidate(a,*args,**kwargs):
    # The original V81 release policy is reference; the older continuous
    # optimizer proposes an alternative. Its own proxy is insufficient:
    # the current native robust scorer must normally prefer the new row.
    base=_R3_RELEASE(a,*args,**kwargs)
    if A4_MODE=='r3_close_checked' and getattr(a,'_r3_phase',None)!='close':return base
    cfg=globals().get('V83_CONFIG',{})
    tight='tight' in A4_MODE
    settings={'opt':True,'family':'room' if A4_MODE.startswith('r3_room') else 'joint',
      'grid':'small','horizon':4,'prob_floor':.04,'prob_cut':.08 if tight else .15,
      'relax_K':.10 if tight else .24,'rec_cap':.5,'risk':1.2,
      'min_gain':.001,'terminal':.8,'guard_sigma':.8}
    prev={k:(k in cfg,cfg.get(k))for k in settings}
    try:
        cfg.update(settings)
        q=_A4_R3_OPT(a,*args,**kwargs)
    except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,AssertionError,MemoryError):
        V82_COUNTER['a4_r3_errors']+=1;q=None
    finally:
        for k,(present,value) in prev.items():
            if present:cfg[k]=value
            else:cfg.pop(k,None)
    if q is None:return base
    if np.any(np.asarray(q[6])!=0.):
        V82_COUNTER['a4_r3_reheat_veto']+=1;return base
    V82_COUNTER['a4_r3_candidates']+=1
    if A4_MODE=='r3_room_direct':
        V82_COUNTER['a4_r3_selected']+=1;return q
    gain=_a4_compare_rows(a,args,base,q,expected='expected'in A4_MODE)
    if gain is None:return base
    V82_COUNTER['a4_r3_selected']+=1
    V82_COUNTER['a4_r3_robust_saving']+=gain
    return q

def _a4_band_enabled():
    return A4_MODE in ('bands','bands_vacant','bands_weighted','bands_release','bands_mild','bands_close','primary_bands','bands_tail')
def _a4_soft_bands(a,b,now,people,L,U,current,idle):
    if (not now or not np.isfinite(people) or people<=0 or a.ctx_empty or a.holiday_mode or a.ctx_eod_off
        or getattr(a,'_v73_planner_blocked',True) or getattr(a,'_dayrx_failed',False)
        or not getattr(b,'_v73_complete_mapping',False)):
        return L,U
    if A4_MODE=='bands_close' and getattr(a,'_r3_phase',None)!='close':return L,U
    p=np.asarray(getattr(a,'_v83_pocc',None),float)
    if p.shape!=(a.total_zones,) or not np.isfinite(np.r_[p,L,U,current,idle]).all():return L,U
    # More conservative if near-future occupation appears likely; no hard
    # classifier cut-off. The current headcount is held separate.
    prob=p.copy();pf=np.asarray(getattr(a,'_v83_pocc_future',None),float)
    hs=np.asarray(getattr(a,'_v83_horizons',None))
    if pf.ndim==2 and pf.shape[1]==a.total_zones and hs.shape==(len(pf),) and np.isfinite(pf).all() and np.any(hs<=4):
        prob=np.maximum(prob,pf[hs<=4,:].max(axis=0))
    prob=np.clip(prob,0.,1.);permission=(1-prob)**2
    if A4_MODE=='bands_tail':
        cfg=globals().get('V83_CONFIG',{})
        tau=float(cfg.get('pocc_max_'+str(getattr(a,'_r3_phase','core')),.08))
        permission=(1-prob)/(1.+(prob/max(.015,tau))**3)
    lo,hi=b.comfort;low=np.asarray(L,float).copy();high=np.asarray(U,float).copy()
    vac=(L<lo-.5)&(U>hi+.5)
    lim=a._running_limits();rmax=min(.7,lim.max_recirc if lim else .7)
    for i,u in enumerate(b.ahus):
        sl=a.slices.get(id(u))
        if sl is None:continue
        g=np.asarray(a.response.gain[sl],float);sig=np.maximum(.02,np.clip(a.response.sigma[sl],.003,.25))
        if not np.isfinite(np.r_[g,sig]).all() or np.any(g<=0):continue
        t=current[sl];f=idle[sl];v=vac[sl];P=permission[sl]
        if any(a._emergency_risk(t,f,~v,lo,hi,True)):continue
        cap=a.MAX_FLOW_M3_S
        if a.adaptive_hvac and a.hvac_id is not None:cap=a.hvac_id.get_ahu_max_flow(i,emergency=False)
        ar=min(a.AIR*1.6,cap*a.AIR_RHO_CP/len(g))
        outside=a.ctx_outdoor[i];ret=float(a.areas[id(u)]@t)
        if not np.isfinite(ret+outside+ar) or ar<=0:continue
        mix=rmax*ret+(1-rmax)*outside
        S=min(285.,mix)
        # 2-step equal-share recovery accounting for continuing thermal drift.
        cool_rate=.8*g*ar*np.maximum(0.,hi-S)/(1+g*ar)-np.maximum(0.,f-t)-sig
        warm_cap=np.clip(2*cool_rate,0.,.45 if A4_MODE!='bands_mild' else .15)
        tank=getattr(a,'ctx_tank',math.nan)
        cold_cap=np.zeros_like(g)
        if np.isfinite(tank) and 310<=tank<=350.:
            supply=min(305.,mix);coil=.8*a.WATER*max(0.,tank-5.-supply)
            ha=min(ar,coil/max(1.,a.DISCHARGE-supply))
            heat_rate=.8*g*ha*max(0.,a.DISCHARGE-lo)/(1+g*ha)-np.maximum(0.,t-f)-sig
            cold_cap=np.clip(2*heat_rate,0.,.45 if A4_MODE!='bands_mild' else .15)
        ll=low[sl].copy();uu=high[sl].copy()
        if A4_MODE!='bands_vacant':
            # Active rooms retain the original native target at P=0.
            # Bounds vary smoothly up to a physically recoverable shallow
            # setback, and do not cross the old binary vacancy marker.
            ll=np.where(~v,ll-P*cold_cap,ll)
            uu=np.where(~v,uu+P*warm_cap,uu)
            ll=np.where(~v,np.minimum(L[sl],np.maximum(ll,lo-.45)),ll)
            uu=np.where(~v,np.maximum(U[sl],np.minimum(uu,hi+.45)),uu)
        # Native hard-vacant bands remain available if confidence is strong;
        # as posterior risk rises, approach the real comfort band smoothly.
        # Avoid creating a severe deviation by widening an existing band.
        ll=np.where(v,lo+P*(ll-lo),ll)
        uu=np.where(v,hi+P*(uu-hi),uu)
        good=(ll<uu)&np.isfinite(ll)&np.isfinite(uu)
        low[sl]=np.where(good,ll,L[sl]);high[sl]=np.where(good,uu,U[sl])
    change=(np.abs(low-L)>1e-10)|(np.abs(high-U)>1e-10)
    if np.any(change):
        V82_COUNTER['a4_band_frames']+=1
        V82_COUNTER['a4_band_rooms']+=int(change.sum())
        V82_COUNTER['a4_band_native_vacant_changed']+=int((change&vac).sum())
        V82_COUNTER['a4_band_active_changed']+=int((change&~vac).sum())
    return low,high

class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def reset(self):
        super().reset()
        self._a4_head_history=[]
        self._a4_head_key=None
        self._a4_gate_nondec=False
        self._a4_gate_rise=False
        self._a4_fast_reason='disabled'
    def _v73_plan_targets(self,b,now,soon,people,low,high,current,idle):
        L,U=super()._v73_plan_targets(b,now,soon,people,low,high,current,idle)
        if _a4_band_enabled():
            try:L,U=_a4_soft_bands(self,b,now,people,L,U,current,idle)
            except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,AssertionError):V82_COUNTER['a4_band_error']+=1
        if A4_MODE.endswith(('_no_decline','_rise')):_a4_update_gate(self,now,people)
        self._a4_fast_reason='disabled'
        if _a4_fast_enabled():
            try:
                L2,U2,reason=_a4_fast_targets(self,b,now,soon,people,L,U,current,idle)
                self._a4_fast_reason=reason
                if now and people==0:V82_COUNTER['a4_fast_'+reason]+=1
                if np.any(L2!=L) or np.any(U2!=U):
                    V82_COUNTER['a4_fast_changed']+=1
                return L2,U2
            except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError,AssertionError):
                V82_COUNTER['a4_fast_error']+=1
        return L,U
