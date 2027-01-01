"""Causal hierarchy for selective room service. No evaluator state."""
def _a4_fast_enabled():
    return A4_MODE in ('fast','fast_immediate','fast_soft','all')
def _a4_soft_enabled():
    return A4_MODE in ('soft','soft_cautious','fast_soft','soft_weighted','all','soft_broad')
def _a4_weight_enabled():
    return A4_MODE in ('weighted','weighted_full','weighted_floor','soft_weighted','all')
def _a4_allowance(a,sl,prob,confirmed):
    p=np.asarray(prob,float)
    if not np.isfinite(p).all():return np.zeros_like(p)
    pf=np.asarray(getattr(a,'_v83_pocc_future',None),float)
    hs=np.asarray(getattr(a,'_v83_horizons',None))
    if pf.ndim==2 and pf.shape[1]==a.total_zones and hs.shape==(len(pf),) and np.isfinite(pf).all() and np.any(hs<=4):
        p=np.maximum(p,pf[hs<=4,sl].max(axis=0))
    p=np.clip(p,0.,1.)
    # Smooth likelihood, not a threshold. Lower support -> stronger shrinkage.
    power=3. if A4_MODE=='soft_cautious' else 1. if A4_MODE=='soft_broad' else 2.
    v=(1-p)**power
    floor=.12 if A4_MODE=='soft_cautious' else .50 if A4_MODE=='soft_broad' else .25
    return v*np.where(confirmed,1.,floor+(1-floor)*(1-p)**4)
def _a4_score_weights(a,sl,n_occ,n_z):
    if not _a4_weight_enabled() or not a.ctx_now or a.ctx_empty or a.holiday_mode or a.ctx_eod_off or not np.isfinite(a.ctx_people) or a.ctx_people<=0:return None
    m=np.asarray(getattr(a,'_v83_count_forecast',None),float)
    if m.shape!=(a.total_zones,) or not np.isfinite(m).all() or m.sum()<=0 or np.any(m<0):return None
    frac=1. if A4_MODE=='weighted_full' else .25 if A4_MODE=='weighted_floor' else .5
    scale=np.clip(m[sl]*n_occ/m.sum(),.25,3.)
    V82_COUNTER['a4_weight_rollouts']+=1
    return (1-frac)+frac*scale
def _a4_weight_shortfall(shortfall,dev_occ,x_next,real_low,real_high,weights,occ_mask):
    # Only the first 0.5 K is reweighted; the native slope above it,
    # quadratic cliff and safety barriers remain untouched.
    scale=weights[None,:]
    delta=np.minimum(dev_occ,.5)*(scale-1.)
    # Native binary vacancy still has a nonzero expected cost for mild
    # discomfort. Even a low probability is not taken as known absence.
    if occ_mask is not None:
        real_dev=np.maximum(0.,np.maximum(real_low-x_next,x_next-real_high))
        delta+=np.minimum(real_dev,.5)*scale*(1.-occ_mask)*.25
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

class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def _v73_plan_targets(self,b,now,soon,people,low,high,current,idle):
        L,U=super()._v73_plan_targets(b,now,soon,people,low,high,current,idle)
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
