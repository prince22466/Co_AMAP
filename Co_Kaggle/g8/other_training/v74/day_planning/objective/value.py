# Research: causal day continuation value. No label, future sensor or source identity.
def day_update(actor,temp,dow,hod):
    try:
        if dow is None or not np.isfinite(hod): return
        tick=(int(dow)%7)*288+int(round(12*hod))%288
        slot=tick%288; wd=(tick//288)<5
        a=np.asarray(temp,float)
        if a.ndim!=1 or not np.isfinite(a).all():return
        d=getattr(actor,'_dv',None)
        if d is None or len(a)!=d['raw'].shape[1] or tick!=(d['tick']+1)%2016:
            # Drop stale evidence after a gap; duplicate calls are allowed, not duplicate samples.
            if d is not None and tick==d['tick'] and len(a)==d['raw'].shape[1]:return
            d=actor._dv=dict(tick=tick,raw=np.full((288,len(a)),np.nan),archive={True:[],False:[]},wd=wd,used=False,watch=False,grads={})
        if slot==0:
            if np.isfinite(d['raw']).all(): d['archive'][d['wd']]=(d['archive'][d['wd']]+[d['raw']])[-10:]
            d['wd']=wd; d['raw']=np.full_like(d['raw'],np.nan);d['grads']={}
            d['watch']=bool(wd and not d['used'] and len(d['archive'][wd])>=2)
            if d['watch']:d['used']=True
        d['raw'][slot]=a; d['tick']=tick
        if d['watch']:actor._v73_note('day_value_active_clock')
    except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError):return

def day_grad(actor,lo,hi,sl):
    d=getattr(actor,'_dv',None)
    if d is None or not d['watch'] or getattr(actor,'_v73_planner_blocked',True):return None
    if not getattr(actor.baseline,'_v73_complete_mapping',False):return None
    try:
        tick=d['tick'];slot=tick%288; n=d['raw'].shape[1]
        h=actor._v72_model.model.trajectory_history
        if h._last_tick!=tick or not actor._v72_ready:return None
        # A slot's completed history is immutable, from public API only. No same-day contamination.
        if not d['grads']:
            for wd in (True,False):
                temps=d['archive'][wd]
                days=[z for z in h._completed[int(not wd)] if np.all(z[2])]
                if len(days)<2 or len(temps)<2:continue
                k=min(len(temps),len(days),10)
                # delayed public temperature and inferred occupancy share (not hidden occupancy).
                # Build first variation of future expected thermal discomfort w.r.t. room K.
                grad=[]
                for temp,(p,heads,v) in zip(temps[-k:],days[-k:]):
                    if temp.shape!=(288,n) or p.shape[:2]!=(288,n):return None
                    if not np.all(np.isfinite(p)) or not np.allclose(p.sum(2),1,atol=2e-6):return None
                    c=p@np.arange(p.shape[-1]);w=c/np.maximum(np.asarray(heads)[:,None],1.)
                    # Public sensor at slot s+1 describes previous interval, as does occupancy row s.
                    tx=np.concatenate((temp[1:],temp[-1:]))
                    cold=np.maximum(0.,lo-tx);hot=np.maximum(0.,tx-hi)
                    grad.append(w*((hot>0)*np.maximum(1.,.4*(hot-5.))-(cold>0)*np.maximum(1.,.4*(cold-5.))))
                d['grads'][wd]=np.mean(grad,axis=0)*(.6/5.)
        offs=actor.horizon+1+np.arange(288)
        fw=(tick+offs)%2016;wd=fw//288<5
        ar=np.zeros((288,len(actor.response.gain[sl])))
        for b in (True,False):
            mask=wd==b
            if b in d['grads'] and mask.any(): ar[mask]=d['grads'][b][fw[mask]%288,sl]
        # Two-node linear perturbation of identified room/slab response; explicit hourly
        # closed-loop recovery approximated by observational feedback of same-clock room.
        k=np.clip(actor.response.slab_coupling[sl],0.,.14);e=np.clip(actor.response.ua_env[sl],0.,.02)
        alpha=float(actor.response.SLAB_ALPHA); eta=1.-k-e
        # Unit air impulse, zero slab impulse. Closed-form first component of A^t.
        # A=[[1-k-e,k],[alpha,1-alpha]], no free heating/unknown later action assumed.
        tr=eta+1.-alpha
        gap=np.sqrt((eta-(1.-alpha))**2+4.*k*alpha)
        a=(tr+gap)/2.;b=(tr-gap)/2.
        u=np.divide(eta-b,gap,out=np.zeros_like(gap),where=gap>1.e-12)
        age=np.arange(1,289)[:,None]
        rho=u*a**age+(1.-u)*b**age
        g=(np.clip(rho,0.,1.)*ar).sum(0)
        if not np.isfinite(g).all():return None
        return g
    except (ValueError,TypeError,AttributeError,ArithmeticError,IndexError,KeyError):return None
