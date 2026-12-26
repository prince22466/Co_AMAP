class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def _dpace_w(self,b,outside,cur,idle,sl):
        if self._dayrx_seen or self._dayrx_tick is None or self._dayrx_tick//288>=5:return None
        slot=self._dayrx_tick%288;ds=[v for d,v in self._dayrx_runs if (d<5)==(self._dayrx_tick//288<5)][-5:]
        if any(x is None for x in ds):return None
        prior=float(b.morning*12.)+np.array(DAYRX_PRIOR)
        # Shared bootstrapped arrival clocks are used only during cold start; after two complete days, the central prior is one pseudo-observation.
        centers=np.concatenate([np.asarray(ds,float),prior if len(ds)<2 else np.quantile(prior,[.5])])
        # Integrate over +/- recent robust spread around each completed-day clock, rather than assuming a single five-minute needle.
        jitter=max(2.,float(np.diff(np.quantile(centers,[.25,.75]))[0])*.5)
        arrivals=(centers[:,None]+jitter*np.linspace(-1,1,7)[None,:]).ravel()
        arrivals=arrivals[arrivals>slot] # measured public first-positive must still lie ahead
        if not len(arrivals):return None
        r=self.response;T=r.last[sl];lo,hi=b.comfort;ci=self._dayrx_coast(outside,cur,idle,sl,2)
        if ci is None:return None
        g=np.maximum(0.,np.maximum(lo-ci[0],ci[1]-hi));cold=(lo-ci[0])>(ci[1]-hi);w=WAITMODEL
        z=np.stack((g,cold.astype(float),T-295.,r.last_delta[sl],cur-T,idle-cur,r.slab_temp[sl]-T,r.slab_coupling[sl]*(r.slab_temp[sl]-T),outside-T,r.ua_env[sl]*(outside-T),r.last_power[sl],r.memory[sl],r.sigma[sl],np.full_like(T,self.ctx_tank)),axis=1)
        if not np.isfinite(z).all():return None
        X=(z-np.asarray(w['mu']))/np.asarray(w['sd']);ps=np.stack([X@np.asarray(e['w'])+e['b'] for e in w['heads']],1)
        prob=1./(1.+np.exp(-np.clip(ps,-40.,40.)));prob=np.maximum.accumulate(prob,axis=1)
        # P(not yet ready | delay one call) averaged over possible first-arrival action deadlines.
        remain=arrivals-2.-slot-1.-float(w['delay_margin_steps'])
        risk=np.array([np.mean(1.-np.interp(remain,np.arange(3,13),pr,left=0.,right=pr[-1])) for pr in prob])
        # Protect severe thermal state if opening surprise occurs; require full service near original >5K occupied cliff.
        sev=np.clip(g/5.,0.,1.);risk=sev+(1.-sev)*risk
        return np.where(g<=float(w['gap_max_K']),risk,1.)
    def _dpace(self,b,outside,cur,idle,sl,a,z):
        w=self._dpace_w(b,outside,cur,idle,sl)
        if w is None:return a,z,0
        # Apply only on the demand side of the band. Zero-demand rooms retain native vacancy/emergency mask.
        aa=np.where(a>idle,idle+w*(a-idle),a);bb=np.where(z<idle,idle+w*(z-idle),z)
        return aa,bb,int(np.sum((np.abs(a-aa)>1.e-6)|(np.abs(z-bb)>1.e-6)))
    def _pre_recovery_targets(self,outside,current,idle,sl,baseline):
        rec=super()._pre_recovery_targets(outside,current,idle,sl,baseline)
        if rec is None or rec[2] or not self._dayrx_ready(baseline):return rec
        aa,bb,n=self._dpace(baseline,outside,current,idle,sl,rec[0],rec[1]);
        if n:self._v73_note('rx_pace_pre_rooms',n)
        return aa,bb,False
    def _v73_plan_targets(self,baseline,now,soon,people,low,high,current,idle):
        a,b=super()._v73_plan_targets(baseline,now,soon,people,low,high,current,idle)
        if not (self._dayrx_ready(baseline) and now and not self._dayrx_seen):return a,b
        a,b=a.copy(),b.copy();cnt=0
        for u,o in zip(baseline.ahus,self.ctx_outdoor):
            sl=self.slices[id(u)];aa,bb,n=self._dpace(baseline,o,current[sl],idle[sl],sl,a[sl],b[sl]);a[sl]=aa;b[sl]=bb;cnt+=n
        if cnt:self._v73_note('rx_pace_post_rooms',cnt)
        return a,b
