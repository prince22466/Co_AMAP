class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def _dayrx_wait_deadline(self,b):
        if self._dayrx_seen or self._dayrx_tick is None:return None
        slot=self._dayrx_tick%288;ds=[v for d,v in self._dayrx_runs if (d<5)==(self._dayrx_tick//288<5)][-5:]
        if self._dayrx_tick//288>=5 or any(x is None for x in ds):return None
        # Conservatively reserve recent empirical volatility and the two-step observation→score delay.
        if len(ds)>1:return float(min(ds)-max(1.,np.max(np.abs(np.diff(ds))))-2.-slot)
        prior=float(b.morning*12.+DAYRX_PRIOR[0]-3.-2.)
        return min(prior,min(ds)-3.-2.)-slot if ds else prior-slot
    def _dayrx_waitroom(self,b,outside,cur,idle,sl,delay):
        # Operate only in an empty morning where there is ample predicted recovery time; do not fight imminent occupancy.
        if delay is None or delay<5:return None
        r=self.response;T=r.last[sl];lo,hi=b.comfort;gap=np.maximum(0.,np.maximum(lo-T,T-hi));cold=T<lo;G=r.gain[sl]
        ci=self._dayrx_coast(outside,cur,idle,sl,2)
        if ci is None:return None
        worst=np.maximum(0.,np.maximum(lo-ci[0],ci[1]-hi));g=np.maximum(gap,worst)
        w=WAITMODEL
        z=np.stack((g,cold.astype(float),T-295.,r.last_delta[sl],cur-T,idle-cur,r.slab_temp[sl]-T,r.slab_coupling[sl]*(r.slab_temp[sl]-T),outside-T,r.ua_env[sl]*(outside-T),r.last_power[sl],r.memory[sl],r.sigma[sl],np.full_like(T,self.ctx_tank)),axis=1)
        if not np.isfinite(z).all():return None
        X=(z-np.asarray(w['mu']))/np.asarray(w['sd']);ps=np.stack([X@np.asarray(e['w'])+e['b'] for e in w['heads']],1)
        med=np.where((ps>=0).any(1),(ps>=0).argmax(1)+3,13)
        # Need a credible trajectory under native service: reject unseen larger thermal gap or censored median forecast.
        qualified=(g<=float(w['gap_max_K']))&(med<13)
        # Native recovery capacity with severe-rate floor, current tank and actual measured weather.
        mix=.7*np.mean(cur)+.3*outside;air=np.clip(self.WATER*max(5.,self.ctx_tank-mix)/max(1.,self.DISCHARGE-mix),self.AIR*.7,self.AIR*1.1);qa=np.minimum(air*np.maximum(1.,self.DISCHARGE-cur),self.WATER*max(5.,self.ctx_tank-mix)+air*(mix-cur));a=self.AIR*1.1
        rate=np.where(cold,np.maximum(.25,.55*G*np.maximum(.5,qa)/(1.+G*air)-np.maximum(0.,cur-idle)),np.maximum(.25,.55*G*a*np.maximum(1.,cur-285.)/(1.+G*a)-np.maximum(0.,idle-cur)))
        steps=np.maximum(med+float(w['delay_margin_steps']),np.ceil(g/rate)+3.)
        # If already in range at both projected steps only guard the pipeline and local uncertainty, not a fictional 30-minute recovery from 0 K deficit.
        close=(gap==0.)&(worst==0.)
        qualified|=close
        steps=np.where(close,3.,steps)
        # Upper range limits remain the parent's unoccupied/structural envelope; no unrestricted coasting.
        return qualified&(steps+2.<delay)&(T>lo-14.)&(T<hi+14.)&(cur>lo-14.)&(cur<hi+14.)
    def _pre_recovery_targets(self,outside,current,idle,sl,baseline):
        rec=super()._pre_recovery_targets(outside,current,idle,sl,baseline)
        if rec is None or rec[2] or not self._dayrx_ready(baseline):return rec
        m=self._dayrx_waitroom(baseline,outside,current,idle,sl,self._dayrx_wait_deadline(baseline))
        if m is None:return rec
        low,high=rec[0],rec[1];aa=np.where(m,np.minimum(low,idle),low);bb=np.where(m,np.maximum(high,idle),high);n=int(np.sum((low!=aa)|(high!=bb)))
        if n:self._v73_note('rx_eta_pre_rooms',n)
        return aa,bb,False
    def _v73_plan_targets(self,baseline,now,soon,people,low,high,current,idle):
        a,b=super()._v73_plan_targets(baseline,now,soon,people,low,high,current,idle)
        if not (self._dayrx_ready(baseline) and now and not self._dayrx_seen):return a,b
        delay=self._dayrx_wait_deadline(baseline)
        if delay is None:return a,b
        a,b=a.copy(),b.copy();cnt=0
        for u,o in zip(baseline.ahus,self.ctx_outdoor):
            sl=self.slices[id(u)];m=self._dayrx_waitroom(baseline,o,current[sl],idle[sl],sl,delay)
            if m is None:continue
            aa=np.where(m,np.minimum(a[sl],idle[sl]),a[sl]);bb=np.where(m,np.maximum(b[sl],idle[sl]),b[sl]);cnt+=int(np.sum((a[sl]!=aa)|(b[sl]!=bb)));a[sl]=aa;b[sl]=bb
        if cnt:self._v73_note('rx_eta_post_rooms',cnt)
        return a,b
