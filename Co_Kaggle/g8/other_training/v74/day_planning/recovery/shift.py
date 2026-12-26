class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def _dayrx_slack(self):
        if self._dayrx_seen or self._dayrx_tick is None:return None
        slot=self._dayrx_tick%288
        if self._dayrx_length!=slot+1:return None
        ds=[v for d,v in self._dayrx_runs if (d<5)==(self._dayrx_tick//288<5)][-5:]
        if len(ds)<2 or any(x is None for x in ds):return None
        return float(min(ds)-2-np.max(np.abs(np.diff(ds)))-slot)
    def _dayrx_allow_coast(self,baseline,outside,cur,idle,sl,delay):
        if delay is None or delay<3:return False
        lo,hi=baseline.comfort
        # The same 1.5/2K active emergency boundaries as the parent. Tightest hot threshold used.
        ok=(cur>lo-2)&(cur<hi+1.5)&(idle>lo-2)&(idle<hi+1.5)
        if not ok.all():return False
        roomCI=self._dayrx_coast(outside,cur,idle,sl,int(min(6,delay-1)))
        if roomCI is None:return False
        l,u=roomCI
        if np.any(l<lo-2) or np.any(u>hi+1.5):return False
        # Shared-flow limit and bounded slow recovery from parent's active thermal model. 
        # Use the lower native rate floor (.25 K/step) rather than assuming high capacity.
        # Save two steps for measurement/actuation lag. For short delays evaluate only one-step coasting.
        room_slack=max(0.,delay-min(6,delay-1)-2.)
        return bool(np.all(np.maximum(lo-l,u-hi) < .25*room_slack))
    def _pre_recovery_targets(self,outside,current,idle,sl,baseline):
        rec=super()._pre_recovery_targets(outside,current,idle,sl,baseline)
        if (rec is not None and not rec[2] and self._dayrx_ready(baseline)
                and self._dayrx_allow_coast(baseline,outside,current,idle,sl,self._dayrx_slack())):
            self._v73_note('rx_shift_pre');return None
        return rec
    def _v73_plan_targets(self,baseline,now,soon,people,low,high,current,idle):
        a,b=super()._v73_plan_targets(baseline,now,soon,people,low,high,current,idle)
        if not (self._dayrx_ready(baseline) and now and not self._dayrx_seen):return a,b
        delay=self._dayrx_slack()
        if delay is None:return a,b
        a,b=a.copy(),b.copy();n=0
        for u,outside in zip(baseline.ahus,self.ctx_outdoor):
            sl=self.slices[id(u)]
            if self._dayrx_allow_coast(baseline,outside,current[sl],idle[sl],sl,delay):
                aa=np.minimum(a[sl],idle[sl]);bb=np.maximum(b[sl],idle[sl])
                n+=int(np.sum((aa!=a[sl])|(bb!=b[sl])));a[sl]=aa;b[sl]=bb
        if n:self._v73_note('rx_shift_post_rooms',n)
        return a,b
