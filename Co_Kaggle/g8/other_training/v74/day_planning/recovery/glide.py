class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def _dglide(self,low,high,baseline,outside,cur,idle,sl,delay):
        if delay is None or delay<5:return low,high,0
        lo,hi=baseline.comfort
        # Public native severe occupied comfort cliff, NOT a permission to ignore occupied rooms.
        # Always provide earlier service when room's own future passive distribution has little slack.
        h=int(min(6,delay-3));ci=self._dayrx_coast(outside,cur,idle,sl,h)
        if ci is None:return low,high,0
        allowed=min(5.,.25*max(0.,delay-h-2.))
        if allowed<=0:return low,high,0
        wl,wh=ci;safe=np.isfinite(cur)&np.isfinite(idle)&(cur>lo-5)&(cur<hi+5)&(idle>lo-5)&(idle<hi+5)
        cs=safe&(wl>=lo-allowed)&(wh<=hi+allowed)
        a=np.where(cs,np.minimum(low,np.maximum(lo-allowed,idle)),low)
        b=np.where(cs,np.maximum(high,np.minimum(hi+allowed,idle)),high)
        return a,b,int(np.sum((low!=a)|(high!=b)))
    def _pre_recovery_targets(self,outside,current,idle,sl,baseline):
        rec=super()._pre_recovery_targets(outside,current,idle,sl,baseline)
        if rec is None or rec[2] or not self._dayrx_ready(baseline):return rec
        a,b,n=self._dglide(rec[0],rec[1],baseline,outside,current,idle,sl,self._dayrx_slack())
        if n:self._v73_note('rx_glide_pre_rooms',n)
        return a,b,False
    def _v73_plan_targets(self,baseline,now,soon,people,low,high,current,idle):
        a,b=super()._v73_plan_targets(baseline,now,soon,people,low,high,current,idle)
        if not (self._dayrx_ready(baseline) and now and not self._dayrx_seen):return a,b
        delay=self._dayrx_slack()
        if delay is None:return a,b
        a,b=a.copy(),b.copy();cnt=0
        for u,o in zip(baseline.ahus,self.ctx_outdoor):
            sl=self.slices[id(u)];aa,bb,n=self._dglide(a[sl],b[sl],baseline,o,current[sl],idle[sl],sl,delay);a[sl]=aa;b[sl]=bb;cnt+=n
        if cnt:self._v73_note('rx_glide_post_rooms',cnt)
        return a,b
