# V70 research: unequal room pulse size for an equal time-to-coast horizon.
class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def _build_candidates(self, outside, returning, current, idle, gain, low, high,
                          real_low, real_high, demand, lower, vacant):
        native=super()._build_candidates(outside, returning,current,idle,gain,low,high,real_low,real_high,demand,lower,vacant)
        if (not self.ctx_now or not self.ctx_soon or self.ctx_empty or self.ctx_eod_off
                or self._cur_ahu_idx is None or not np.any(demand < 0) or np.any(demand>0)
                or np.any(gain<=0)):
            return native
        unit=self.baseline.ahus[self._cur_ahu_idx];sl=self.slices[id(unit)]
        m=self.response.memory[sl]; drift=idle-current
        if not np.all(np.isfinite(m)) or not np.all((m>=0)&(m<=1)):
            return native
        lim=self._running_limits()
        floor=lim.min_damper if lim else .10
        fan=lim.min_peak if lim else 1.
        maxrec=min(.70,lim.max_recirc) if lim else .70
        mixed=maxrec*returning+(1-maxrec)*outside
        # The lower target and coasting horizon are hard limits, not a city table.
        ts=np.arange(1,self.horizon+1)[:,None]
        decay=m**(ts-1)
        total=np.cumsum(decay,axis=0)
        # Exact response under V68's learnt unforced model: current+sum(m**k)*drift+m**(h-1)*delta.
        delta_upper=np.minimum.accumulate((high-current-total*drift)/np.maximum(1e-8,decay),axis=0)
        target=idle+np.minimum(0.,delta_upper)
        duty=(idle-target)/gain
        # Discard infeasible coast lengths: no room is deliberately cooled below its service floor.
        allowed=(target>=low).all(axis=1)&(duty.max(axis=1)>0)
        if not np.any(allowed):return native
        hi=np.full_like(target,np.inf)
        np.copyto(hi,target-duty/(self.AIR*fan),where=duty>0)
        # Coldest legal supply and warmest feasible supply at minimum fan pressure.
        # These are physics-selected values: with pure cooling electric watts are monotone in
        # mass flow at fixed delivered sensible watts when mixed air is warmer than the room.
        sat=np.concatenate((np.full(len(target),285.),np.clip(hi.min(axis=1),285.,305.)))
        duty=np.tile(duty,(2,1));target=np.tile(target,(2,1));allowed=np.tile(allowed,2)
        rec=np.full_like(sat,maxrec)
        if outside<returning:
            rec=np.clip((sat-outside)/max(1e-10,returning-outside),0,maxrec)
        supply=np.minimum(sat,rec*returning+(1-rec)*outside)
        gap=target-supply[:,None]
        flow=duty/np.maximum(gap,.0001)/self.AIR
        peak=np.maximum(fan,np.max(flow,axis=1))
        allowed&=(peak<=min(1.6,self.MAX_EMERGENCY_FLOW)+1.e-10)&((gap>0)|(duty<=0)).all(axis=1)
        dm=np.clip(flow/peak[:,None],floor,1.)
        air=self.AIR*peak[:,None]*dm
        # Check the damper floor didn't turn a neutral room into an overcooled room.
        predicted=(idle+gain*air*supply[:,None])/(1+gain*air)
        allowed&=(predicted>=low-1e-9).all(axis=1)
        idx=np.flatnonzero(allowed)
        if not len(idx): return native
        run,sats,recircs,peaks,ds,airs,vs,labs=native
        return (np.r_[run,np.ones(len(idx),bool)],np.r_[sats,sat[idx]],np.r_[recircs,rec[idx]],np.r_[peaks,peak[idx]],
                ds+list(dm[idx]),np.vstack((airs,air[idx])),np.vstack((vs,np.zeros_like(air[idx]))),
                labs+["v70_coast_%d_%s"%(1+j%self.horizon,'cold' if j<self.horizon else 'matched') for j in idx])
