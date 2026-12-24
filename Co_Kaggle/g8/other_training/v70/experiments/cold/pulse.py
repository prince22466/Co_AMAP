class AdaptiveBuildingActor(AdaptiveBuildingActor):
    """Add the inverse-thermal-response head of an explicit heat-then-coast plan.

    Solve all zones of one AHU jointly. The two forecast corners are left to
    V68's original scorer/guard; no layout or city-specific parameters.
    """
    def _build_candidates(self, outside, returning, current, idle, gain, low, high,
                          real_low, real_high, demand, lower, vacant):
        native = super()._build_candidates(outside, returning, current, idle, gain,
                                            low, high, real_low, real_high, demand, lower, vacant)
        if not (self.ctx_now and self.ctx_soon and self.ctx_people>0 and
                np.any(demand>0) and np.all(demand>=0) and outside < returning):
            return native
        unit = self.baseline.ahus[self._cur_ahu_idx]
        sl = self.slices[id(unit)]
        memory = self.response.memory[sl]
        hv = self.hvac_id
        floor, mp, rec = (hv.min_damper, hv.min_peak, hv.max_recirc)
        supply = min(305., rec * returning + (1.-rec) * outside)
        tank = self.ctx_tank
        if not (np.isfinite(tank) and 310.<=tank<=350. and tank>supply and self.DISCHARGE>np.max(low)):
            return native
        cap = self.WATER*(tank-supply)
        # Match the planned discharge ceiling, and respect water and airflow
        # capacities, including the coldest simultaneous case.
        therm_limit = np.minimum(self.DISCHARGE,tank)
        ambient_delta=idle-current
        lower_bound = np.where(vacant,low,real_low+np.minimum(self.response.sigma[sl],(high-low)/2.))
        upper_bound = np.where(vacant,high,real_high-np.minimum(self.response.sigma[sl],(high-low)/2.))
        lo=lower_bound.copy()
        repeat=np.ones_like(current)
        free=idle.copy()
        data=[[] for _ in range(8)]
        for H in range(1,self.horizon+1):
            # For a single pulse followed by H-1 coast steps, its effect at H
            # is memory**(H-1) times its *first-step* temperature change.
            lo=np.maximum(lo,idle+(lower_bound-free)/np.maximum(repeat,1.e-6))
            if np.any(lo>upper_bound):break
            need_q=(lo-idle)/gain
            ar_req=np.maximum(0.,need_q)/np.maximum(.001,therm_limit-lo)
            pk=max(mp,float(np.max(ar_req))/self.AIR)
            if pk>np.sqrt(10.) or pk<0:break
            dm=np.clip(ar_req/(self.AIR*pk),floor,1.)
            ar=dm*(self.AIR*pk)
            if np.sum(ar)>hv.get_ahu_max_flow(self._cur_ahu_idx)*self.AIR_RHO_CP:break
            reheat=np.maximum(0.,need_q+ar*(lo-supply))
            if np.any(reheat>cap+1e-6):break
            vl=np.minimum(1.,reheat/cap)
            if H>1:
                for v,vs in zip((True,305.,rec,pk,dm,ar,vl,'heat_coast_'+str(H)),data):
                    vs.append(v)
            repeat=repeat*memory;free=free+repeat*ambient_delta
        if not data[0]:return native
        # Preserve original rows (especially row zero) and original scorer.
        return (*[np.concatenate([old,np.asarray(add,dtype=np.asarray(old).dtype)],axis=0)
                  for old,add in zip(native[:7],data[:7])],native[7]+data[7])
