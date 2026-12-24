class ReheatTrim:
    def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
        emerg=self.decisions.get("emergency_tail_safe",0)
        air,itc,valve=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
        sl=self.slices.get(id(unit))
        if (flush_only or sl is None or self.safeq70 is None or not discrete[unit["run"]]
            or emerg!=self.decisions.get("emergency_tail_safe",0) or not np.any(valve>0)
            or not np.isfinite(self.ctx_tank) or not 310<=self.ctx_tank<=350):
            return air,itc,valve
        g=self.response.gain[sl];m=self.response.memory[sl];idle=low-g*lower
        lo,hi=self.baseline.comfort;vacant=(low<lo-.5)&(high>hi+.5)
        cur,fore=self._emergency_risk(current,idle,~vacant,lo,hi,True)
        if cur or fore: return air,itc,valve
        cap=(self.hvac_id.get_ahu_max_flow(self._cur_ahu_idx,emergency=False)
             if self.hvac_id is not None and self._cur_ahu_idx is not None else self.MAX_FLOW_M3_S)
        if np.sum(air)>=cap*self.AIR_RHO_CP:return air,itc,valve
        sat=295.+10.*continuous[unit["supply"]];rec=.5*(1+continuous[unit["recirc"]])
        ret=float(np.dot(self.areas[id(unit)],current));supply=min(sat,rec*ret+(1-rec)*outside)
        mg=self.safeq70[sl]
        # Never lower peak valve on this AHU. All air, ventilation and shared water
        # service remain unchanged at this state, including on an occupied room.
        permitted=(valve>0)&(valve<valve.max())&(current>=lo+mg)&(current<=hi-mg)
        if not permitted.any():return air,itc,valve
        tanklo=self.ctx_tank; tankhi=350.; shell=air*np.maximum(0.,self.DISCHARGE-supply)
        def pred(v,full):
            return air*supply+np.minimum(v*self.WATER*max(0.,full-supply),shell)
        def robust(v):
            # Monotone response, min water temperature for cold guard and max for warm.
            # Coils idle or saturated have no promised savings. No price/score surrogate.
            xl=xh=current;fl=fh=idle;ok=np.ones(len(current),dtype=bool)
            for h,vv in enumerate((v,v,valve),start=2):
                xl,fl=self._advance(xl,fl,g,m,air,pred(vv,tanklo))
                xh,fh=self._advance(xh,fh,g,m,air,pred(vv,tankhi))
                ok&=(xl>=lo+h*mg)&(xh<=hi-h*mg)
            return ok
        # Only trim if native held-service plan itself clears both guards. From a safe
        # incumbent, the upper bound remains satisfied as valve decreases (positive gain/memory).
        permitted&=robust(valve)
        if not permitted.any():return air,itc,valve
        self.support70+=int(permitted.sum())
        a=np.zeros_like(valve);b=valve.copy()
        alloff=robust(a)
        for _ in range(10):
            if np.all(alloff|~permitted):break
            mid=(a+b)*.5;ok=robust(mid);a=np.where(ok,a,mid);b=np.where(ok,mid,b)
        vv=np.where(permitted,np.where(alloff,0.,b),valve)
        # Discard changes with no physical effect at observed water temperature.
        change=(vv<valve)&(pred(vv,tanklo)<pred(valve,tanklo))
        if not change.any():return air,itc,valve
        self.v70_room_count+=int(change.sum())
        return air,np.where(change,pred(vv,350.),itc),np.where(change,vv,valve)
