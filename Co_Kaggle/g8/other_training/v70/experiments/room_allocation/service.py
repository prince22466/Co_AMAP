class AdaptiveBuildingActor(AdaptiveBuildingActor):
    """Room-only coasting. No relaxation of native occupied temperatures; 'return now' gate."""
    def reset(self):
        super().reset()
        self.room_departures=RoomDepartureBelief(); self.last70=None; self.err70=[]; self.tick70=None
        self.safeq70=None; self.vac70=None; self.v70_room_count=0; self.support70=0

    def targets(self, baseline, now, soon, people):
        lo,hi=super().targets(baseline,now,soon,people)
        r=self.response
        self.vac70=self.safeq70=None
        if r is None: return lo,hi
        clock=round(12*self.ctx_hod)%288 if np.isfinite(self.ctx_hod) else None
        # The previous pending-state temperature is now directly observable. Calibrate per-room
        # model mismatch from a trailing observed day, including transitions (no oracle meter).
        if (clock is None or self.tick70 is None or (clock-self.tick70)%288!=1
            or self.last70 is None or len(self.last70)!=len(lo) or not np.isfinite(r.last).all()):
            self.err70=[]
        else:
            err=np.abs(r.last-self.last70)
            self.err70.append(err)
            if len(self.err70)>288:self.err70.pop(0)
        self.tick70=clock
        self.last70=r.prev_current.copy() if r.prev_current is not None else None
        pr=self.room_departures.step(self,now,people,room_f(self,now,people),V70_DEPARTURE_MODEL)
        if now and people>0 and self.departures is not None and len(self.err70)>=19 and np.any(pr>V70_VACANCY_Q):
            # Nearest rank finite-sample quantile. Stationarity is not assumed guaranteed:
            # combine with observed online drift scale and test guard in closed loop.
            e=np.asarray(self.err70);i=min(len(e)-1,int(np.ceil(.95*(len(e)+1)))-1)
            self.safeq70=np.maximum(r.sigma,np.partition(e,i,axis=0)[i])
            self.vac70=pr>V70_VACANCY_Q
        return lo,hi  # independently inferred vacancy does NOT change stock AHU/recovery menus

    def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
        before=self.decisions.get("emergency_tail_safe",0)
        air,itc,valve=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
        sl=self.slices.get(id(unit))
        if (flush_only or sl is None or self.vac70 is None or not np.any(self.vac70[sl])
                or not discrete[unit["run"]] or before!=self.decisions.get("emergency_tail_safe",0)):
            return air,itc,valve
        g=self.response.gain[sl];m=self.response.memory[sl];idle=low-g*lower
        lo,hi=self.baseline.comfort
        vacant=(low<lo-.5)&(high>hi+.5)
        cur,fore=self._emergency_risk(current,idle,~vacant,lo,hi,True)
        cmd_peak=np.sqrt(5*(continuous[unit["pressure"]]+1))
        if cur or fore or not cmd_peak>0: return air,itc,valve
        cap=(self.hvac_id.get_ahu_max_flow(self._cur_ahu_idx,emergency=False)
             if self.hvac_id is not None and self._cur_ahu_idx is not None else self.MAX_FLOW_M3_S)
        if np.sum(air)>=cap*self.AIR_RHO_CP: return air,itc,valve
        sat=295.+10.*continuous[unit["supply"]]; recirc=.5*(1+continuous[unit["recirc"]])
        ret=float(np.dot(self.areas[id(unit)],current));mix=recirc*ret+(1-recirc)*outside
        supply=min(mix,sat); floor=self.hvac_id.min_damper if self.hvac_id is not None else .10
        a1=air.copy();v1=valve.copy()
        cold=(valve==0)&(sat<mix)&(supply<current)
        # Native occupied rooms retain their original airflow, and native AHU cap is slack.
        a1[cold]=np.minimum(air[cold],self.AIR*cmd_peak*floor)
        # Never change this AHU's peak water flow, so building-wide pump service is preserved.
        # Leave damper unchanged when turning off reheat: separate water action from air.
        heat=(valve>0)&(valve<np.max(valve))
        v1[heat]=0.
        cheaper=(a1<air)|(v1<valve)
        mg=self.safeq70[sl]
        keep=self.vac70[sl]&cheaper&(current>=lo+mg)&(current<=hi-mg)
        self.support70+=int((self.vac70[sl]&cheaper).sum())
        if not keep.any():return air,itc,valve
        i1=np.where(heat|cold,a1*supply,itc)
        # At time of the next visible observation a newly commanded restoration may not yet
        # affect sensors. Conservatively hold the energy-saving action twice, then test one
        # original-service tick. Occupied band applies to all of them even before any arrival.
        x,f=current,idle
        for h,(a,b) in enumerate(((a1,i1),(a1,i1),(air,itc)),start=2):
            x,f=self._advance(x,f,g,m,a,b)
            keep&=(x>=lo+h*mg)&(x<=hi-h*mg)
        if not keep.any():return air,itc,valve
        self.v70_room_count+=int(keep.sum())
        for j in np.flatnonzero(keep&cold):
            continuous[unit["zones"][j]["damper"]]=float(np.clip(2*a1[j]/(self.AIR*cmd_peak)-1.,-1.,1.))
        return np.where(keep,a1,air),np.where(keep,i1,itc),np.where(keep,v1,valve)
