class AdaptiveBuildingActor(AdaptiveBuildingActor):
    """Add the inverse-thermal-response head of an explicit heat-then-coast plan.

    Solve all zones of one AHU jointly. The two forecast corners are left to
    V68's original scorer/guard; no layout or city-specific parameters.
    """
    def _build_candidates(self, outside, returning, current, idle, gain, low, high,
                          real_low, real_high, demand, lower, vacant):
        self._v70_duration = None
        self._v70_selected = None
        native = super()._build_candidates(outside, returning, current, idle, gain,
                                            low, high, real_low, real_high, demand, lower, vacant)
        if self._running_limits() is not None:return native # parent projection would replace pulse valves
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
            # Keep the design outdoor-air volume over H ticks for every active room,
            # even if the fan will run only on the first tick. For default/legal
            # recirculation this requires H times the ordinary running minimum.
            min_air=H*self.AIR*mp*floor
            ar_req=np.maximum(ar_req,np.where(vacant,0.,min_air))
            pk=max(pk,float(np.max(ar_req))/self.AIR)
            if pk>np.sqrt(10.):break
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
        self.decisions["v70_eligible"]=self.decisions.get("v70_eligible",0)+1
        if not data[0]:return native
        self.decisions["v70_pulses"]=self.decisions.get("v70_pulses",0)+len(data[0])
        self._v70_duration = len(native[0]), np.asarray([int(label.split("_")[-1]) for label in data[7]],dtype=float)
        # Preserve original rows (especially row zero) and original scorer.
        return (*[np.concatenate([old,np.asarray(add,dtype=np.asarray(old).dtype)],axis=0)
                  for old,add in zip(native[:7],data[:7])],native[7]+data[7])

    def _rollout_score(self, run, sat, rec, peak, air, valves, outdoor, weights_area,
                       current, idle, gain, mem, real_low, real_high, L, U, margin, vacant,
                       we, wg, occ, te, tg, ts, sl, forecast_risk):
        native=super()._rollout_score(run,sat,rec,peak,air,valves,outdoor,weights_area,
                  current,idle,gain,mem,real_low,real_high,L,U,margin,vacant,
                  we,wg,occ,te,tg,ts,sl,forecast_risk)
        if self._v70_duration is None or forecast_risk or not np.isfinite(native[0]):
            return native
        first, period=self._v70_duration
        valid=np.isfinite(native)
        old=int(np.argmin(native[:first]))
        if old!=0 and (not np.isfinite(native[old]) or native[old]>=native[0]*(1.-self.min_gain_frac)-1e-8):
            old=0
        if not run[old]:return native[:]
        returning=current@weights_area
        # Compare *different first-action operating durations*. P10 and the
        # other native rows can coast too; estimate their supported coasts
        # under the same V68 autoregressive dynamics (each row, both corners).
        total_air=np.sum(air,axis=1); all_cost=[]; all_duration=[]
        for shift in (-.25,.25):
            supply=np.minimum(sat,rec*(returning+shift)+(1-rec)*outdoor)
            tank=min(350.,self.ctx_tank+self.hvac_id.boiler_heat_rate)
            water=np.minimum(valves*self.WATER*np.maximum(0.,tank-supply[:,None]),
                         air*np.maximum(0.,np.minimum(tank,self.DISCHARGE)-supply[:,None]))
            gas=water.sum(axis=1)
            elec=total_air*(200./(1000.*self.FAN_EFF*self.AIR_RHO_CP))*peak**2*(2.-rec)
            elec+=((0.108*np.sqrt(20.)/3600.)*(2000./.98))*valves.sum(axis=1)*np.max(valves,axis=1)**2
            elec+=np.maximum(0.,rec*(returning+shift)+(1.-rec)*outdoor-supply)*total_air/self.COOL_COP
            all_cost.append(we[0]*elec+wg[0]*gas)
            next_x=(idle+gain*(air*supply[:,None]+water))/(1.+gain*air)
            # Zero margin is not acceptance of zero comfort protection: the
            # inherited scorer still screens the current action for BOTH corners.
            safe_low=np.where(vacant,L,real_low);safe_hi=np.where(vacant,U,real_high)
            floor_err=np.maximum(0.,np.maximum(safe_low-next_x,next_x-safe_hi))
            valid&=np.all(floor_err<=floor_err[old]+1e-8,axis=1)
            x=next_x;f=idle+mem*(x-current[None,:]);duration=np.ones(len(run));alive=np.ones(len(run),dtype=bool)
            for h in range(1,self.horizon):
                if not occ[h]: break
                alive &= np.all((f>=safe_low)&(f<=safe_hi),axis=1)
                duration+=alive
                f,x=f+mem*(f-x),f
            all_duration.append(duration)
        per_step=np.max(all_cost,axis=0)/np.min(all_duration,axis=0)
        self.decisions['v70_validpulses']=self.decisions.get('v70_validpulses',0)+int(np.sum(valid[first:]))
        # Never seek more idle intervals than the delivered outdoor-air budget pays for.
        if np.any(~vacant):
            min_air=self.AIR*self.hvac_id.min_peak*self.hvac_id.min_damper
            credit=np.maximum(1.,np.floor(np.min(air[:,~vacant],axis=1)/max(1e-8,min_air)+1e-6))
            for v in all_duration:np.minimum(v,credit,out=v)
            per_step=np.max(all_cost,axis=0)/np.min(all_duration,axis=0)
        if not np.any(valid[first:]):return native
        alt=first+int(np.argmin(np.where(valid[first:],per_step[first:],np.inf)))
        if per_step[alt] < (1.-self.min_gain_frac)*per_step[old] and min(d[alt] for d in all_duration)>min(d[old] for d in all_duration):
            self._v70_selected=alt
            self.decisions['v70_prefer']=self.decisions.get('v70_prefer',0)+1
        return native

    def reset(self):
        super().reset()
        self._v70_commits={}

    def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
        # A paid heat pulse carries a time-limited, unit-specific credit. Always
        # monitor new public readings: an emergency or drift outside the certified
        # comfort envelope aborts the plan rather than disabling equipment blindly.
        key=id(unit);sl=self.slices.get(key);st=self.response.steps
        deadline=self._v70_commits.get(key,-1)
        if deadline>=st and sl is not None and not flush_only and self.ctx_now and self.ctx_soon and self.ctx_people>0:
            idle=low-self.response.gain[sl]*lower
            lo,hi=self.baseline.comfort
            vac=(low<lo-.5)&(high>hi+.5)
            minT=np.where(vac,low,lo);maxT=np.where(vac,high,hi)
            # Residual uncertainty comes from this building's online model, with the
            # same return/drift perturbation floor as the incumbent rollout.
            uncertainty=np.maximum(.02,self.response.sigma[sl])
            if np.all((current>=minT)&(current<=maxT)&(idle-uncertainty>=minT)&(idle+uncertainty<=maxT)):
                self.decisions['coast_commit_off']=self.decisions.get('coast_commit_off',0)+1
                zero=np.zeros_like(current)
                return zero,zero,zero
            self.decisions['coast_commit_abort']=self.decisions.get('coast_commit_abort',0)+1
        self._v70_commits.pop(key,None)
        self._v70_enrol=None
        air,inc,vl=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
        if self._v70_enrol is not None:
            self._v70_commits[key]=st+self._v70_enrol-1
        return air,inc,vl
