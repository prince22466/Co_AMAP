class AdaptiveBuildingActor(AdaptiveBuildingActor):
    """Online constrained room-reachability model for unoccupied cold recovery.

    Learn room-specific incremental autoregression on delivered net heat changes,
    sustained thermal input and slowly evolving slab/exterior temperatures. An
    exponentially discounted, prior-regularized fit is local to this episode.
    Solve for a feasible first heat input such that the scheduled comfort band
    remains reachable under physically capped subsequent heat. Commands, MPC,
    emergency handling and all occupied actions remain the unmodified V68.
    """
    def reset(self):
        super().reset()
        self._jr_prev=None
        self._jr_gram=self._jr_rhs=self._jr_n=self._jr_qn=None
        self._jr_tick=None
        self._jr_helpt=0

    def apply(self,b,obs,nominal):
        result=super().apply(b,obs,nominal)
        r=self.response
        if r is None or self.baseline is not b or self.ctx_outdoor is None:
            self._jr_prev=None
            return result
        n=len(r.last);T=r.last.copy();Q=r.last_power.copy();dT=r.last_delta.copy()
        O=np.empty(n)
        for i,u in enumerate(b.ahus): O[self.slices[id(u)]]=self.ctx_outdoor[i]
        hod,dow=self._decode_time(b,obs)
        t=(round(12*hod)%288+288*dow) if dow is not None and math.isfinite(hod) else None
        prev=self._jr_prev
        if prev is not None and t is not None and self._jr_tick is not None and (t-self._jr_tick)%(7*288)==1:
            T0,Q0,dT0,O0,S0,occ=prev
            X=np.stack([dT0,(Q-Q0)/5,Q0/5,(O0-T0)/25,(S0-T0)/5,
                        np.ones(n),np.full(n,occ)],axis=1)
            ok=np.isfinite(X).all(axis=1)&np.isfinite(dT)&(np.abs(dT)<4.0)
            X=np.where(ok[:,None],X,0)
            if self._jr_gram is None:
                self._jr_gram=np.zeros((n,7,7));self._jr_rhs=np.zeros((n,7))
                self._jr_n=np.zeros(n);self._jr_qn=np.zeros(n)
            decay=0.5**(1.0/(288*3))
            self._jr_gram=self._jr_gram*decay+X[:,:,None]*X[:,None,:]
            self._jr_rhs=self._jr_rhs*decay+X*np.where(ok,dT,0)[:,None]
            self._jr_n=self._jr_n*decay+ok
            self._jr_qn=self._jr_qn*decay+ok*(np.abs(Q-Q0)>0.3)
        self._jr_prev=(T,Q,dT,O,r.slab_temp.copy(),float(bool(self.ctx_now and self.ctx_people>0)))
        self._jr_tick=t
        return result

    def _jr_low(self,sl,current,idle,outside,hrs,low,native):
        if (self._jr_gram is None or not 0.<hrs<=3. or self.ctx_people!=0 or
            not np.isfinite(outside) or outside>=low or self.ctx_tank<310 or
            not np.isfinite(self.ctx_tank) or self.holiday_mode):return native
        H=max(1,int(round(hrs*12))-1);r=self.response
        # Model only cold rooms with previously observed heat/dose variations.
        elig=(self._jr_n[sl]>=36)&(self._jr_qn[sl]>=5)&(current<low)
        if not np.any(elig):return native
        g=r.gain[sl];m=r.memory[sl];s=r.slab_temp[sl]
        prior=np.stack([m,5*g,np.zeros_like(g),25*r.ua_env[sl],5*r.slab_coupling[sl],
                        np.zeros_like(g),np.zeros_like(g)],axis=1)
        reg=np.array([2.,1.,1.,4.,4.,4.,4.])
        A=self._jr_gram[sl]+np.diag(reg)
        B=self._jr_rhs[sl]+reg[None,:]*prior
        try: theta=np.linalg.solve(A,B[:,:,None])[:,:,0].T
        except np.linalg.LinAlgError:return native
        mem=np.clip(theta[0],0.05,0.92); gain=np.clip(theta[1]/5,.07,1.3)
        sustain=np.clip(theta[2]/5,0.,gain)
        env=np.clip(theta[3]/25.,0.,.04); slab=np.clip(theta[4]/5.,0.,.18)
        intercept=np.clip(theta[5],-.4,.4)
        goal=low+np.clip(self.base_margin+self.sigma_mult*r.sigma[sl],0.,.10)
        unit=next((u for u in self.baseline.ahus if self.slices[id(u)]==sl),None)
        if unit is None:return native
        i=self._ahu_index(unit)
        # Feasible maximum all-room heat flow, respecting coil and duct.
        ret=current@self.areas[id(unit)]
        sup=min(305.,self.hvac_id.max_recirc*ret+(1-self.hvac_id.max_recirc)*outside)
        tank=self.hvac_id.estimate_next_tank(self.ctx_tank,self.instant_boiler)
        coeff=self.WATER*max(0.,tank-sup)/max(1.,self.DISCHARGE-sup)
        a=min(self.AIR*1.6,self.hvac_id.get_ahu_max_flow(i)*self.AIR_RHO_CP/len(g),coeff)
        if a<=0:return native
        I,air=r.observed
        qprev=I[sl]-air[sl]*current
        # Joint on/off and room allocation shooting. Compare explicit latest
        # start times and a paced recovery using the same fitted dynamics.
        # All choices come from the remaining public schedule; after opening
        # model exactly twelve 5-minute thermostat feedback steps to price the
        # physical rebound, rather than a scalar terminal multiplier.
        starts=np.unique(np.rint(np.linspace(0,H,min(H+1,13))).astype(int))
        starts=np.tile(starts,2)[:,None]
        paced=(np.arange(len(starts))>=len(starts)//2)[:,None]
        shape=(len(starts),len(g));T=np.broadcast_to(current,shape).copy()
        delta=np.broadcast_to(current-r.last[sl],shape).copy()
        q=np.broadcast_to(qprev,shape).copy();S=np.broadcast_to(s,shape).copy()
        hi=float(self.baseline.comfort[1])
        energy=np.zeros(len(T));carbon=np.zeros(len(T))
        peakrisk=np.zeros(shape);netrisk=np.zeros(shape)
        gfloor=self.hvac_id.min_damper*self.AIR*self.hvac_id.min_peak
        cap_ahu=self.hvac_id.get_ahu_max_flow(i)*self.AIR_RHO_CP
        weights=self._elec_gas_weights((np.floor(self.ctx_hod+np.arange(H+12)/12)%24).astype(int),self.ctx_weekday)
        for j in range(H+12):
            ret=T@self.areas[id(unit)]
            supply=np.minimum(305.,self.hvac_id.max_recirc*ret+(1.-self.hvac_id.max_recirc)*outside)[:,None]
            coil=self.WATER*np.maximum(0.,tank-supply)
            amax=np.minimum(self.AIR*1.6,coil/np.maximum(1.,self.DISCHARGE-supply))
            active=(j>=starts)
            lower=np.where(paced&(j<H),T+np.maximum(0.,goal-T)/max(1,H-j),goal[None,:])
            lower=np.where(active,lower,low-18.)
            free=T+mem*delta+(sustain-gain)*q+env*(outside-T)+slab*(S-T)+intercept
            want=np.maximum(0.,(lower-free)/gain)
            on=np.any(want>.06,axis=1)[:,None]
            ac=np.where(on,np.clip(want/np.maximum(1.,self.DISCHARGE-lower),gfloor,amax),0.)
            ac*=np.minimum(1.,cap_ahu/np.maximum(1e-8,ac.sum(axis=1,keepdims=True)))
            reheat=np.clip((lower-free)/gain+ac*(lower-supply),0.,np.minimum(coil,ac*(self.DISCHARGE-supply)))
            nxt=(free+gain*(ac*supply+reheat))/(1.+gain*ac)
            if j==0:
                first_q=np.maximum(0.,ac*(supply-nxt)+reheat).copy()
            q=ac*(supply-nxt)+reheat;delta=nxt-T;T=nxt;S+=r.SLAB_ALPHA*(T-S)
            elec=(ac.sum(axis=1)/self.AIR_RHO_CP)*200./1000./self.FAN_EFF*(2.-self.hvac_id.max_recirc)
            energy+=weights[0][j]*elec+weights[1][j]*reheat.sum(axis=1)
            if j>=H-1:
                risk=np.maximum(np.maximum(0.,low-T),T-hi)
                peakrisk=np.maximum(peakrisk,risk);netrisk+=risk
        # Constraint is per room; do not cancel one vulnerable room with the
        # gains elsewhere. If all trajectories have a shortfall, prioritize the
        # achievable room-risk frontier, then price the surviving choices.
        tol=np.maximum(.015,r.sigma[sl])
        excess=np.maximum(0.,peakrisk-peakrisk.min(axis=0)-tol)
        agg=np.max(excess,axis=1)
        keep=agg<=agg.min()+1e-7
        idx=int(np.argmin(np.where(keep,energy,np.inf)))
        need=np.clip(idle+g*first_q[idx],low-18.,goal)
        ok=elig&np.isfinite(need)
        result=np.where(ok,need,native)
        if np.any(np.abs(result-native)>1e-6):self._jr_helpt+=1
        return result

    def _night_setback_band(self,b,low,high):
        lo,hi=super()._night_setback_band(b,low,high)
        h=self.hours_until_next_occupancy
        if h is None:h=self.weekday_recovery_hours
        if h is None or not 1<h<=3 or self.ctx_now or self.ctx_soon:return lo,hi
        r=self.response
        if r is None or r.material_forecast is None:return lo,hi
        cur,idle=r.material_forecast;ans=lo.copy()
        for i,u in enumerate(b.ahus):
            sl=self.slices[id(u)];ans[sl]=np.maximum(lo[sl],self._jr_low(sl,cur[sl],idle[sl],self.ctx_outdoor[i],h,low,lo[sl]))
        return ans,hi

    def _pre_recovery_targets(self,outside,current,idle,sl,b):
        base=super()._pre_recovery_targets(outside,current,idle,sl,b)
        h=self.hours_until_next_occupancy
        if h is None and np.isfinite(self.ctx_hod):h=b.morning-self.ctx_hod
        if h is None or not 0<h<=1 or (base is not None and base[2]):return base
        if base is None:
            low=np.minimum(idle,current)-.01; hi=np.maximum(idle,current)+.01
        else:low,hi,_=base
        new=self._jr_low(sl,current,idle,outside,h,b.comfort[0],low)
        if np.array_equal(new,low):return base
        # Don't cancel unrelated cooling when a heat-only correction occurs.
        return new,np.maximum(new,hi),False
