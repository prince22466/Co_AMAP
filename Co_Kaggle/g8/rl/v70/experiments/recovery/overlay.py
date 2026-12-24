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
        # Evaluate vectorized first-duty alternatives followed by max heat.
        duty=np.linspace(0,1,7)[:,None]
        T=np.broadcast_to(current,(len(duty),len(g))).copy()
        delta=np.broadcast_to(current-r.last[sl],T.shape).copy()
        q=np.broadcast_to(qprev,T.shape).copy()
        S=np.broadcast_to(s,T.shape).copy()
        for j in range(H):
            aj=(duty if j==0 else 1.)*a
            oldq=q
            free_delta=mem*delta+(sustain-gain)*oldq+env*(outside-T)+slab*(S-T)+intercept
            nxt=(T+free_delta+gain*aj*self.DISCHARGE)/(1.+gain*aj)
            q=aj*(self.DISCHARGE-nxt); delta=nxt-T; T=nxt; S+=r.SLAB_ALPHA*(T-S)
            if j==0:first=T.copy()
        # If target unreachable, saturate; if safely feasible after coasting,
        # postpone recovery only while preserving the original setback floor.
        meets=T>=goal[None,:]; j=np.where(meets.any(axis=0),meets.argmax(axis=0),len(duty)-1)
        need=np.minimum(goal,first[j,np.arange(len(g))])
        need=np.minimum(np.maximum(need,low-18.),goal)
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
