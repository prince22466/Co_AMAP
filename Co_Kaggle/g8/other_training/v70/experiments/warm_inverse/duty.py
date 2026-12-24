# V70 research, causal steady-heat-load compressor pulse envelope.
class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def reset(self):
        super().reset()
        self._duty_load=None

    def apply(self,baseline,obs,nominal):
        result=super().apply(baseline,obs,nominal)
        r=self.response
        if r is not None and r.material_forecast is not None and self.baseline is baseline:
            current,idle=r.material_forecast
            rate=idle-current
            if self._duty_load is None or self._duty_load.shape!=rate.shape:self._duty_load=rate.copy()
            else:
                # Thermal identification already estimated each local time constant, reuse it
                # as the rate estimate's memory rather than choosing a climate-specific gain.
                self._duty_load[:]=r.memory*self._duty_load+(1.-r.memory)*rate
        return result

    def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
        air0,int0,vl0=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
        if (flush_only or self.response is None or self._duty_load is None or
            not self.ctx_now or not self.ctx_soon or self.ctx_empty or self.ctx_eod_off or
            not discrete[unit["run"]] or np.any(vl0) or np.any(demand>0) or not np.any(demand<0)):
            return air0,int0,vl0
        sl=self.slices[id(unit)]
        g=self.response.gain[sl];idle=low-g*lower
        active=~((low<self.baseline.comfort[0]-.5)&(high>self.baseline.comfort[1]+.5))
        real_low,real_hi=self.baseline.comfort
        a,b=self._emergency_risk(current,idle,active,real_low,real_hi,True)
        ret=float(current@self.areas[id(unit)])
        # Only paid pure-cooling: never replace emergency, morning flushing, free cooling or reheat.
        sat0=295+10*float(continuous[unit['supply']]);rec=.5*(1+float(continuous[unit['recirc']]))
        mix=rec*ret+(1-rec)*outside
        if a or b or outside<ret or sat0>=mix or np.any(g<=0):return air0,int0,vl0
        limits=self._running_limits()
        peak=limits.min_peak if limits else 1.; floor=limits.min_damper if limits else .10
        x0=(idle+g*int0)/(1+g*air0)
        sig=self.response.sigma[sl]
        # Forecast range: recent free drift plus causally estimated one-step model residual.
        # Do not bank cold in rooms that are cooling passively. Use a room's service floor.
        rate=np.maximum(0.,self._duty_load[sl])
        if not np.any(rate>0):return air0,int0,vl0
        hi=high; lo=np.maximum(low,real_low)
        N=self.horizon
        ns=np.arange(1,N+1)[:,None]
        target=np.minimum(x0,np.maximum(lo+sig,hi-(ns-1)*rate))
        supply=min(285.,mix)
        q=np.maximum(0.,(idle-target)/g)
        flows=q/np.maximum(target-supply,1.e-6)/self.AIR
        dm=np.clip(flows/peak,floor,1.)
        air=self.AIR*peak*dm
        xx=(idle+g*air*supply)/(1+g*air)
        cap=self.hvac_id.get_ahu_max_flow(self._cur_ahu_idx) if self.hvac_id is not None else self.MAX_FLOW_M3_S
        feas=(air.sum(axis=1)<=cap*self.AIR_RHO_CP)&(xx>=lo+sig).all(axis=1)&(xx<=x0+1.e-7).all(axis=1)
        if not feas.any():return air0,int0,vl0
        def coverage(x):
            # Cost per projected episode of cooling service, not just cost of first command.
            return np.minimum(N,1.+np.min(np.where(rate>1.e-8,np.maximum(0,hi-x)/np.maximum(1.e-8,rate),N),axis=-1))
        def kw(aa,pk,s):
            return np.sum(aa,axis=-1)*((mix-s)/self.COOL_COP+200*pk**2*(2-rec)/(1000*self.AIR_RHO_CP*self.FAN_EFF))
        peak0=np.sqrt(max(0,5*(float(continuous[unit['pressure']])+1)))
        native=kw(air0,peak0,sat0)/coverage(x0)
        vals=np.where(feas,kw(air,peak,supply)/coverage(xx),np.inf)
        best=np.argmin(vals)
        if vals[best]>=native*(1.-self.min_gain_frac):return air0,int0,vl0
        continuous[unit['supply']]=-1.;continuous[unit['pressure']]=np.clip(.2*peak**2-1,-1,1)
        for z,op in zip(unit['zones'],dm[best]):continuous[z['damper']]=np.clip(2*op-1,-1,1)
        self.decisions['v70_duty']=self.decisions.get('v70_duty',0)+1
        return air[best],air[best]*supply,vl0
