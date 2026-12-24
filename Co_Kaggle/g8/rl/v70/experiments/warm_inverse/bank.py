# V70 experimental: only compressor-free pre-cooling for rooms with a learned recurring cooling load.
class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def reset(self):
        super().reset()
        self._bank_sums=None
        self._bank_count=None
        self._bank_last=None

    def apply(self,baseline,obs,nominal):
        res=super().apply(baseline,obs,nominal)
        if self.baseline is not baseline or self.response is None or self.ctx_outdoor is None:
            return res
        now=self.ctx_hod
        if not math.isfinite(now) or not self.ctx_weekday or self.holiday_mode:
            return res
        r=self.response
        if r.material_forecast is None or not np.isfinite(r.last).all():
            return res
        current,idle=r.material_forecast
        step=int(round(now*12))%288
        if self._bank_sums is None:
            self._bank_sums=np.zeros((288,len(current)));self._bank_count=np.zeros(288,dtype=int)
        # Last day's public control/state contains an empirical cooling-duty profile, no weather ID.
        before=self._bank_sums; count=self._bank_count
        air_int,cond=r.pending
        last_net=(air_int-cond*current).copy()
        p=list(baseline.ahus)
        # The slab residence estimates how far ahead stored sensible cooling may remain useful.
        horizon=min(287,int(math.ceil(1./r.SLAB_ALPHA)))
        future=(step+np.arange(1,horizon+1))%288
        known=count[future]>0
        if known.any() and (self.ctx_now or self.ctx_soon or
                (self.weekday_recovery_hours is not None and 0<self.weekday_recovery_hours<=horizon/12)):
            elapsed=np.arange(1,horizon+1,dtype=float)[known,None]
            decay=np.exp(-elapsed*(r.SLAB_ALPHA+r.ua_env[None,:]))
            signed_mean=before[future[known]]/count[future[known],None]
            # Do not bank cold against a demonstrated heating load in that room.
            reserve=np.maximum(0,(signed_mean*decay).sum(axis=0))
            lo,hi=baseline.comfort
            for i,unit in enumerate(p):
                if res["discrete_action"][unit["run"]]: continue
                sl=self.slices[id(unit)]
                outdoor=self.ctx_outdoor[i]
                if not np.isfinite(outdoor) or outdoor>=305 or not np.any(reserve[sl]>0): continue
                # Free cooling requires *no* compressor, no heat, and sufficient capacity
                # to pay for the fan based on measured future sensible cooling demand.
                gain=r.gain[sl];T=idle[sl]
                target=np.maximum(lo+r.sigma[sl],T-gain*reserve[sl])
                lim=self._running_limits(); peak=lim.min_peak if lim else 1.
                dmmin=lim.min_damper if lim else .10
                gap=target-outdoor
                needed=np.where((reserve[sl]>0)&(gap>0), (T-target)/np.maximum(1e-8,gain*gap),0)
                dm=np.clip(needed/(self.AIR*peak),dmmin,1.)
                air=self.AIR*peak*dm
                after=(T+gain*air*outdoor)/(1.+gain*air)
                if (after<lo+r.sigma[sl]).any() or (after>T).any():continue
                fan=air.sum()/self.AIR_RHO_CP*2*200*peak**2/(1000*self.FAN_EFF)
                available=np.minimum(reserve[sl],np.maximum(0,air*(after-outdoor)))
                if available.sum()/self.COOL_COP<=fan:continue
                idx=unit['run'];res["discrete_action"][idx]=1
                c=res["continuous_action"];c[unit['supply']]=1.;c[unit['pressure']]=np.clip(.2*peak**2-1,-1,1);c[unit['recirc']]=-1.
                for z,opening in zip(unit['zones'],dm):c[z['damper']]=np.clip(2*opening-1,-1,1)
                cond[sl]=air;air_int[sl]=air*outdoor
                if self.prev_ahu_cmd_flow is not None: self.prev_ahu_cmd_flow[i]=air.sum()/self.AIR_RHO_CP
                self.decisions['v70_passive_bank']=self.decisions.get('v70_passive_bank',0)+1
        # Factual compressor cooling (positive), delivered reheat (negative), and zeros; only
        # normal V68 actions teach need, never use our newly introduced extra cooling as its own target.
        compressor=np.zeros_like(current)
        for i,unit in enumerate(p):
            sl=self.slices[id(unit)];c=res['continuous_action']
            sat=295+10*float(c[unit['supply']]);rec=.5*(1+float(c[unit['recirc']]))
            mix=rec*float(current[sl]@self.areas[id(unit)])+(1-rec)*self.ctx_outdoor[i]
            if sat<mix and self.ctx_now and not self.ctx_empty:compressor[sl]=np.maximum(0,-last_net[sl])
        self._bank_sums[step]+=compressor-np.maximum(last_net,0);count[step]+=1
        return res
