# V74 separate causal recovery timing experiment.
class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def reset(self):
        super().reset()
        self._dayrx_tick=None
        self._dayrx_runs=[]
        self._dayrx_seen=False
        self._dayrx_length=0
        self._dayrx_first=None
        self._dayrx_same=[]
    def _dayrx_obs(self, people):
        t=self._v72_call_tick
        if not isinstance(t,(int,np.integer)) or not np.isfinite(people) or people<0:
            self._dayrx_tick=None;self._dayrx_runs=[];self._dayrx_length=0
            self._dayrx_seen=False;self._dayrx_first=None;return
        t=int(t);slot=t%288
        if self._dayrx_tick==t:return
        if self._dayrx_tick is None or (t-self._dayrx_tick)%2016!=1:
            self._dayrx_runs=[];self._dayrx_length=0;self._dayrx_first=None;self._dayrx_seen=False
        elif slot==0:
            if self._dayrx_length==288:
                self._dayrx_runs=(self._dayrx_runs+[(self._dayrx_tick//288,self._dayrx_first)])[-16:]
            self._dayrx_length=0;self._dayrx_seen=False;self._dayrx_first=None
        self._dayrx_length+=1
        self._dayrx_tick=t
        if people>0 and not self._dayrx_seen:
            self._dayrx_first=slot;self._dayrx_seen=True
    def _dayrx_coast(self,outside,current,idle,sl,h):
        h=int(np.clip(h,2,13));r=self.response;T=r.last[sl]
        X=np.stack((T-295.,r.last_delta[sl],current-T,idle-current,r.slab_temp[sl]-T,r.slab_coupling[sl]*(r.slab_temp[sl]-T),
                    outside-T,r.ua_env[sl]*(outside-T),r.last_power[sl],r.memory[sl],r.sigma[sl]),axis=-1)
        if not np.isfinite(X).all():return None
        m=DAYRX['models'][str(h)]
        center=T+X@np.asarray(m['w'])+m['bias']
        return center+m['lo'],center+m['hi']
    def _dayrx_build(self,baseline,outside,cur,idle,sl,h):
        lo,hi=baseline.comfort
        ci=self._dayrx_coast(outside,cur,idle,sl,h)
        if ci is None:return None
        cold=np.maximum(0.,lo-ci[1]);hot=np.maximum(0.,ci[0]-hi)
        heat_air=self.AIR*1.10
        tank=self.ctx_tank
        if not np.isfinite(tank) or not 310.<=tank<=350.:return None
        mix=.7*np.mean(cur)+.3*outside
        air=np.clip(self.WATER*max(5.,tank-mix)/max(1.,self.DISCHARGE-mix),self.AIR*.7,heat_air)
        q=np.minimum(air*np.maximum(1.,self.DISCHARGE-cur),self.WATER*max(5.,tank-mix)+air*(mix-cur))
        g=self.response.gain[sl]
        rh=np.maximum(.25,.55*g*np.maximum(.5,q)/(1.+g*air)-np.maximum(0.,cur-idle))
        rc=np.maximum(.25,.55*g*heat_air*np.maximum(1.,cur-285.)/(1.+g*heat_air)-np.maximum(0.,idle-cur))
        # Reserve one sampled step for the pipeline and one for forecast error.
        hleft=max(1,h-2)
        heat=(cold>0)&(np.ceil(cold/rh)>=hleft)
        cool=(hot>0)&(np.ceil(hot/rc)>=hleft)
        # Native safety and idle routes remain active. Never heat/cool through the comfort edge.
        a=np.where(heat,np.minimum(lo,idle+cold/hleft),-np.inf)
        b=np.where(cool,np.maximum(hi,idle-hot/hleft),np.inf)
        return a,b,ci,heat|cool
    def _dayrx_ready(self,baseline):
        return (getattr(baseline,'_v73_complete_mapping',False)
                and isinstance(self._v72_call_tick,(int,np.integer)) and self._v72_ready
                and not self._v73_planner_blocked and self.ctx_people==0
                and not self.holiday_mode and not self.ctx_eod_off
                and not getattr(self,'deep_weekend_setback',False))
    def _pre_recovery_targets(self,outside,current,idle,sl,baseline):
        native=super()._pre_recovery_targets(outside,current,idle,sl,baseline)
        if not self._dayrx_ready(baseline) or (native is not None and native[2]):return native
        lo,hi=baseline.comfort
        h=int(np.clip(13-self.pre_steps,1,13))
        if h<3:return native
        if native is not None:
            v=(native[0]<lo-.5)&(native[1]>hi+.5)
            if self.tail_safe and any(self._emergency_risk(current,idle,~v,lo,hi,False)):return native
        self._v73_note('rx_pre_evaluated')
        solution=self._dayrx_build(baseline,outside,current,idle,sl,h)
        if solution is None:return native
        a,b,(cl,ch),use=solution
        if native is None and np.any(use):
            # Inactive rooms retain a no-demand band around their ambient projection.
            self._v73_note('rx_pre_advance')
            return np.maximum(np.minimum(lo,idle),a),np.minimum(np.maximum(hi,idle),b),False
        if native is not None:
            ci2=self._dayrx_coast(outside,current,idle,sl,min(13,h+1))
            if ci2 is not None and np.all(cl>=lo) and np.all(ch<=hi) and np.all(ci2[0]>=lo) and np.all(ci2[1]<=hi):
                self._v73_note('rx_pre_coast')
                return None
        return native
    def _v73_plan_targets(self,baseline,now,soon,people,low,high,current,idle):
        low,high=super()._v73_plan_targets(baseline,now,soon,people,low,high,current,idle)
        self._dayrx_obs(people)
        if not DAYRX_POST or not (self._dayrx_ready(baseline) and now and not self._dayrx_seen):return low,high
        t=self._dayrx_tick;slot=t%288
        if self._dayrx_length!=slot+1:return low,high
        ds=[v for d,v in self._dayrx_runs if (d<5)==(t//288<5)]
        if len(ds)<2 or any(x is None for x in ds[-5:]):return low,high
        # First positive public count arrives at the gateway late; reserve one observed 5-min sample.
        first=float(np.quantile(ds[-5:],.25))-1.
        h=int(np.ceil(first-slot))
        if not 1<=h<=12:return low,high
        a,z=low.copy(),high.copy();n=0
        for u,outside in zip(baseline.ahus,self.ctx_outdoor):
            sl=self.slices[id(u)]
            ans=self._dayrx_build(baseline,outside,current[sl],idle[sl],sl,h)
            if ans is None:continue
            aa,zz,_,use=ans
            aa=np.maximum(a[sl],aa);zz=np.minimum(z[sl],zz)
            if np.any(aa>zz):continue
            n+=np.count_nonzero((a[sl]!=aa)|(z[sl]!=zz));a[sl]=aa;z[sl]=zz
        self._v73_note('rx_post_evaluated')
        if n:self._v73_note('rx_post_target_rooms',n)
        return a,z
