# V70 local experiment: inverse physical allocation on a matched per-room thermal service.
class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def dispatch(self,unit,outside,current,demand,lower,low,high,continuous,discrete,*,flush_only=False):
        air0,b0,v0=super().dispatch(unit,outside,current,demand,lower,low,high,continuous,discrete,flush_only=flush_only)
        def fallback(): return air0,b0,v0
        if not (self.mpc_enabled and self.ctx_now and not self.ctx_eod_off and not self.ctx_empty and discrete[unit["run"]]) or flush_only or id(unit) not in self.slices:
            return fallback()
        sl=self.slices[id(unit)]
        g=self.response.gain[sl]
        free=low-g*lower
        tlo,thi=self.baseline.comfort
        act=~((low<tlo-.5)&(high>thi+.5))
        if self.tail_safe and any(self._emergency_risk(current, free, act,tlo,thi,True)): return fallback()
        ret=float(current@self.areas[id(unit)])
        out=float(outside)
        if not np.isfinite(out) or abs(out-ret)<1e-6: return fallback()
        r0=.5*(1+float(continuous[unit['recirc']]))
        sat0=295+10*float(continuous[unit['supply']])
        pk0=math.sqrt(max(0.,5.*(1+float(continuous[unit['pressure']]))))
        m0=r0*ret+(1-r0)*out
        s0=min(sat0,m0)
        l=self._running_limits()
        maxr=.7 if l is None else l.max_recirc
        pf=1. if l is None else l.min_peak
        df=.1 if l is None else l.min_damper
        cap=(self.hvac_id.get_ahu_max_flow(self._ahu_index(unit)) if self.hvac_id is not None else self.MAX_FLOW_M3_S)*self.AIR_RHO_CP
        if not (0<=r0<=maxr+2e-6 and 285.-1e-5<=sat0<=305.+1e-5 and np.sum(air0)<=cap+1e-8): return fallback()
        tank=self.ctx_tank if self.instant_boiler is not True else 350.
        if not (310<=tank<=350):
            if np.any(v0>1e-7):return fallback()
            tank=350.
        h0=np.minimum(self.WATER*v0*(tank-s0),air0*(self.DISCHARGE-s0))
        tz=(free+g*(air0*s0+h0))/(1+g*air0)
        q=h0+air0*(s0-tz)
        if not np.all(np.isfinite(tz)) or np.any(tz>=self.DISCHARGE):return fallback()
        # A regular knots grid covers headroom between native SATs; add physically
        # exact mixing kinks of the native target, and always allow no change.
        rgrid=np.unique(np.clip(np.r_[np.linspace(0,maxr,5),r0,(sat0-out)/(ret-out)],0,maxr))
        sr=np.unique(np.clip(np.r_[np.linspace(285,305,21),sat0],285,305))
        rr,ss=np.meshgrid(rgrid,sr,indexing="ij")
        r=rr.flatten();sat=ss.flatten();m=r*ret+(1-r)*out;s=np.minimum(sat,m)
        diff=tz[None,:]-s[:,None]
        lo=np.maximum(q/(self.DISCHARGE-tz),0.)[None,:]+np.zeros_like(diff)
        lo=np.maximum(lo,np.where(diff>1e-9, -q/np.where(diff>1e-9,diff,1.), 0.))
        # Never reduce the per-room outdoor flow relative to the selected native action.
        lo=np.maximum(lo,air0[None,:]*(1-r0)/np.maximum(1e-6,1-r[:,None]))
        pk=np.maximum(pf,lo.max(axis=1)/self.AIR)
        c=np.maximum(lo,(df*pk*self.AIR)[:,None])
        h=q[None,:]+c*diff
        hcap=np.minimum(self.WATER*(tank-s)[:,None],c*(self.DISCHARGE-s)[:,None])
        good=(pk<=max(1.60,pf)+1e-6)&(c.sum(axis=1)<=cap+1e-7)&(np.all((h>=-1e-7)&(h<=hcap+1e-7),axis=1))
        h=np.where(h<=1e-7,0.,h)  # exact pump-off sentinel; avoid sub-nanowatt valve activation
        v=np.maximum(h,0.)/np.maximum(1e-7,self.WATER*(tank-s)[:,None])
        # Do not wake the centralized boiler or increase either whole-building
        # max pressure proxy or aggregate demand on the pump circuit.
        good &= (v.max(1)<=v0.max()+1e-7)&(v.sum(1)<=v0.sum()+1e-7)
        fan=200./(1000.*self.FAN_EFF*self.AIR_RHO_CP)
        e0=air0.sum()*(fan*pk0**2*(2-r0)+(m0-s0)/self.COOL_COP)
        # Between alternatives, allow no increase to energy in either fuel class.
        e=c.sum(1)*(fan*pk**2*(2-r)+(m-s)/self.COOL_COP)
        good &= (e<=e0+1e-8)&(h.sum(1)<=h0.sum()+1e-7)
        # Two return sensor corners plus a lower measured water temperature.
        # Only allow inventory change smaller than V68 model's own calibrated uncertainty.
        for dr in (-.25,.25):
            sb=np.minimum(sat0,m0+r0*dr)
            sa=np.minimum(sat,m+r*dr)
            for tw in (tank,min(tank,self.ctx_tank) if np.isfinite(self.ctx_tank) and self.ctx_tank>=310 else tank):
                hb=np.minimum(self.WATER*v0*(tw-sb),air0*(self.DISCHARGE-sb))
                ha=np.minimum(self.WATER*v*(tw-sa)[:,None],c*(self.DISCHARGE-sa)[:,None])
                tb=(free+g*(air0*sb+hb))/(1+g*air0)
                ta=(free+g*(c*sa[:,None]+ha))/(1+g*c)
                tol=np.clip(self.response.sigma[sl],.015,.095)
                good &= np.all((abs(ta-tb)<=tol[None,:]+1e-7)&(ta>=np.minimum(tb,low)-1e-5)&(ta<=np.maximum(tb,high)+1e-5),axis=1)
        if not np.any(good):return fallback()
        we,wg,*_=self._step_weights(1,self.ctx_now,self.ctx_soon)
        cost=e*we[0]+np.maximum(h,0.).sum(1)*wg[0]; cost0=e0*we[0]+h0.sum()*wg[0]
        j=int(np.argmin(np.where(good,cost,np.inf)))
        if not cost[j]<cost0-1e-7*max(1.,cost0):return fallback()
        # If a new AHU saturates earlier than our online flow estimate, every
        # VAV receives the same proportional cap. Demand shares can change even
        # when nominal outdoor flow is preserved. The worst-case cap ratio across
        # arbitrary positive VAV calibration factors is bounded by the largest
        # requested room-flow ratio. Fail closed unless every room is protected.
        if np.any(air0 <= 1e-8):
            return fallback()
        ratio = c[j] / air0
        if np.any(ratio * (1.-r[j]) + 1e-8 < (1.-r0) * max(1.,float(ratio.max()))):
            return fallback()
        continuous[unit['pressure']]=np.clip(.2*pk[j]**2-1,-1,1)
        continuous[unit['recirc']]=np.clip(2*r[j]-1,-1,1)
        continuous[unit['supply']]=np.clip((sat[j]-295)/10,-1,1)
        for z,opening in zip(unit['zones'],c[j]/(self.AIR*pk[j])):
            continuous[z['damper']]=np.clip(2*opening-1,-1,1)
        self.decisions['v70_equal_service']=self.decisions.get('v70_equal_service',0)+1
        heat=np.minimum(v[j]*self.WATER*(350.-s[j]),c[j]*(self.DISCHARGE-s[j]))
        return c[j], c[j]*s[j]+heat, v[j]


# Independent V68 experimental variant; append this class after V68, then
# TransferPolicy resolves the final AdaptiveBuildingActor at construction.
class AdaptiveBuildingActor(AdaptiveBuildingActor):
    """Retain already stored sensible heat when recurrent service justifies it.

    No modification to active heating, AHU actions, ventilation, thermal model,
    candidate scoring, pumps, or room targets. A tank is insulated; actively
    requesting a colder tank and reheating it a few hours later wastes its
    stored energy. Compare expected avoided inventory discard with an upper
    estimate of the incremental shell loss. Use only observed temperatures,
    commands, the public schedule and prior heat requests. Fail closed if data
    or slew evidence is missing. Physical constants are the published Boiler
    defaults, not fitted per-building configurations.
    """

    def reset(self):
        super().reset()
        self._tank_hold_tick = None
        self._tank_hold_abs = 0
        self._tank_hold_days = {}
        self._tank_hold_rates = []
        self.tank_hold_steps = 0

    def apply(self,b,obs,nominal):
        hod,dow=self._decode_time(b,obs)
        tick=288*dow+round(12*hod)%288 if dow is not None and math.isfinite(hod) else None
        previous=self._tank_hold_tick
        if tick is None or previous is None or (tick-previous)%(7*288)!=1 or self.baseline is not b:
            self._tank_hold_days.clear()
            self._tank_hold_rates.clear()
            self._tank_hold_abs=tick if tick is not None else 0
        else:
            self._tank_hold_abs+=1
        self._tank_hold_tick=tick
        result=super().apply(b,obs,nominal)
        # Base reset on first building clears the tick; restore it only after
        # the initial call, without crediting heat or a missing transition.
        if self._tank_hold_tick is None and self.response is not None:
            self._tank_hold_tick=tick
            self._tank_hold_abs=tick if tick is not None else 0
        return result

    def _water_supply_command(self,b,peak,outdoor,temperature,tank,now,soon):
        native=super()._water_supply_command(b,peak,outdoor,temperature,tank,now,soon)
        # The old command and previous measured tank are still available here.
        if (self._tank_hold_tick is None or self.hvac_id is None or self.hvac_id.is_ashp
                or self.instant_boiler is not False or not math.isfinite(tank)
                or not 310.<=tank<=350. or not math.isfinite(self.previous_tank)
                or self.last_tank_cmd is None or not 310.<=self.previous_tank<=350.
                or not 0<=b.morning<b.evening<=24):
            return native
        prev=float(self.previous_tank)
        if self.last_tank_cmd < prev-2. and prev-tank>0.02 and prev-tank<=5.:
            self._tank_hold_rates.append(prev-tank)
            self._tank_hold_rates=self._tank_hold_rates[-8:]
        day=self._tank_hold_abs//288
        days=self._tank_hold_days
        for k in list(days):
            if k<day-6:del days[k]
        if day not in days:days[day]=[False,False,False]
        rec=days[day]
        # A partial day may provide positive evidence, but negative evidence
        # requires having observed its opening and end of service.
        if soon and not now:rec[0]=True
        if peak>0. and (now or soon):rec[1]=True
        if rec[0] and self.ctx_hod>=b.evening and not now and not soon:rec[2]=True
        if peak>0. or len(self._tank_hold_rates)<3 or not any(v[1] for v in days.values()):return native
        target=330.+20.*native
        if target>=tank-1e-6:return native
        # Predict recurrence from positive requests and complete no-heat days,
        # with a uniform Beta prior (no city/date/building lookup).
        pos=sum(int(v[1]) for v in days.values())
        neg=sum(int(v[0] and v[2] and not v[1]) for v in days.values())
        heat_probability=(1.+pos)/(2.+pos+neg)
        # Time to next public scheduled opening; preserve across a normal
        # overnight only if expected energy saved pays for shell heat loss.
        hod=self.ctx_hod;wd=self._tank_hold_tick//288
        if not math.isfinite(hod):return native
        if self.hours_until_next_occupancy is not None and self.hours_until_next_occupancy>0.:
            hours=self.hours_until_next_occupancy
        else:
            days_ahead=0 if hod<b.morning and wd<5 else 1
            while (wd+days_ahead)%7>=5:days_ahead+=1
            hours=b.morning+24.*days_ahead-hod
        if not 0.<hours<=7.*24.:return native
        cooling_rate=float(np.median(self._tank_hold_rates)) # K per 5 min, observed
        discard=min(tank-target,cooling_rate*12.*hours)
        # Sensible tank storage [kWh/K] and shell heat conductance [kW/K]
        # follow the documented default 1.5 m³ boiler, R=.5 m, L=2 m,
        # insulation=.06 m, k=.067 W/(m K), film h=5.6 W/(m² K).
        C=1.5*1000.*4180./3.6e6
        UA=2.*math.pi*2./(math.log(.56/.5)/.067+1./5.6/.56)/1000.
        expected_reheat=heat_probability*C*discard
        extra_shell=UA*(tank-target)*hours # overestimates gradual cooling
        if expected_reheat<=extra_shell:return native
        # Command no higher than the already measured inventory; avoid
        # inadvertent tiny upward rounding in the normalized float32 command.
        hold=float(np.nextafter(np.float32((tank-330.)/20.),np.float32(-np.inf)))
        hold=float(np.clip(hold,-1.,1.))
        if hold<=native:return native
        self.tank_hold_steps+=1
        return hold
