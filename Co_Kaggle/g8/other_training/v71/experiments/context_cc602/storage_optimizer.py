# V71: bounded-supply-risk, actively rejoining real standby storage.
# This is a conservative stock-physics research controller, not a proof of
# future occupancy or thermal safety on arbitrary plants. It avoids speculative
# long positive retained-water gaps. Any positive surplus must have a feasible
# nonexpansive native-target continuation and quantized same-interval coil compensation bound.
import copy as _v71_copy


def _v71_slew(t, command, rise, fall):
    return min(command, t+rise) if command>=t else max(command,t-fall)


def _v71_native(value,lo,hi):
    # Mirror BoundedActionNormalizer.setpoint_value scalar arithmetic and
    # actual protobuf continuous_value (native float32) serialization.
    return float(np.float32(((np.float32(value)-(-1.0))/2.0)*(hi-lo)+lo))


def _v71_decode_flow(c, pressure, valves):
    scale=math.sqrt(float(np.clip(_v71_native(c[pressure],0.,20.)/20.,0.,1.)))
    return scale*np.asarray([np.clip(_v71_native(c[i],0.,1.),0.,1.) for i in valves],dtype=float)


def _v71_transaction(native, *, water, actual, ref, pressure, valves, running,
                     water_kw, risk_K, gain_bound, active, native_target,
                     rate_bounds, gap_limit, temp_eps, supply_lo=150., supply_hi=305., contextual=None, spell_risk=None):
    """Preserve native water target; bound actual-vs-reference delivered service.

    Same-command slew is monotone and 1-Lipschitz in stored-water T for every
    nonnegative (rise,fall) pair. Under supported identical rates, a positive
    gap can only shrink. Avoid artificial lower active setpoint/metal billing.
    Running AHU supply is clamped <=305 K; its coil heat is min(water-side
    linear power, common air-discharge cap). For a non-running AHU, preserve
    its valve and use the same-flow Lipschitz bound in water temperature (even
    if entering air exceeds water temp and heat is signed).
    """
    if not (310.<=ref<=actual<=350. and 310.<=native_target<=350.
            and 0.<actual-ref<=gap_limit and risk_K>0. and gain_bound>0.
            and water_kw>0. and supply_lo<supply_hi<ref):
        return None
    c=np.asarray(native['continuous_action']); d=np.asarray(native['discrete_action'])
    running=np.asarray(running,dtype=bool)
    if c.dtype!=np.float32 or d.dtype!=np.int32 or not np.isfinite(c).all() or np.any(abs(c)>1.) or not np.all((d==0)|(d==1)):
        return None
    if len(set(valves))!=len(valves) or pressure in valves or water in valves or water==pressure or running.shape!=(len(valves),):
        return None
    if any(not isinstance(i,(int,np.integer)) or not 0<=i<len(c) for i in [water,pressure,*valves]):
        return None
    # Never clip the command to the theoretical reachable state. The actual
    # simulator bills water-side flow heating using the command, not the
    # sensed tank. Only the small true retention and valve change are allowed.
    issued=_v71_native(c[water],310.,350.)
    if issued!=native_target:return None
    next_gaps=[]
    for rr in rate_bounds[0]:
        for ff in rate_bounds[1]:
            if not (0.<rr<=5. and 0.<ff<=5.):return None
            delta=_v71_slew(actual,issued,rr,ff)-_v71_slew(ref,native_target,rr,ff)
            if delta < -temp_eps or delta > min(gap_limit,actual-ref)+temp_eps:return None
            next_gaps.append(max(0.,delta))
    out={k:v.copy() for k,v in native.items()}
    new=out['continuous_action']
    bound=total_bound=local_bound=local_total=0.
    used_context=False
    if active:
        f0=_v71_decode_flow(c,pressure,valves)
        mid=(supply_lo+supply_hi)/2.
        global_ratio=(ref-mid)/(actual-mid)
        native_v=np.asarray(c[valves],dtype=float)
        ratio=np.full(len(f0),global_ratio)
        if contextual is not None:
            slo,shi,direction=map(np.asarray,contextual)
            if (slo.shape==f0.shape and shi.shape==f0.shape and direction.shape==f0.shape and np.isfinite(slo).all() and np.isfinite(shi).all()
                    and np.all(slo<=shi) and np.all(slo>=supply_lo) and np.all(shi<=supply_hi)):
                # Current packed recirc+SAT, observed ambient, causal calibrated
                # return interval. Projection onto the broad physical
                # contingency bounds means an empirical miss cannot create
                # an unbounded same-tick service change. Reserve native packing
                # ulps before projection and independently verify after.
                # Cold/lower-bound-risk rooms preserve at least modeled
                # native heat for the supported interval (low supply endpoint).
                # Hot rooms preserve at most native heat (high endpoint).
                # Mid-band rooms minimize worst signed discrepancy.
                midloc=np.where(direction>0,slo,np.where(direction<0,shi,.5*(slo+shi)))
                desired=(ref-midloc)/(actual-midloc)
                allowance=np.divide(risk_K*.999,water_kw*gain_bound*f0,
                                    out=np.full_like(f0,np.inf),where=f0>0.)
                rlo=np.maximum(0.,np.maximum((ref-supply_lo-allowance)/(actual-supply_lo),
                                             (ref-supply_hi-allowance)/(actual-supply_hi)))
                rhi=np.minimum(1.,np.minimum((ref-supply_lo+allowance)/(actual-supply_lo),
                                             (ref-supply_hi+allowance)/(actual-supply_hi)))
                ratio=np.clip(desired,rlo,rhi)
                used_context=True
        new[valves]=np.float32(np.where(running,(native_v+1.)*ratio-1.,native_v))
        f1=_v71_decode_flow(new,pressure,valves)
        if used_context:
            # Native packed valve rounding can reverse directional sign.
            # Move one or more representable normalized words toward the
            # required sign, then recompute through the native f32 decoder.
            for _ in range(64):
                cold=running&(direction>0)&(f1*(actual-slo)<f0*(ref-slo))
                hot=running&(direction<0)&(f1*(actual-shi)>f0*(ref-shi))
                if not np.any(cold|hot):break
                vv=new[valves].copy()
                vv[cold]=np.minimum(c[valves][cold],np.nextafter(vv[cold],np.float32(np.inf)))
                vv[hot]=np.maximum(np.float32(-1.),np.nextafter(vv[hot],np.float32(-np.inf)))
                if np.array_equal(vv,new[valves]):break
                new[valves]=vv;f1=_v71_decode_flow(new,pressure,valves)
            if np.any(running&(direction>0)&(f1*(actual-slo)<f0*(ref-slo))) or np.any(running&(direction<0)&(f1*(actual-shi)>f0*(ref-shi))):
                # If projection/packing cannot honor direction, use the
                # admitted broad-safe backup and diagnose lost local support.
                return _v71_transaction(native,water=water,actual=actual,ref=ref,pressure=pressure,valves=valves,
                    running=running,water_kw=water_kw,risk_K=risk_K,gain_bound=gain_bound,active=active,
                    native_target=native_target,rate_bounds=rate_bounds,gap_limit=gap_limit,temp_eps=temp_eps,
                    supply_lo=supply_lo,supply_hi=supply_hi)
        if np.any(f1>f0) or np.any(f1<0.) or np.any((f0==0.)&(f1>0.)):
            return None
        e0=water_kw*np.abs(f1*(actual-supply_lo)-f0*(ref-supply_lo))
        e1=water_kw*np.abs(f1*(actual-supply_hi)-f0*(ref-supply_hi))
        per_room=np.where(running,np.maximum(e0,e1),water_kw*f0*(actual-ref))
        bound=float(np.max(per_room)) if len(f0) else 0.;total_bound=float(np.sum(per_room))
        if not math.isfinite(bound) or not math.isfinite(total_bound) or gain_bound*bound>risk_K or gain_bound*total_bound>risk_K*max(1,int(np.count_nonzero(f0))):
            if used_context:
                # Empirical optimal ratio could have rounded outside the
                # broad one-tick contingency budget. Retry broad-only first.
                return _v71_transaction(native,water=water,actual=actual,ref=ref,pressure=pressure,valves=valves,
                    running=running,water_kw=water_kw,risk_K=risk_K,gain_bound=gain_bound,active=active,
                    native_target=native_target,rate_bounds=rate_bounds,gap_limit=gap_limit,temp_eps=temp_eps,
                    supply_lo=supply_lo,supply_hi=supply_hi)
            return None
        local=per_room
        if used_context:
            local=np.where(running,water_kw*np.maximum(np.abs(f1*(actual-slo)-f0*(ref-slo)),
                  np.abs(f1*(actual-shi)-f0*(ref-shi))),per_room)
        local_bound=float(np.max(local)) if len(f0) else 0.;local_total=float(np.sum(local))
    if not np.isfinite(new).all() or np.any(abs(new)>1.):
        return None
    return out,issued,bound,total_bound,max(next_gaps),local_bound,local_total,used_context


class V71TankSafety:
    """One scenario's physical history and sticky storage failure latch."""
    LOW,HIGH=310.,350.
    EPS=2.*float(np.spacing(np.float32(350.)))
    WEEK=2016
    S_LO,S_HI=150.,305.  # public stock solver floor & SAT control ceiling
    GAIN_BOUND=1.30       # published V68 online model's clipped gain ceiling
    WINDOW=8
    PRIOR_RETURN_ERR=.60 # conservative upward-rounded fit simultaneous maximum .59972K
    CAL_TICKS=288 # one continuous local day of calibration support
    C=1.5*1000.*4180./3.6e6   # modeled sensible kWh/K
    UA=2.*math.pi*2./(math.log(.56/.5)/.067+1./5.6/.56)/1000. # kW/K

    def __init__(self):
        # Only construction of a new gateway Policy resets cumulative state.
        self.fault_latched=False
        self.invalid_observation_steps=0; self.clock_discontinuities=0
        self.invalid_room_steps=0; self.invalid_tank_steps=0
        self.unverified_steps=0; self.rejected_transactions=0
        self.post_quantization_rejections=0
        self.hold_steps=0; self.rejoin_steps=0; self.compensated_active_steps=0
        self.active_gap_steps=0; self.unprotected_active_gap_steps=0;self.propagated_gap_steps=0
        self.reference_mismatch_steps=0; self.unverified_active_steps=0; self.max_gap_K=0.
        self.outstanding_unverified=False
        self.max_certified_coil_bound_kw=0.;self.max_total_coil_bound_kw=0.; self.max_model_risk_K=0.
        self.max_retained_inventory_kwh=0.;self.prevented_step_cooling_kwh_proxy=0.
        self.hold_spells=0;self.held_inventory_once_kwh=0.
        self.spell_gap_ticks=0;self.max_gap_ticks=0;self.spell_model_bound_K=0.;self.max_spell_model_bound_K=0.
        self.max_spell_total_bound_K=0.;self.spell_total_bound_K=0.
        self.hold_disabled=False;self.cumulative_budget_exhaustions=0
        self.cal_return_errors=[];self.cal_bounds=[];self.cal_room_errors=[]
        self.calibration_max_return_K=0.;self.max_empirical_support_K=0.;self.context_supported_steps=0
        self.context_active_steps=0;self.context_fallback_steps=0;self.context_contingency_steps=0
        self.context_gap_cap=0.;self.context_step_budget=0.;self.context_spell_budget=0.
        self.context_spell_used_K=0.;self.max_context_spell_used_K=0.
        self.max_context_bound_kw=0.;self.max_context_total_bound_kw=0.
        self.context_profile_misses=0;self.context_prior_max_exceedances=0.
        self._profile=None
        self.accepted_rise_samples=0; self.accepted_fall_samples=0
        self.rise=[];self.fall=[];self.days={};self.events=[]
        self.previous=None;self.tick=None;self.abs_tick=None
        self.reference=None;self.actual=None;self.rates=None;self.rate_bounds=None;self.valid=False

    @staticmethod
    def _value(obs,index):
        try:return float(obs[index]) if index is not None and 0<=index<len(obs) else math.nan
        except (ValueError,TypeError,IndexError,OverflowError):return math.nan

    def _clock(self,b,obs):
        vals=[]
        for key,period in [('hod',288),('dow',7)]:
            s=self._value(obs,b.fields.get(key+'_sin_000'));c=self._value(obs,b.fields.get(key+'_cos_000'))
            if not (math.isfinite(s) and math.isfinite(c) and s*s+c*c>.25):return None
            raw=(math.atan2(s,c)%(2.*math.pi))*period/(2.*math.pi);n=round(raw)
            if abs(raw-n)>1e-3:return None
            vals.append(int(n)%period)
        return vals[1]*288+vals[0]

    def _supported(self,a):
        if len(a)<3 or not all(math.isfinite(x) and self.EPS<x<=5. for x in a):return None
        # Treat variation in measured FULL step slew as unsupported, not as
        # an excuse to extrapolate uncertain future reachability.
        if max(a)-min(a)>4.*self.EPS:return None
        return float(np.median(a))

    def _drop_support(self):
        self.previous=None;self.rise.clear();self.fall.clear();self.rates=None;self.rate_bounds=None;self.days.clear()
        self.cal_return_errors.clear();self.cal_bounds.clear();self.cal_room_errors.clear();self._profile=None

    def prepare(self,b,obs,actor):
        tick=self._clock(b,obs)
        t=self._value(obs,b.fields.get('hws_supply_water_temperature_sensor'))
        rs=[self._value(obs,z.get('temperature')) for u in b.ahus for z in u['zones']]
        room_ok=bool(rs) and all(math.isfinite(x) for x in rs)
        valid=tick is not None and math.isfinite(t) and self.LOW<=t<=self.HIGH and room_ok
        prev=self.previous;old_tick=self.tick
        adjacent=tick is not None and old_tick is not None and (tick-old_tick)%self.WEEK==1
        self.tick=tick; self.actual=t;self.reference=t;self.valid=valid
        self.abs_tick=(self.abs_tick+1 if adjacent and self.abs_tick is not None else tick)
        if not valid or (old_tick is not None and not adjacent):
            self.invalid_observation_steps+=int(not valid)
            self.invalid_room_steps+=int(not room_ok)
            self.invalid_tank_steps+=int(not math.isfinite(t) or not self.LOW<=t<=self.HIGH)
            self.clock_discontinuities+=int(tick is not None and old_tick is not None and not adjacent)
            # If retention had been possible, loss of reference is a sticky
            # scenario fault, not a reset of actual thermal inventory.
            if prev is not None and (prev['modified'] or prev['gap']>self.EPS):
                self.unverified_steps+=1;self.fault_latched=True;self.outstanding_unverified=True
            self._drop_support()
            return
        if prev is None or not adjacent:return
        try:
            r=actor.response
            values=[b._read_zone(obs,z,b.comfort) for u in b.ahus for z in u['zones']]
            room=np.array([z['temperature_k'] for z in values])
            prior=np.asarray(r.prev_current,dtype=float)
            roomerr=np.abs(room-prior)
            aerr=np.array([abs(float((room-prior)[actor.slices[id(u)]]@actor.areas[id(u)])) for u in b.ahus])
            if not np.isfinite(roomerr).all() or not np.isfinite(aerr).all():raise ValueError('bad calibration')
            old_max=max(self.PRIOR_RETURN_ERR,max(self.cal_return_errors,default=self.PRIOR_RETURN_ERR))
            curmax=float(np.max(aerr))
            if curmax>old_max:self.context_profile_misses+=1
            if curmax>self.PRIOR_RETURN_ERR:self.context_prior_max_exceedances+=1
            if curmax>old_max and (prev['gap']>self.EPS or prev['modified']):
                self.hold_disabled=True # do not expand after out-of-support trajectory
            self.cal_return_errors.append(curmax)
            self.cal_room_errors.append(roomerr)
            # Public current weather is contemporaneous with next solver coil.
            outdoor=np.asarray(actor.ctx_outdoor,dtype=float)
            ret=np.array([float(prior[actor.slices[id(u)]]@actor.areas[id(u)]) for u in b.ahus])
            if not np.isfinite(outdoor).all():raise ValueError('bad weather calibration')
            self.cal_bounds.append((float(min(np.min(outdoor),np.min(ret))),
                                    float(max(np.max(outdoor),np.max(ret)))))
            for seq in (self.cal_return_errors,self.cal_room_errors,self.cal_bounds):del seq[:-self.WEEK]
            self.calibration_max_return_K=max(self.calibration_max_return_K,curmax)
        except (AttributeError,TypeError,KeyError,ValueError,IndexError):
            self.cal_return_errors.clear();self.cal_room_errors.clear();self.cal_bounds.clear()
        old,cmd=prev['actual'],prev['issued'];delta=t-old;request=cmd-old
        if delta*request>0. and abs(delta)>self.EPS and abs(request)-abs(delta)>self.EPS and abs(delta)<=5.:
            a=self.rise if delta>0. else self.fall
            a.append(abs(delta));del a[:-self.WINDOW]
            if delta>0.:self.accepted_rise_samples+=1
            else:self.accepted_fall_samples+=1
        rise,fall=self._supported(self.rise),self._supported(self.fall)
        self.rates=(rise,fall) if rise is not None and fall is not None else None
        self.rate_bounds=((min(self.rise)-self.EPS,max(self.rise)+self.EPS),
                          (min(self.fall)-self.EPS,max(self.fall)+self.EPS)) if self.rates else None
        # A previous real intervention must be reconciled against the actual
        # issued command and the independently maintained native setpoint.
        if prev['modified'] or prev['gap']>self.EPS:
            rate=prev['rates']
            if rate is None or self.rates is None:
                self.fault_latched=True;self.unverified_steps+=1;self.outstanding_unverified=True
                self._drop_support();return
            expected=_v71_slew(old,cmd,*rate)
            ref=_v71_slew(prev['reference'],prev['native'],*rate)
            if abs(expected-t)>4.*self.EPS or t<ref-4.*self.EPS:
                self.fault_latched=True;self.reference_mismatch_steps+=1;self.outstanding_unverified=True
                self._drop_support();return
            self.reference=t if abs(t-ref)<=self.EPS else ref
        else:self.reference=t
        if t-self.reference>self.EPS:
            self.spell_gap_ticks+=1
            self.max_gap_ticks=max(self.max_gap_ticks,self.spell_gap_ticks)
        else:
            self.spell_gap_ticks=0;self.spell_model_bound_K=0.;self.spell_total_bound_K=0.
            self.context_spell_used_K=0.;self.context_gap_cap=0.;self.context_step_budget=0.;self.context_spell_budget=0.
        self.max_gap_K=max(self.max_gap_K,t-self.reference)
        self.max_retained_inventory_kwh=max(self.max_retained_inventory_kwh,self.C*max(0.,t-self.reference))

    def supports_stock(self,b,actor):
        if (not self.valid or self.rates is None or self.rate_bounds is None or self.fault_latched or actor.hvac_id is None
                or actor.hvac_id.is_ashp or actor.instant_boiler is not False):
            return False
        # Published stock default header=0, VAV Kv=.108 and bounds 310..350,
        # 0..20 bar. An explicitly unsupported configuration is not optimized.
        meta=getattr(b,'building_meta_data',{})
        try:
            if float(meta.get('header_resistance',0.))!=0.:return False
        except (TypeError,ValueError,OverflowError):return False
        # Complete public action topology is required before a prospective
        # active backup can be admitted. Missing metadata is unsupported.
        try:
            expected=sum(len(zs) for zs in meta['ahu_zone_assignments'].values())
            zones=[z for u in b.ahus for z in u['zones']]
            ids=[b.water_supply,b.water_pressure,*[z['valve'] for z in zones],
                 *[z['damper'] for z in zones],*[u[k] for u in b.ahus for k in ('pressure','supply','recirc')]]
            runs=[b.water_run,*[u['run'] for u in b.ahus]]
            if (not zones or expected!=len(zones) or len(set(ids))!=len(ids)
                    or any(not isinstance(i,(int,np.integer)) or not 0<=i<b.n_continuous for i in ids)
                    or len(set(runs))!=len(runs)
                    or any(not isinstance(i,(int,np.integer)) or not 0<=i<b.n_discrete for i in runs)
                    or any(any(u.get(k) is None for k in ('pressure','supply','recirc','run','outdoor')) for u in b.ahus)
                    or len(ids)!=b.n_continuous or len(runs)!=b.n_discrete
                    or not math.isclose(float(actor.WATER),1000.*4.18*.108*math.sqrt(20.)/3600.,rel_tol=1e-12)):
                return False
            for key,expected_value in (('reheat_max_water_flow_factor',.108),('max_discharge_air_temperature',308.15)):
                if key in meta and float(meta[key])!=expected_value:return False
            norms=meta['action_normalization_metadata']
            for name,lo,hi in [('supply_water_temperature_setpoint',310.,350.),
                               ('differential_pressure_setpoint',0.,20.),
                               ('reheat_valve_percentage_command',0.,1.),
                               ('supply_air_damper_percentage_command',0.,1.)]:
                n=norms[name]
                if (float(n['min_native_value']),float(n['max_native_value']),
                    float(n['min_normalized_value']),float(n['max_normalized_value']))!=(lo,hi,-1.,1.):return False
            sat=[n for k,n in norms.items() if k.endswith('_supply_air_temperature_setpoint')]
            if len(sat)!=len(b.ahus) or any((float(n['min_native_value']),float(n['max_native_value']),
                    float(n['min_normalized_value']),float(n['max_normalized_value']))!=(285.,305.,-1.,1.) for n in sat):return False
        except (KeyError,AttributeError,TypeError,ValueError,OverflowError):return False
        return True

    def _profile_support(self,b,actor):
        if len(self.cal_return_errors)<self.CAL_TICKS or len(self.cal_bounds)<self.CAL_TICKS:return None
        r=actor.response
        if r is None or r.material_forecast is None:return None
        current,idle=map(np.asarray,r.material_forecast)
        old_err=np.max(np.stack(self.cal_room_errors),axis=0)
        if not (np.isfinite(current).all() and np.isfinite(idle).all() and np.isfinite(old_err).all()):return None
        # Model reserves are building-specific and confined by the native V68
        # risk cap. Occupied upper bound is used even during closed standby.
        err=np.maximum(old_err,r.sigma)
        up=b.comfort[1]-np.maximum(current,idle)-err
        down=np.minimum(current,idle)-b.comfort[0]-err
        # Reserve a direction that has robust modeled room margin. Unknown
        # occupancy is treated as occupied in both bounds. No room is granted
        # a larger budget just because the aggregate building is vacant.
        reserve=np.maximum(0.,np.minimum(float(actor.max_step0_dev),np.maximum(up,down)))
        low_risk=np.minimum(current,idle)-err<=b.comfort[0]+float(actor.base_margin)
        high_risk=np.maximum(current,idle)+err>=b.comfort[1]-float(actor.base_margin)
        direction=np.where(low_risk&~high_risk,1,np.where(high_risk&~low_risk,-1,0))
        reserve=np.where(low_risk&high_risk,0.,reserve)
        self._room_direction=direction
        return_error=max(self.PRIOR_RETURN_ERR,max(self.cal_return_errors))
        self.max_empirical_support_K=max(self.max_empirical_support_K,return_error)
        # Conservatively include the entire prior local support range so
        # reservation is not optimized around today's chosen SAT command.
        broad_lo=max(self.S_LO,min(285.,min(x[0] for x in self.cal_bounds)-return_error))
        broad_hi=min(self.S_HI,max(x[1] for x in self.cal_bounds)+return_error)
        if not broad_lo<broad_hi<self.LOW:return None
        return (return_error,float(np.min(reserve)),broad_lo,broad_hi)

    def _cap(self,actor):
        # If a stored gap exists, preserve its original physical contingency
        # cap. Stale empirical support must stop NEW hold, not active backup.
        if self.actual is not None and self.reference is not None and self.actual-self.reference>self.EPS and self.context_gap_cap>0.:
            return self.context_gap_cap
        if self._profile is None:return 0.
        error,budget,lo,hi=self._profile
        mid=.5*(lo+hi);g=actor.WATER*self.GAIN_BOUND
        h=math.ceil((self.HIGH-self.LOW)/self.rate_bounds[0][0])+1
        # Prospective error comes from uncertainty about EACH observed future
        # command, not the difference between two known legal SAT commands.
        # Over supported contexts, mixing can shrink return uncertainty by
        # recirc<=.70; mechanical SAT clipping can shrink it further. Use
        # the largest local width at any plausible native command and a
        # worst directional (not midpoint) endpoint.
        width=min(hi-lo,2.*min(.7,actor.hvac_id.max_recirc)*error+8.*self.EPS)
        ctx_alpha=g*width/max(self.EPS,self.LOW-hi)
        global_alpha=g*max(1.,(self.S_HI-self.S_LO)/(2.*(self.LOW-(self.S_HI+self.S_LO)/2.)))
        if not (0.<ctx_alpha and budget>float(actor.base_margin)):return 0.
        # Global per-tick contingency is bounded under ANY stock supply.
        # Empirical prospective reserve is over a complete worst-rate
        # continuous warm-up. Interrupted/out-of-support trajectories remain
        # monitored; no universal cumulative bound or performance claim.
        # Directional compensation in prior weather/return support must
        # also fit the broad one-step contingency budget. A changed context
        # can use projected broad-safe backup and lose local sign support,
        # but never a weaker unbounded fallback.
        directed_alpha=g*max(1.,(hi-self.S_LO)/max(self.EPS,self.LOW-hi),
                               (self.S_HI-lo)/max(self.EPS,self.LOW-lo))
        return max(0.,min(self.rate_bounds[0][0],self.rate_bounds[1][0],budget/(h*ctx_alpha),
                     budget/global_alpha,budget/directed_alpha)-6.*self.EPS)

    def _context_interval(self,b,actor,native):
        if self._profile is None:return None
        err=self._profile[0];c=native['continuous_action'];d=native['discrete_action']
        slo=[];shi=[]
        try:
            for i,u in enumerate(b.ahus):
                sl=actor.slices[id(u)];T=np.asarray(actor.response.prev_current[sl],dtype=float)
                R=float(T @ actor.areas[id(u)])
                O=float(actor.ctx_outdoor[i])
                recirc=min(actor.hvac_id.max_recirc,_v71_native(c[u['recirc']],0.,1.))
                sat=_v71_native(c[u['supply']],285.,305.)
                if not all(map(math.isfinite,(R,O,recirc,sat))):return None
                # Public outside sensor is same-time; allowance for f32 action
                # and observation rounding, not guessed future weather.
                low=max(self.S_LO,min(sat,recirc*(R-err)+(1.-recirc)*O)-4*self.EPS)
                high=min(self.S_HI,min(sat,recirc*(R+err)+(1.-recirc)*O)+4*self.EPS)
                if not low<=high:return None
                slo.extend([low]*len(u['zones']));shi.extend([high]*len(u['zones']))
            return np.array(slo),np.array(shi),self._room_direction.copy()
        except (ValueError,AttributeError,KeyError,TypeError,IndexError):return None

    def _hours(self,b,actor):
        if not 0<=b.morning<b.evening<=24 or self.tick is None:return None
        wd=self.tick//288;hour=(self.tick%288)/12.
        ahead=0 if wd<5 and hour<b.morning else 1
        while (wd+ahead)%7>=5:ahead+=1
        h=b.morning+24.*ahead-hour
        if actor.hours_until_next_occupancy is not None and math.isfinite(actor.hours_until_next_occupancy):
            h=max(h,actor.hours_until_next_occupancy)
        return h if 0.<h<=7.*24. else None

    def _safe_standby(self,b,obs,actor,active):
        if active or self.hold_disabled or self._profile is None or not self.supports_stock(b,actor):return None
        f=b.fields
        now,soon,people=(self._value(obs,f.get(k)) for k in ('comfort_mode_now','comfort_mode_soon','num_occupants'))
        if not all(map(math.isfinite,(now,soon,people))) or now!=0. or soon!=0. or people!=0.:return None
        if actor.response is None or actor.response.material_forecast is None:return None
        current,idle=map(np.asarray,actor.response.material_forecast)
        if not np.isfinite(current).all() or not np.isfinite(idle).all() or not np.isfinite(actor.response.sigma).all():return None
        # Outside the tightening window, native V68 night lower band is no
        # higher than comfort lower−14K. Require demonstrated thermal reserve
        # for at least one potential unexpected start; this is an empirical
        # headroom screen, not future-arrival knowledge. Backup bound above
        # protects even the next active request if the screen is surprised.
        lower=b.comfort[0]-14.
        if np.any(np.minimum(current,idle)-lower <= np.abs(idle-current)+actor.response.sigma+actor.base_margin):return None
        hours=self._hours(b,actor)
        if hours is None:return None
        if not any(z[1] for z in self.days.values()):return None
        positive=sum(int(z[1]) for z in self.days.values())
        negative=sum(int(z[0] and z[2] and not z[1]) for z in self.days.values())
        if positive<2:return None
        return hours,(1.+positive)/(2.+positive+negative)

    def _observe_day(self,b,obs,active):
        if self.abs_tick is None or not self.valid:return
        day=self.abs_tick//288
        for k in list(self.days):
            if k<day-6:del self.days[k]
        now,soon=(self._value(obs,b.fields.get(k)) for k in ('comfort_mode_now','comfort_mode_soon'))
        if now not in (0.,1.) or soon not in (0.,1.):return
        r=self.days.setdefault(day,[False,False,False])
        if soon and not now:r[0]=True
        if active and (now or soon):r[1]=True
        if r[0] and (self.tick%288)/12.>=b.evening and not now and not soon:r[2]=True

    def decide(self,b,obs,actor,native):
        c=native['continuous_action'];d=native['discrete_action']
        if b.water_supply is None or b.water_pressure is None or b.water_run is None:return native,None,False
        water=b.water_supply;pressure=b.water_pressure
        valves=[z['valve'] for u in b.ahus for z in u['zones']]
        native_target=_v71_native(c[water],310.,350.)
        if not valves or any(not isinstance(i,(int,np.integer)) or not 0<=i<len(c) for i in [*valves,pressure]):return native,native_target,False
        active=bool(d[b.water_run]) and bool(np.any(_v71_decode_flow(c,pressure,valves)>0.))
        # Observe requested native service history independent of interventions.
        self._observe_day(b,obs,active)
        self._profile=self._profile_support(b,actor) if self.supports_stock(b,actor) else None
        self.context_supported_steps+=int(self._profile is not None)
        if self.outstanding_unverified and active:self.unverified_active_steps+=1
        if not self.supports_stock(b,actor):return native,native_target,False
        t,ref=self.actual,self.reference;rise,fall=self.rates;gap=max(0.,t-ref)
        next_ref=_v71_slew(ref,native_target,rise,fall)
        budget=self.context_step_budget if gap>self.EPS and self.context_step_budget>0. else float(actor.base_margin)
        # Never lower the active/precharge target to manufacture an energy
        # credit. Propagate a bounded surplus under identical native commands
        # until natural convergence, compensating every positive-flow tick.
        # The same-target map is nonexpansive at every supported rate corner.
        if gap>self.EPS:
            if active:self.active_gap_steps+=1
            hold_context=self._safe_standby(b,obs,actor,active)
            if active or native_target>self.LOW or hold_context is None:
                running=[bool(d[u['run']]) for u in b.ahus for z in u['zones']]
                proposal=_v71_transaction(native,water=water,actual=t,ref=ref,pressure=pressure,valves=valves,
                    running=running,water_kw=actor.WATER,risk_K=budget,gain_bound=self.GAIN_BOUND,active=active,
                    temp_eps=4.*self.EPS,native_target=native_target,rate_bounds=self.rate_bounds,
                    gap_limit=self._cap(actor)+4.*self.EPS,contextual=self._context_interval(b,actor,native))
                if proposal is not None:
                    out,issued,bound,total_bound,max_next_gap,local_bound,local_total,used_context=proposal
                    self.rejoin_steps+=int(max_next_gap<=self.EPS)
                    self.propagated_gap_steps+=int(max_next_gap>self.EPS)
                    self.max_certified_coil_bound_kw=max(self.max_certified_coil_bound_kw,bound)
                    self.max_total_coil_bound_kw=max(self.max_total_coil_bound_kw,total_bound)
                    self.max_model_risk_K=max(self.max_model_risk_K,bound*self.GAIN_BOUND)
                    self.compensated_active_steps+=int(active)
                    self.spell_model_bound_K+=bound*self.GAIN_BOUND
                    self.spell_total_bound_K+=total_bound*self.GAIN_BOUND
                    self.max_spell_model_bound_K=max(self.max_spell_model_bound_K,self.spell_model_bound_K)
                    self.max_spell_total_bound_K=max(self.max_spell_total_bound_K,self.spell_total_bound_K)
                    self.context_active_steps+=int(active and used_context)
                    self.context_fallback_steps+=int(active and not used_context)
                    self.max_context_bound_kw=max(self.max_context_bound_kw,local_bound)
                    self.max_context_total_bound_kw=max(self.max_context_total_bound_kw,local_total)
                    self.context_spell_used_K+=local_bound*self.GAIN_BOUND
                    self.max_context_spell_used_K=max(self.max_context_spell_used_K,self.context_spell_used_K)
                    if self.context_spell_used_K>self.context_spell_budget and not self.hold_disabled:
                        self.hold_disabled=True;self.cumulative_budget_exhaustions+=1
                    self.events.append((self.abs_tick,'ACTIVE_BACKUP' if active else 'NATIVE_REJOIN',t,ref,issued,bound,total_bound,max_next_gap,local_bound,local_total,used_context))
                    return out,native_target,True
                self.unprotected_active_gap_steps+=int(active);self.rejected_transactions+=1
                self.post_quantization_rejections+=1;self.fault_latched=True;self.outstanding_unverified=True
                return native,native_target,None # undo speculative virtual model

        context=self._safe_standby(b,obs,actor,active)
        # Critical invariant: native next reference must be the legal
        # minimum 310 K. Then every admissible next native target is >=ref;
        # max-rate cooling of the reference cannot accumulate an unrejoinable
        # gap. Restrict hold to cases that reach 310 at ALL rate corners.
        if (context is None or native_target!=self.LOW or native_target>=t-self.EPS
                or any(_v71_slew(ref,native_target,rr,ff)>self.LOW+self.EPS
                       for rr in self.rate_bounds[0] for ff in self.rate_bounds[1])):
            return native,native_target,False
        hours,prob=context;cap=self._cap(actor)
        if cap<=self.EPS:return native,native_target,False
        target=min(t,native_target+cap)
        act=np.float32((target-330.)/20.)
        # Never ask standby to heat or retain more than the certified cap.
        # Normalized f32 and native-temperature f32 are distinct. Step down
        # until the native serialized temperature is no higher than target.
        for _ in range(64):
            if _v71_native(act,310.,350.)<=target:break
            act=np.nextafter(act,np.float32(-np.inf))
        else:return native,native_target,False
        issued=_v71_native(act,310.,350.);actual_next=_v71_slew(t,issued,rise,fall)
        extra=actual_next-next_ref
        native_actual_next=_v71_slew(t,native_target,rise,fall)
        if (not -1.<=float(act)<=1. or issued>t or extra<=self.EPS or extra>cap+self.EPS
                or actual_next<=native_actual_next+self.EPS or issued<=native_target):
            return native,native_target,False
        # No meter-accounting-only change: the actual physical next state
        # retains more sensible heat than native cooling from current state.
        gaps=[];gains=[]
        for rr in self.rate_bounds[0]:
            for ff in self.rate_bounds[1]:
                new_next=_v71_slew(t,issued,rr,ff)
                gaps.append(new_next-_v71_slew(ref,native_target,rr,ff))
                gains.append(new_next-_v71_slew(t,native_target,rr,ff))
        if min(gaps)<-self.EPS or max(gaps)>cap+self.EPS or min(gains)<=self.EPS:
            return native,native_target,False
        if prob*self.C*min(gains)<=self.UA*max(gaps)*hours:return native,native_target,False
        if (c.dtype!=np.float32 or d.dtype!=np.int32 or not np.isfinite(c).all()
                or np.any(abs(c)>1.) or not np.all((d==0)|(d==1))):return native,native_target,False
        out={k:v.copy() for k,v in native.items()};out['continuous_action'][water]=act
        self.hold_steps+=1
        if gap<=self.EPS:
            self.hold_spells+=1;self.held_inventory_once_kwh+=self.C*extra
            self.context_gap_cap=cap
            self.context_step_budget=self._profile[1]
            self.context_spell_budget=self._profile[1]
            self.context_spell_used_K=0.
        self.prevented_step_cooling_kwh_proxy+=self.C*(actual_next-native_actual_next)
        self.events.append((self.abs_tick,'HOLD',t,ref,issued,extra))
        return out,native_target,True

    def reconcile_compensated(self,b,actor,result,native):
        """Use actually represented valves and measured tank in pending heat.
        The native actor's water-command/slew state remains the virtual V68
        planning reference; real measured/issued history is stored separately.
        """
        r=actor.response
        if r is None or r.pending is None or r.prev_current is None:return
        c=result['continuous_action'];old=native['continuous_action']
        ids=[z['valve'] for u in b.ahus for z in u['zones']]
        if not ids:return
        flow=_v71_decode_flow(c,b.water_pressure,ids)
        native_flow=_v71_decode_flow(old,b.water_pressure,ids)
        air=np.asarray(r.pending[1],dtype=float);supply=np.zeros_like(air)
        if len(air)!=len(ids) or not np.isfinite(air).all():return
        for i,u in enumerate(b.ahus):
            sl=actor.slices[id(u)];T=np.asarray(r.prev_current[sl],dtype=float)
            rr=min(actor.hvac_id.max_recirc,_v71_native(c[u['recirc']],0.,1.))
            sa=_v71_native(c[u['supply']],285.,305.)
            mix=rr*float(T@actor.areas[id(u)])+(1.-rr)*actor.ctx_outdoor[i]
            supply[sl]=min(sa,mix) if result['discrete_action'][u['run']] else mix
        if not np.isfinite(supply).all():return
        # Compare actual vs virtual heat under exactly the same estimated
        # supply/air. Preserve the inherited model and its own later virtual
        # tank feedback; change only the represented service difference.
        def heat(f,t):
            power=np.minimum(actor.WATER*f,air)*(t-supply)
            return np.where(t>supply,np.minimum(power,air*np.maximum(0.,actor.DISCHARGE-supply)),power)
        q=heat(flow,self.actual);q0=heat(native_flow,self.reference)
        r.pending=(r.pending[0]+q-q0,air)
        strong=flow>=.6
        if actor._v68_previous_strong is not None:actor._v68_previous_strong=strong
        if actor._v68_command_fifo and actor._v68_command_fifo[-1] is not None:
            v,w,t,temp=actor._v68_command_fifo[-1]
            actor._v68_command_fifo[-1]=(v&strong,w,self.actual,temp)

    def finish(self,b,action,native_target,modified):
        if not self.valid or native_target is None or b.water_supply is None or not math.isfinite(self.reference):
            self.previous=None;return
        issued=_v71_native(action['continuous_action'][b.water_supply],310.,350.)
        self.previous=dict(actual=self.actual,reference=self.reference,native=native_target,issued=issued,
            gap=max(0.,self.actual-self.reference),modified=bool(modified),rates=self.rates)

    def report(self):
        return {k:v for k,v in vars(self).items() if k not in ('previous','days','cal_return_errors','cal_room_errors','cal_bounds','_profile','_room_direction')}


class TransferPolicy(TransferPolicy):
    """V68 native planning plus independent measured storage-state transaction."""

    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        self.storage_safety=V71TankSafety()

    def get_action(self,obs):
        s=self.storage_safety;b=self.baseline;a=self.actor
        s.prepare(b,obs,a);x=obs; rollback=None
        # Virtualize ONLY the tank observation while a supported storage
        # difference exists. All room/weather/clock/occupancy inputs are real.
        if s.supports_stock(b,a) and s.actual-s.reference>s.EPS:
            idx=b.fields.get('hws_supply_water_temperature_sensor')
            if idx is not None:
                # The baseline dispatch is observation-only; preserve its
                # object identities because the native actor keys AHU slices
                # and area weights by id(unit). Snapshot only mutable actor.
                rollback=_v71_copy.deepcopy(a,memo={id(b):b,id(self.building_meta_data):self.building_meta_data,id(self.action_spec):self.action_spec,**{id(u):u for u in b.ahus}})
                x=np.array(obs,copy=True);x[idx]=np.float32(s.reference)
        if rollback is None and math.isfinite(s.actual) and s.reference is not None and s.actual-s.reference>s.EPS:
            s.fault_latched=True;s.unverified_steps+=1;s.outstanding_unverified=True;s.reference=s.actual;s._drop_support()
        prior=a.response
        native=super().get_action(x)
        lost=(rollback is not None and (a.response is None or not s.supports_stock(b,a)))
        if lost:
            s.fault_latched=True;s.unverified_steps+=1;s.outstanding_unverified=True
            s._drop_support();s.reference=s.actual
            self.actor=rollback;a=self.actor
            native=super().get_action(obs)
            rollback=None
        elif prior is not None and a.response is None and s.previous is not None and s.previous['modified']:
            s.fault_latched=True;s.unverified_steps+=1;s.outstanding_unverified=True
            s._drop_support();s.reference=s.actual
        result,target,modified=s.decide(b,obs,a,native)
        if modified is None:
            # Unsupported active backup: undo the speculative native model
            # update and issue actual-measurement dispatch, with sticky failure.
            # No malformed or partially compensated vector is EVER emitted.
            if rollback is not None:
                self.actor=rollback;a=self.actor
                result=super().get_action(obs)
            target=_v71_native(result['continuous_action'][b.water_supply],310.,350.);modified=False
            s.reference=s.actual;s._drop_support()
        if modified is True and s.actual is not None and s.reference is not None and s.actual-s.reference>s.EPS:
            s.reconcile_compensated(b,a,result,native)
        s.finish(b,result,target,modified)
        return result
