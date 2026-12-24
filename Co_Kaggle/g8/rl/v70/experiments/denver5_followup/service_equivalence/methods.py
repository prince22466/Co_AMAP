    def _service_prepare(self,actual,b):
        """Maintain true measured hydro history; reference is a planning-only
        hypothetical no-retention state from previous *native* command."""
        old=self.previous_tank;cmd=self.last_tank_cmd
        if (not math.isfinite(actual) or not 310.<=actual<=350. or
                self.hvac_id is None or self.hvac_id.is_ashp or self.instant_boiler is True):
            self._service_reference=None;self._service_native=None;self._service_rates=None
            return
        # All observed values are actual. Avoid command-endpoint clipped
        # transitions when estimating the full per-step rate.
        if math.isfinite(old) and cmd is not None and math.isfinite(cmd):
            delta=actual-old
            if delta>.02 and cmd-old>delta+.05 and delta<=5.:
                self._service_rise.append(delta);self._service_rise=self._service_rise[-8:]
            elif delta<-.02 and old-cmd>(-delta)+.05 and -delta<=5.:
                self._service_fall.append(-delta);self._service_fall=self._service_fall[-8:]
        rise=_service_supported_rate(self._service_rise)
        fall=_service_supported_rate(self._service_fall)
        # Stock published hydraulic loop has zero shared-header resistance.
        # If metadata exposes a different loop, don't attempt inverse allocation.
        meta=getattr(b,'building_meta_data',{})
        try: header=float(meta.get('header_resistance',0.)) if isinstance(meta,dict) else 0.
        except (ValueError,TypeError):header=math.nan
        # A partial true transition itself is evidence, even before V68's
        # mode label is updated later in this same call. Keep that evidence,
        # but do not activate service-reference/retention until lag confirmed.
        if self.instant_boiler is not False or rise is None or fall is None or header!=0.:
            self._service_rates=None;self._service_reference=actual;return
        self._service_rates=(rise,fall)
        ref=self._service_reference
        # Exact observation resynchronization before the first hold and once
        # both tanks reach a common command. Never estimate a reference warmer
        # than physically measured water.
        if (ref is None or self._service_native is None or not math.isfinite(old)
            or cmd is None or abs(ref-old)<=1e-4 and abs(cmd-self._service_native)<=1e-4):
            ref=actual
        else:
            ref=_service_slew(ref,self._service_native,rise,fall)
        self._service_reference=min(actual,float(np.clip(ref,310.,350.)))
        self.service_max_reference_gap_K=max(self.service_max_reference_gap_K,actual-self._service_reference)

    def _service_tank_for_planning(self):
        """Conservative capacity reference, separate from actual ctx/history."""
        if self._service_rates is None or self._service_reference is None:return self.ctx_tank
        return min(self.ctx_tank,self._service_reference)

    def reconcile_pending_heat(self,baseline,measured):
        # Physical coil input is the measured tank BEFORE the command; the
        # next sensor reading includes the intervening tank slew. Preserve the
        # true previous input and representable flow in pending reconstruction,
        # not the subsequently warmed tank. No synthetic reference is a label.
        saved=self._service_pending;self._service_pending=None
        if saved is not None and self.response is not None and self.baseline is baseline and math.isfinite(measured) and 310.<=measured<=350.:
            air,supply,actual_flow,input_tank=saved
            q=_service_reheat(actual_flow,air,supply,input_tank,self.WATER,self.DISCHARGE)
            self.response.pending=(air*supply+q,air)
            self.previous_valves=None
            return
        super().reconcile_pending_heat(baseline,measured)

    def _service_allocate(self,b,result):
        """Preserve service at a conservative reference tank while retaining
        hotter physical storage. Same AHU/fan/SAT/dampers/outdoor-air delivery;
        only inverse hot-water flow and corresponding true pending prediction.
        Never lower the physical tank's active heat setpoint.
        """
        r=self.response
        if (self._service_rates is None or self._service_reference is None or
                self._service_native is None or r is None or self.baseline is not b
                or self.instant_boiler is not False or self.ctx_outdoor is None or
                b.water_run is None or b.water_pressure is None or b.water_supply is None):return
        c=result['continuous_action'];d=result['discrete_action']
        if not d[b.water_run] or self._service_native<349.999:return
        if r.prev_current is None or r.pending is None:return
        # Pinned coil uses the pre-command measured tank, while post-step
        # observable tank reflects the new command's lag (causally verified).
        actual=self.ctx_tank;ref=self._service_reference
        if actual<=ref+1e-4:return
        _,air=r.pending;air=np.asarray(air,dtype=float)
        supply=np.zeros_like(air);ids=[]
        for i,u in enumerate(b.ahus):
            if any(u.get(k) is None for k in ('pressure','supply','recirc','run')):return
            ids.extend(z['valve'] for z in u['zones'])
            sl=self.slices[id(u)];T=np.asarray(r.prev_current[sl],dtype=float)
            rr=min(self.hvac_id.max_recirc,float((c[u['recirc']]+1.)/2.))
            sa=float(295.+10.*c[u['supply']])
            supply[sl]=min(sa,rr*float(T@self.areas[id(u)])+(1.-rr)*self.ctx_outdoor[i])
        if len(ids)!=len(air) or any(j is None for j in ids) or not np.all(np.isfinite(supply)):return
        native_flow=self._normalized_flow(c,ids,b.water_pressure)
        z=_service_match(native_flow,air,supply,ref,actual,self.WATER,self.DISCHARGE)
        if z is None:return
        new,heat=z;peak=float(new.max())
        if peak<=0. or not np.any(new<native_flow-1e-8):return
        scale=max(.001,peak)
        c[b.water_pressure]=np.clip(2.*scale**2-1.,-1.,1.)
        c[ids]=np.clip(2.*new/scale-1.,-1.,1.)
        effective=self._normalized_flow(c,ids,b.water_pressure)
        effective_heat=_service_reheat(effective,air,supply,actual,self.WATER,self.DISCHARGE)
        # Use actual representable commands and the measured coil input in
        # the next sensor-aligned adaptation, rather than reference labels.
        r.pending=(air*supply+effective_heat,air)
        self._service_pending=(air.copy(),supply,effective.copy(),actual)
        self.previous_valves=effective
        actual_strong=effective>=.6
        if self._v68_previous_strong is not None:
            self._v68_previous_strong=actual_strong
        if self._v68_command_fifo[-1] is not None:
            strong,weather,tank,temp=self._v68_command_fifo[-1]
            self._v68_command_fifo[-1]=(strong&actual_strong,weather,tank,temp)
        self.service_compensated_steps+=1
        self.service_max_coil_error_kw=max(self.service_max_coil_error_kw,float(np.max(np.abs(effective_heat-heat))))
