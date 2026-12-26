"""V74 experiment: evaluate service alternatives against executed native AHU dispatch.

Readiness forecasts create hypotheses; do not directly alter service targets.
Vacancy selection, equipment guards and tank transaction remain native.
"""
V74_SERVICE_ENABLED = True

class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def _v73_plan_targets(self, baseline, now, soon, people, low, high, current, idle):
        # Keep original intent support checks and causal history but do not
        # execute any target corrections before the marginal comparison.
        super()._v73_plan_targets(baseline, now, soon, people, low, high, current, idle)
        self._v73_planner_diag.pop('active_target_rooms', None)
        return low, high

    def _pre_recovery_targets(self, outside, current, idle, sl, baseline):
        # Pure native recovertargets; do not change pre-opening control in this
        # first active-service-only experiment. Preserve V73 intent diagnostics.
        intent = self._v73_planning_intent
        try:
            self._v73_planning_intent = None
            return super()._pre_recovery_targets(outside, current, idle, sl, baseline)
        finally:
            self._v73_planning_intent = intent

    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete, *, flush_only=False):
        result = super().dispatch(unit, outside, current, demand, lower, low, high,
                                  continuous, discrete, flush_only=flush_only)
        sl = self.slices.get(id(unit))
        if (not V74_SERVICE_ENABLED or sl is None or flush_only or not self.ctx_now
                or self.ctx_empty or self.ctx_eod_off or self._v73_planning_intent is None
                or not discrete[unit['run']] or not self.mpc_enabled):
            return result
        self._v73_note('v74_service_comparison_calls')
        try:
            evaluated = self._v74_compare_service(unit, outside, current, demand, lower, low, high,
                                                  continuous, discrete, result, sl)
        except Exception:
            self._v73_note('v74_score_exception')
            return result
        if evaluated is None:
            return result
        sat, recirc, peak, damper, air, valve, supply, label = evaluated
        # Commit only after every check succeeds. Keep native on/off; parent
        # will issue one shared water pressure from ALL returned absolute valves.
        continuous[unit['pressure']] = np.clip(.2 * peak ** 2 - 1., -1., 1.)
        continuous[unit['supply']] = np.clip((sat-295.)/10., -1., 1.)
        continuous[unit['recirc']] = np.clip(2.*recirc - 1., -1., 1.)
        for zone, opening in zip(unit['zones'], damper):
            continuous[zone['damper']] = np.clip(2.*opening-1.,-1.,1.)
        heat = np.minimum(valve*self.WATER*max(0.,350.-supply),
                          air*np.maximum(0.,self.DISCHARGE-supply))
        self._v73_note('v74_service_changes')
        self._v73_note('v74_selected_'+label)
        # Reuse the native active-target diagnostic counter to denote candidate
        # activation (not target tightening).
        self._v73_note('active_target_rooms', int(np.count_nonzero(
            (air != result[0]) | (valve != result[2]))))
        return air, air*supply+heat, valve

    def _v74_compare_service(self, unit, outside, current, demand, lower, low, high, c, d, native, sl):
        b = self.baseline
        real_low, real_high = map(float,b.comfort)
        gain = self.response.gain[sl]
        sigma = self.response.sigma[sl]
        mem = self.response.memory[sl]
        idle = low - gain*lower
        n = len(current)
        urgency = self._v73_planning_intent['urgency'][sl]
        arrays = (current, demand, low, high, gain, sigma, mem, idle, urgency, native[0], native[2])
        if (any(np.shape(x)!=(n,) or not np.isfinite(x).all() for x in arrays)
                or np.any(gain<=0.) or np.any(sigma<0.) or np.any(low>high)
                or not np.isfinite(self.ctx_tank) or not 310.<=self.ctx_tank<=350.
                or not np.isfinite(outside) or np.any(urgency<0.) or np.any(urgency>1.)):
            self._v73_note('v74_invalid_input'); return None
        vacant=(low<real_low-.5)&(high>real_high+.5)
        if any(self._emergency_risk(current,idle,~vacant,real_low,real_high,True)):
            self._v73_note('v74_native_emergency'); return None
        if not np.any(~vacant):
            return None
        area=self.areas[id(unit)]
        returning=float(np.dot(area,current))
        sat=295.+10.*float(c[unit['supply']])
        recirc=(float(c[unit['recirc']])+1.)/2.
        if not all(map(math.isfinite,(sat,recirc,float(c[unit['pressure']])))):
            return None
        peak=math.sqrt(max(0.,5.*(float(c[unit['pressure']])+1.)))
        damper=np.array([(float(c[z['damper']])+1.)/2. for z in unit['zones']])
        air=np.asarray(native[0],dtype=float)
        valve=np.asarray(native[2],dtype=float)
        if (peak<=0. or not np.allclose(air,self.AIR*peak*damper,rtol=2e-6,atol=2e-6)
                or np.any(valve<0.) or np.any(valve>1.)):
            self._v73_note('v74_native_physics_mismatch');return None
        # Since AHUs are evaluated sequentially and share one pump, each
        # accepted first action must be componentwise no worse in *sum/max
        # absolute valve opening*. That is sufficient for nonincrease of
        # sum(openings) * global_max(openings)^2, not proof of actual meters.
        # The constraint also bars a new water demand on an originally dry AHU.
        native_sum, native_max=float(valve.sum()),float(valve.max())
        rows=[(sat,min(recirc,.70),peak,damper,self.AIR*peak*damper,valve,'native')]
        # Existing uncertainty-adaptive margin determines the largest safe
        # signed move: no room is deliberately moved outside the comfort band,
        # and admitted vacant bands are unchanged.
        safe_margin=np.clip(self.base_margin+self.sigma_mult*sigma,.015,.095)
        active=~vacant
        # Test native V73 tightening as hypothesis, not a command, alongside
        # relaxation toward the uncertainty-adaptive boundary and a midpoint.
        q,_=_v73_tighten_band(self,b,sl,current,idle,low,high,urgency,True)
        proposals=[]
        if q is not None:proposals.append(('ready',q[0],q[1]))
        target_lo=np.where(active,np.minimum(low,np.maximum(real_low,real_low+safe_margin*(1.-urgency))),low)
        target_hi=np.where(active,np.maximum(high,np.minimum(real_high,real_high-safe_margin*(1.-urgency))),high)
        proposals += [('trim',target_lo,target_hi),('trim_mid',.5*(low+target_lo),.5*(high+target_hi))]
        limits=self._running_limits()
        for kind,a,z in proposals:
            if np.array_equal(a,low) and np.array_equal(z,high):continue
            if (np.any(a>z) or not np.array_equal((a<real_low-.5)&(z>real_high+.5),vacant)):
                continue
            l=(a-idle)/gain
            new=np.clip(np.zeros(n),l,(z-idle)/gain)
            # Do not create a new demand or reverse any room's native demand.
            if np.any((demand==0.)&(new!=0.)) or np.any(demand*new<0.):continue
            rr,ss,cc,pp,dd,aa,vv,labels=self._build_candidates(
                 outside,returning,current,idle,gain,a,z,real_low,real_high,new,l,vacant)
            for i in np.flatnonzero(rr):
                r,p,dm,ar,vl=cc[i],pp[i],dd[i],aa[i],vv[i]
                if limits is not None:
                    r,p,dm,ar,vl=self._project_running(limits,r,p,ar,ss[i],returning,outside,l,a)
                # Air and valve arrays are checked using the same physical
                # coordinate system as the baseline. Do not retain duplicate
                # alternatives (e.g. minimum damper or saturated valve).
                if (not all(np.isfinite(v).all() for v in (dm,ar,vl))
                        or not np.isfinite([ss[i],r,p]).all() or p<=0. or p>math.sqrt(10.)
                        or ss[i]<285. or ss[i]>305. or r<0. or r>.70
                        or np.any(dm<0.) or np.any(dm>1.) or np.any(vl<0.) or np.any(vl>1.)
                        or not np.allclose(ar,self.AIR*p*dm,rtol=1e-8,atol=1e-8)
                        or vl.sum()>native_sum+1e-12 or vl.max()>native_max+1e-12):
                    continue
                # Compare the representable float32 air-side commands,
                # not the pre-quantization model. Actual common water
                # pressure is still projected by the parent later.
                qs=295.+10.*float(np.float32((ss[i]-295.)/10.))
                qr=(float(np.float32(2.*r-1.))+1.)/2.
                qp=math.sqrt(max(0.,5.*(float(np.float32(.2*p*p-1.))+1.)))
                qd=(np.asarray(2.*dm-1.,dtype=np.float32).astype(float)+1.)/2.
                qar=self.AIR*qp*qd
                # Use physical max recirculation even if normalized rounding
                # rounds upward by a fraction of a command ULP.
                qr=min(qr,.70)
                row=(qs,qr,qp,qd,qar,vl,kind+'_'+labels[i])
                if any(np.allclose(row[:3],old[:3],rtol=0.,atol=1e-10)
                       and np.allclose(row[3],old[3],rtol=0.,atol=1e-10)
                       and np.allclose(row[5],old[5],rtol=0.,atol=1e-10) for old in rows):
                    continue
                rows.append(row)
        if len(rows)==1:
            self._v73_note('v74_no_alternative');return None
        self._v73_note('v74_distinct_alternatives',len(rows)-1)
        w_elec,w_gas,occ,te,tg,ts=self._step_weights(self.horizon,self.ctx_now,self.ctx_soon)
        # ALL first-action candidates share the same untouched native targets
        # and continuation policy, so scores are comparable.
        result=self._v74_rollout_score(
            np.ones(len(rows),bool),np.array([r[0] for r in rows]),
            np.array([r[1] for r in rows]),np.array([r[2] for r in rows]),
            np.stack([r[4] for r in rows]),np.stack([r[5] for r in rows]),outside,
            area,current,idle,gain,mem,real_low,real_high,low,high,safe_margin,vacant,
            w_elec,w_gas,occ,te,tg,ts,sl,False)
        scores,resources,cold,hot=result
        if (not np.isfinite(scores[0]) or not np.isfinite(resources[0]).all()
                or not np.isfinite(cold[0]).all() or not np.isfinite(hot[0]).all()):
            self._v73_note('v74_native_unscorable');return None
        # No extra predicted true comfort excursion in either uncertainty
        # corner, any room (including admitted vacant), at any occupied step.
        # No extra weighted operating resource use; use native relative gain
        # hurdle and terminal value rather than treating a margin as reward.
        feasible=np.isfinite(scores)&np.isfinite(resources).all(axis=1)
        feasible &= np.all(resources<=resources[0]+1e-12,axis=1)
        feasible &= np.all(cold<=cold[0]+1e-10,axis=(1,2,3))
        feasible &= np.all(hot<=hot[0]+1e-10,axis=(1,2,3))
        feasible &= scores < scores[0]*(1.-self.min_gain_frac)-1e-8
        feasible[0]=False
        if not np.any(feasible):
            self._v73_note('v74_no_supported_gain');return None
        k=int(np.argmin(np.where(feasible,scores,np.inf)))
        sat,recirc,peak,damper,air,valve,label=rows[k]
        return sat,recirc,peak,damper,air,valve,min(sat,recirc*returning+(1.-recirc)*outside),label

    def _v74_rollout_score(
        self,
        run0, sat0, recirc0, peak0, air0, valve0,
        outside,
        weights_area,
        current,
        idle,
        gain,
        mem,
        real_low,
        real_high,
        inner_low,
        inner_high,
        safe_margin,
        vacant,
        w_elec,
        w_gas,
        occ,
        term_elec,
        term_gas,
        term_scale,
        sl,
        forecast_risk,
    ):
        limits = self._running_limits()
        max_recirc = min(0.70, limits.max_recirc) if limits else 0.70
        min_peak = limits.min_peak if limits else 1.0
        min_damper = limits.min_damper if limits else 0.10
        n_cand = len(run0)
        n_z = len(current)
        n_rows = 2 * n_cand
        ret_off = np.tile(np.array([-0.25, 0.25]), n_cand)
        drift_off = np.tile(np.array([-1., 1.]), n_cand)[:, None] * np.maximum(.02, self.response.sigma[sl])[None,:]

        run_s = np.repeat(run0, 2)
        sat_s = np.repeat(sat0, 2)
        recirc_s = np.repeat(recirc0, 2)
        peak_s = np.repeat(peak0, 2)
        air_s = np.repeat(air0, 2, axis=0)
        valve_s = np.repeat(valve0, 2, axis=0)

        x = np.broadcast_to(current, (n_rows, n_z)).copy()
        free = np.broadcast_to(idle, (n_rows, n_z)).copy()
        g = gain[None, :]
        m = mem[None, :]
        inv_g = 1.0 / g
        inv_air = 1.0 / self.AIR
        w_a = weights_area
        any_vacant = bool(np.any(vacant))
        occ_mask = (~vacant).astype(float)[None, :] if any_vacant else None

        widen = self.vacant_widen_k if self.tail_safe else 4.0
        safe_lo = np.where(vacant, real_low - widen, real_low + safe_margin)[None, :]
        safe_hi = np.where(vacant, real_high + widen, real_high - safe_margin)[None, :]
        score_lo = np.where(vacant, real_low - widen, real_low)[None, :]
        score_hi = np.where(vacant, real_high + widen, real_high)[None, :]
        in_lo = inner_low[None, :]
        in_hi = inner_high[None, :]

        n_occ_rooms = self._effective_occ_rooms()
        w_comf = self.comfort_risk_mult * 0.6 / (5.0 * n_occ_rooms)
        max_flow_cap = self.MAX_FLOW_M3_S
        if self.adaptive_hvac and self.hvac_id is not None and self._cur_ahu_idx is not None:
            max_flow_cap = self.hvac_id.get_ahu_max_flow(self._cur_ahu_idx, emergency=False)
        max_air_kw_k = max_flow_cap * self.AIR_RHO_CP
        fan_coeff = 200.0 / (1000.0 * self.FAN_EFF * self.AIR_RHO_CP)
        pump_coeff = (0.108 * math.sqrt(20.0) / 3600.0) * (2000.0 / 0.98)

        total_cost = np.zeros(n_rows, dtype=float)
        valid = np.ones(n_rows, dtype=bool)
        first_true_dev = np.zeros(n_rows, dtype=float)
        resource = np.zeros((n_rows,2))
        cold_path = np.zeros((n_rows,self.horizon,n_z))
        hot_path = np.zeros_like(cold_path)
        # Cold tank bound for the first candidate step; retain native modeled
        # command-temperature for subsequent shared target continuation.
        first_tank = np.tile([min(350.,self.ctx_tank),350.],n_cand)[:,None]
        if self.instant_boiler is True:
            first_tank[:] = 350.

        for h in range(self.horizon):
            if h > 0:
                # The first step already includes wall exchange in idle.
                if self.response.geometry_control and self.response.wall_forecast is not None:
                    free = free + self.response.walls.drift(x, outside, sl, self.response.prev_current)
                if not occ[h]:
                    x_next = free
                    free_next = free + m * (x_next - x)
                    x, free = x_next, free_next
                    continue
                lower_h = (in_lo - free) * inv_g
                upper_h = (in_hi - free) * inv_g
                dem_h = np.clip(0.0, lower_h, upper_h)
                if self.coast_enabled:
                    can_coast = np.all(free >= safe_lo, axis=1) & np.all(free <= safe_hi, axis=1)
                    run_s = (~can_coast) & (np.max(np.abs(dem_h), axis=1) >= 0.06)
                else:
                    run_s = np.max(np.abs(dem_h), axis=1) >= 0.06

                if not np.any(run_s):
                    x_next = free
                    free_next = free + m * (x_next - x)
                    dev = np.maximum(0.0, np.maximum(score_lo - x_next, x_next - score_hi))
                    if any_vacant:
                        dev_occ = dev * occ_mask
                    else:
                        dev_occ = dev
                    shortfall = np.where(dev_occ <= 5.0, dev_occ, 5.0 + ((dev_occ - 5.0) ** 2) * 0.2)
                    if self.tail_safe:
                        barrier = self.tail_barrier_weight * (np.maximum(0.0, dev_occ - self.tail_barrier_k) ** 2)
                        shortfall = shortfall + barrier
                        if any_vacant:
                            vac_dev = np.maximum(0.0, np.maximum(real_low - self.vacant_fence - x_next, x_next - (real_high + self.vacant_fence)))
                            vac_pen = 0.08 * vac_dev + 2.5 * (np.maximum(0.0, vac_dev - 0.5) ** 2)
                            shortfall = shortfall + vac_pen * (1.0 - occ_mask)
                    total_cost += w_comf * shortfall.sum(axis=1)
                    cold_path[:,h,:] = np.maximum(0.,real_low-x_next)
                    hot_path[:,h,:] = np.maximum(0.,x_next-real_high)
                    x, free = x_next, free_next
                    continue

                ret_h = x @ w_a
                cool_mode = (dem_h.min(axis=1) < -0.04) & (dem_h.max(axis=1) < 0.15)
                sat_s = np.where(cool_mode, 285.0, 305.0)
                econ = cool_mode & (outside < ret_h - 1.0)
                recirc_s = np.where(
                    econ,
                    np.clip((285.0 - outside) / np.maximum(0.5, ret_h - outside), 0.0, max_recirc),
                    max_recirc,
                )
                mix_h = recirc_s * ret_h + (1.0 - recirc_s) * outside
                sup_h = np.minimum(sat_s, mix_h)[:, None]

                heat_f = np.maximum(0.0, dem_h) / np.maximum(1.0, self.DISCHARGE - np.maximum(x, in_lo))
                cool_f = np.maximum(0.0, -dem_h) / np.maximum(1.0, np.minimum(x, in_hi) - sup_h)
                flow_h = np.minimum(1.60, np.maximum(heat_f, cool_f) * inv_air)
                peak_s = np.maximum(min_peak, flow_h.max(axis=1))
                air_s = (self.AIR * peak_s[:, None]) * np.maximum(min_damper, flow_h / peak_s[:, None])
                air_s[~run_s] = 0.0

                reh_h = np.clip(lower_h - air_s * (sup_h - in_lo), 0.0, air_s * (self.DISCHARGE - sup_h))
                valve_s = np.minimum(1.0, reh_h / (self.WATER * np.maximum(1.0, 350.0 - sup_h)))
                valve_s[~run_s] = 0.0

            total_air = air_s.sum(axis=1)
            valid &= total_air <= max_air_kw_k

            ret_actual = (x @ w_a) + ret_off
            mixed = recirc_s * ret_actual + (1.0 - recirc_s) * outside
            supply = np.minimum(sat_s, mixed)
            supply_col = supply[:, None]

            any_valve = bool(np.any(valve_s > 1e-6))
            if any_valve:
                reheat_kw = np.minimum(
                    valve_s * (self.WATER * np.maximum(0.0, (first_tank if h==0 else 350.) - supply_col)),
                    air_s * np.maximum(0.0, self.DISCHARGE - supply_col),
                )
                reheat_kw[~run_s] = 0.0
                intercept = air_s * supply_col + reheat_kw
                gas_kw = reheat_kw.sum(axis=1)
                v_max = valve_s.max(axis=1)
                pump_kw = np.where(
                    v_max > 1e-6,
                    valve_s.sum(axis=1) * pump_coeff * (np.maximum(1e-3, v_max) ** 2),
                    0.0,
                )
            else:
                intercept = air_s * supply_col
                gas_kw = 0.0
                pump_kw = 0.0

            x_next, free_next = self._advance(x, free + drift_off if h == 0 else free, g, m, air_s, intercept)

            if h == 0 and forecast_risk:
                # A normal running action must clear the warning under both
                # return-air and drift perturbations, with a cold tank check.
                tank = 350.0 if self.instant_boiler is True else np.minimum(350.0, self.ctx_tank)
                safe_heat = np.minimum(valve_s * self.WATER * np.maximum(0., tank - supply_col),
                                       air_s * np.maximum(0., self.DISCHARGE - supply_col))
                cold = (free + drift_off + g * (air_s * supply_col + safe_heat)) / (1.0 + g * air_s)
                tolerance = np.where(vacant, self.vacant_limit - 0.2, 0.5)
                valid &= run_s & np.all(
                    (cold >= real_low - tolerance) & (x_next <= real_high + tolerance), axis=1
                )

            fan_kw = total_air * (fan_coeff * (peak_s ** 2) * (2.0 - recirc_s))
            chill_kw = total_air * (np.maximum(0.0, mixed - supply) / self.COOL_COP)
            resource[:,0] += w_elec[h] * (fan_kw + chill_kw + pump_kw)
            resource[:,1] += w_gas[h] * gas_kw
            step_loss = w_elec[h] * (fan_kw + chill_kw + pump_kw) + w_gas[h] * gas_kw

            if occ[h]:
                cold_path[:,h,:] = np.maximum(0.,real_low-x_next)
                hot_path[:,h,:] = np.maximum(0.,x_next-real_high)
                dev = np.maximum(0.0, np.maximum(score_lo - x_next, x_next - score_hi))
                if any_vacant:
                    dev_occ = dev * occ_mask
                else:
                    dev_occ = dev
                shortfall = np.where(dev_occ <= 5.0, dev_occ, 5.0 + ((dev_occ - 5.0) ** 2) * 0.2)
                if self.tail_safe:
                    # Sharp pre-cliff barrier past 2.5 K + steep quadratic fence on vacant rooms past 3.5 K.
                    shortfall = shortfall + self.tail_barrier_weight * (
                        np.maximum(0.0, dev_occ - self.tail_barrier_k) ** 2
                    )
                    if any_vacant:
                        vac_dev = np.maximum(0.0, np.maximum(real_low - self.vacant_fence - x_next, x_next - (real_high + self.vacant_fence)))
                        vac_pen = 0.08 * vac_dev + 2.5 * (np.maximum(0.0, vac_dev - 0.5) ** 2)
                        shortfall = shortfall + vac_pen * (1.0 - occ_mask)
                step_loss += w_comf * shortfall.sum(axis=1)
                if h == 0:
                    if self.tail_safe and any_vacant:
                        vac_excess = np.maximum(0.0, np.maximum(real_low - self.vacant_limit - x_next, x_next - (real_high + self.vacant_limit))) * (1.0 - occ_mask)
                        first_true_dev = np.maximum(dev_occ, vac_excess).max(axis=1)
                    else:
                        first_true_dev = dev_occ.max(axis=1)

            total_cost += step_loss
            x, free = x_next, free_next

        if term_scale > 0.0 and occ[self.horizon]:
            x_end = x.reshape(n_cand, 2, n_z)
            free_end = free.reshape(n_cand, 2, n_z)
            d_th = (x_end - x_end[0:1]) * inv_g[None, :, :]
            drift_end = free_end - x_end
            is_warm = (drift_end > 0.005) | ((outside > real_high - 1.5) & (drift_end >= -0.005))
            is_cold = (drift_end < -0.005) | ((outside < real_low - 1.5) & (drift_end <= 0.005))

            ret_nom = float(np.dot(weights_area, current))
            mix_nom = 0.70 * ret_nom + 0.30 * outside
            inv_eta_heat = max(1.0, (self.DISCHARGE - mix_nom) / max(1.0, self.DISCHARGE - real_low))
            inv_eta_cool = max(0.0, (mix_nom - 285.0) / max(1.0, real_high - 285.0))
            if outside < ret_nom - 1.0:
                mix_econ = min(mix_nom, max(285.0, outside))
                inv_eta_cool = max(0.0, (mix_econ - 285.0) / max(1.0, real_high - 285.0))

            c_cool = term_scale * (term_elec / self.COOL_COP) * inv_eta_cool
            c_heat = term_scale * term_gas * inv_eta_heat
            disc = self.terminal_discount
            cool_term = np.where(d_th >= 0.0, d_th * c_cool, d_th * (c_cool * disc))
            heat_term = np.where(d_th <= 0.0, (-d_th) * c_heat, (-d_th) * (c_heat * disc))
            term = np.where(is_warm, cool_term, np.where(is_cold, heat_term, 0.0))
            if any_vacant:
                term *= occ_mask[None, :, :]
            total_cost += term.sum(axis=2).reshape(n_rows)

        cost_mat = total_cost.reshape(n_cand, 2)
        valid_cand = valid.reshape(n_cand, 2).all(axis=1)
        worst_cost = np.max(cost_mat, axis=1)
        first_td = np.max(first_true_dev.reshape(n_cand, 2), axis=1)
        if self.tail_safe:
            # Tightens step-0 allowance linearly to 0.0 K once any zone is >= 1.0 K out of band.
            allow_extra = self.max_step0_dev * float(np.clip((1.0 - first_td[0]) / 0.75, 0.0, 1.0))
        else:
            allow_extra = self.max_step0_dev
        valid_cand &= first_td <= first_td[0] + allow_extra
        return (np.where(valid_cand, worst_cost, np.inf),
                resource.reshape(n_cand,2,2).max(axis=1),
                cold_path.reshape(n_cand,2,self.horizon,n_z),
                hot_path.reshape(n_cand,2,self.horizon,n_z))


class TransferPolicy(TransferPolicy):
    """Native V72 occupancy + V74 active-service marginal selection."""
    pass
