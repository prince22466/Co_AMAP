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
        # New round-2 hypothesis bank, independent of signed target changes.
        # Optimize fan pressure for preserved *commanded* ventilation and SAT
        # at fixed airflow by analytically preserving nominal coil+air service.
        # Retain exact original guards and score continuation below.
        ref=rows[0];sat0,rc0,pk0,dm0,ar0,vl0,_=ref
        min_peak=limits.min_peak if limits is not None else 1.
        min_damper=limits.min_damper if limits is not None else .10
        # Minimum pressure capable of supplying the same flow to every room.
        target_peak=max(min_peak,float(np.max(ar0))/self.AIR)
        # Round upwards if the nearest representable pressure cannot supply
        # the hottest/most demanding room. Do not reduce ventilation on purpose.
        p32=np.float32(.2*target_peak**2-1.)
        if math.sqrt(max(0.,5.*(float(p32)+1.)))<target_peak:
            p32=np.nextafter(p32,np.float32(np.inf))
        pknew=math.sqrt(max(0.,5.*(float(p32)+1.)))
        if pknew<pk0-1e-8 and pknew>=min_peak-1e-8:
            dm_req=ar0/(self.AIR*pknew)
            if np.all(dm_req>=min_damper-1e-8) and np.all(dm_req<=1.+1e-9):
                dmnew=(np.asarray(2.*np.clip(dm_req,min_damper,1.)-1.,dtype=np.float32).astype(float)+1.)/2.
                arnew=self.AIR*pknew*dmnew
                if np.allclose(arnew,ar0,atol=2e-7,rtol=2e-7):
                    rows.append((sat0,rc0,pknew,dmnew,arnew,vl0,'equiv_pressure'))
                    self._v73_note('v74_equiv_pressure_proposals')

        mixed=rc0*returning+(1.-rc0)*outside
        supply0=min(sat0,mixed)
        nominal_tank=350. if self.instant_boiler is True else self.ctx_tank
        old_heat=np.minimum(vl0*self.WATER*max(0.,nominal_tank-supply0),
                            ar0*max(0.,self.DISCHARGE-supply0))
        positive=ar0>1e-9
        if positive.any():
            # No room with zero reheat may be given warmer air at the same
            # airflow. The tightest room determines the maximum common SAT.
            bump=min(max(0.,mixed-supply0),max(0.,305.-supply0),
                     max(0.,float(np.min(old_heat[positive]/ar0[positive]))))
            if bump>1e-5:
                for frac in (.5,1.):
                    sat_new=295.+10.*float(np.float32((supply0+frac*bump-295.)/10.))
                    supply_new=min(mixed,sat_new)
                    req=old_heat-ar0*(supply_new-supply0)
                    cap=self.WATER*max(0.,nominal_tank-supply_new)
                    if (supply_new<=supply0 or not 285.<=sat_new<=305. or cap<=0.
                            or np.any(req< -1e-8) or np.any(req>ar0*max(0.,self.DISCHARGE-supply_new)+1e-8)):
                        continue
                    vnew=np.maximum(0.,req)/cap
                    if (np.max(vnew)>native_max+1e-12 or vnew.sum()>native_sum+1e-12 
                            or np.max(vnew)>1. or not np.isfinite(vnew).all()):
                        continue
                    rows.append((sat_new,rc0,pk0,dm0,ar0,vnew,'equiv_warm_sat'))
                    self._v73_note('v74_equiv_sat_proposals')
        # Round 3: expand physically service-equivalent warmer SAT
        # through increased airflow where required. No room's native airflow
        # is deliberately reduced, and inverse coil heat preserves nominal
        # first-step native thermal service under the estimated tank.
        if positive.any() and mixed>supply0+1e-5:
            ref_temp=(idle+gain*(ar0*supply0+old_heat))/(1.+gain*ar0)
            q=(ref_temp-idle)/gain
            # Maximum safe normal flow and common fan pressure constraints.
            maxcap=self.MAX_FLOW_M3_S
            if self.adaptive_hvac and self.hvac_id is not None:
                maxcap=self.hvac_id.get_ahu_max_flow(self._cur_ahu_idx,emergency=False)
            max_air=float(maxcap)*self.AIR_RHO_CP
            # Thermal balance gives upper bound where a cooling demand cannot
            # be provided even at the total AHU airflow ceiling.
            cool=q<0.
            upper=min(305.,mixed)
            if cool.any() and max_air>0.:
                upper=min(upper,float(np.min(ref_temp[cool]+q[cool]/max_air)))
            targets=set(s for s in self.SAT_CANDIDATES if supply0<s<=upper)
            if upper>supply0:targets.update((upper,.5*(upper+supply0)))
            for t_sat in sorted(targets):
                sat_new=295.+10.*float(np.float32((t_sat-295.)/10.))
                supply_new=min(sat_new,mixed)
                gap=ref_temp-supply_new
                if np.any(cool & (gap<=0.)) or supply_new<=supply0:continue
                with np.errstate(divide='ignore',invalid='ignore'):
                    required=np.where(cool,np.maximum(0.,-q/np.maximum(gap,1e-12)),0.)
                ar_req=np.maximum(ar0,required)
                pk=max(min_peak,float(np.max(ar_req))/self.AIR)
                if pk>1.60:continue # existing normal-dispatch bound
                par=np.float32(.2*pk**2-1.)
                if math.sqrt(max(0.,5.*(float(par)+1.)))<pk:
                    par=np.nextafter(par,np.float32(np.inf))
                pk=math.sqrt(max(0.,5.*(float(par)+1.)))
                dm_req=np.clip(ar_req/(self.AIR*pk),min_damper,1.)
                dm=(np.asarray(2.*dm_req-1.,dtype=np.float32).astype(float)+1.)/2.
                ar=self.AIR*pk*dm
                if (ar.sum()>max_air or np.any(ar<ar0-2e-7) or np.any(ar<ar_req-2e-7)):
                    continue
                new_heat=q-ar*(supply_new-ref_temp)
                cap=self.WATER*max(0.,nominal_tank-supply_new)
                if (cap<=0. or np.any(new_heat< -2e-7) or 
                        np.any(new_heat>ar*max(0.,self.DISCHARGE-supply_new)+1e-8)):
                    continue
                vnew=np.maximum(0.,new_heat)/cap
                if (not np.isfinite(vnew).all() or np.max(vnew)>native_max+1e-12
                        or vnew.sum()>native_sum+1e-12 or np.max(vnew)>1.):
                    continue
                row=(sat_new,rc0,pk,dm,ar,vnew,'equiv_warm_sat_more_air')
                if any(np.allclose(row[:3],old[:3],rtol=0.,atol=1e-10)
                       and np.allclose(row[3],old[3],rtol=0.,atol=1e-10)
                       and np.allclose(row[5],old[5],rtol=0.,atol=1e-10) for old in rows):
                    continue
                rows.append(row)
                self._v73_note('v74_equiv_more_air_proposals')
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
        finite=np.isfinite(scores)&np.isfinite(resources).all(axis=1)
        resources_ok=np.all(resources<=resources[0]+1e-12,axis=1)
        cold_ok=np.all(cold<=cold[0]+1e-10,axis=(1,2,3))
        hot_ok=np.all(hot<=hot[0]+1e-10,axis=(1,2,3))
        gain_ok=scores < scores[0]*(1.-self.min_gain_frac)-1e-8
        feasible=np.ones(len(scores),dtype=bool)
        feasible[0]=False
        for name,check in (('finite',finite),('resources',resources_ok),('cold',cold_ok),('hot',hot_ok),('gain',gain_ok)):
            self._v73_note('v74_reject_'+name,int(np.count_nonzero(feasible & ~check)))
            self._v73_note('v74_independent_fail_'+name,int(np.count_nonzero(~check[1:])))
            feasible &= check
        if not np.any(feasible):
            self._v73_note('v74_no_supported_gain');return None
        k=int(np.argmin(np.where(feasible,scores,np.inf)))
        sat,recirc,peak,damper,air,valve,label=rows[k]
        return sat,recirc,peak,damper,air,valve,min(sat,recirc*returning+(1.-recirc)*outside),label

class TransferPolicy(TransferPolicy):
    """Native V72 occupancy + V74 active-service marginal selection."""
    pass
