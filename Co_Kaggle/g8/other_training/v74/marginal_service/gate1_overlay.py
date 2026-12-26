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
