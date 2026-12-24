"""Standalone V73 actor extension; appended AFTER exact V71 controller cell.

Uses the independently implemented model helpers embedded by build_v73.py.
No simulator imports, private room labels, future weather, or reward callbacks.
The V71 outer measured-storage transaction remains the only tank guard.
"""


def _v73_native_index(cost, gain_floor):
    """Replicate inherited ordinary dispatch argmin and gain-floor fallback."""
    j = int(np.argmin(cost))
    if j != 0 and (not math.isfinite(float(cost[j])) or cost[j] >= cost[0] * (1.0 - gain_floor) - 1e-8):
        j = 0
    return j


def _v73_scalar(x):
    try:
        q = float(x)
        return q if math.isfinite(q) else None
    except (ValueError, TypeError, OverflowError):
        return None


def _v73_tick(actor, base, observation):
    try:
        hod, dow = actor._decode_time(base, observation)
        if dow is None or not math.isfinite(hod):
            return None
        return 288 * int(dow) + round(12 * hod) % 288
    except (AttributeError, ValueError, TypeError, IndexError, ArithmeticError):
        return None


def _v73_reception(actor, base, observation):
    """Public actual tank separate from V71's internal virtual observation."""
    try:
        idx = base.fields.get('hws_supply_water_temperature_sensor')
        return _v73_scalar(base._value(observation, idx)) if idx is not None else None
    except (AttributeError, ValueError, TypeError, IndexError, ArithmeticError):
        return None


def _v73_decode_running(actor, sat, recirc, peak, air):
    """Decode the exact float32 gateway air-side commands of a running plan.

    This is requested flow, not a simulator meter. It matches inherited
    pressure and room damper normalization. Reject impossible or clipped
    requests rather than claim intended continuous flow is delivered.
    """
    a = np.asarray(air, dtype=np.float64)
    if not (a.ndim == 1 and len(a) and np.isfinite(a).all() and np.all(a >= 0.)
            and np.isfinite([sat, recirc, peak]).all() and 285. <= sat <= 305.
            and 0. <= recirc <= 1. and 0. < peak <= math.sqrt(10.0) and actor.AIR > 0.):
        return None
    d = a / (actor.AIR * peak)
    if np.any(d < 0.) or np.any(d > np.nextafter(1., np.inf)):
        return None
    # Exactly as native dispatch; its output arrays are float32. Values
    # decoded back from gateway must respect the same running floors.
    pc = np.float32(np.clip(0.2 * peak ** 2 - 1.0, -1.0, 1.0))
    sc = np.float32(np.clip((sat - 295.0) / 10.0, -1.0, 1.0))
    rc = np.float32(np.clip(2.0 * recirc - 1.0, -1.0, 1.0))
    dc = np.clip(2.0 * d - 1.0, -1., 1.).astype(np.float32)
    pk = math.sqrt(5.0 * (float(pc) + 1.0))
    sd = 295.0 + 10.0 * float(sc)
    rd = 0.5 * (float(rc) + 1.0)
    dd = 0.5 * (dc.astype(float) + 1.0)
    aq = actor.AIR * pk * dd
    hv = actor.hvac_id
    min_peak = float(hv.min_peak) if hv is not None else 1.
    min_damper = float(hv.min_damper) if hv is not None else .10
    max_recirc = float(hv.max_recirc) if hv is not None else .70
    # Native simulator enforces floors at the physical boundary. Permit the
    # inevitable one representable command quantum for that boundary, but
    # never loosen a measured comfort threshold. Explicitly apply known
    # plant projection before computing requested OA.
    pmin = np.float32(np.clip(.2 * min_peak**2 - 1., -1., 1.))
    dmin = np.float32(np.clip(2. * min_damper - 1., -1., 1.))
    rmax = np.float32(np.clip(2. * max_recirc - 1., -1., 1.))
    if pc < pmin or np.any(dc < dmin) or rc > rmax:
        return None
    pk = max(pk, min_peak); dd = np.maximum(dd, min_damper); rd = min(rd, max_recirc)
    aq = actor.AIR * pk * dd
    return (sd, rd, pk, aq, (pc.tobytes(), sc.tobytes(), rc.tobytes(), dc.tobytes()))


def _v73_resource_features(actor, sat, recirc, peak, air, valve, cap_air):
    hv = actor.hvac_id
    max_recirc = float(hv.max_recirc) if hv is not None else .70
    a = np.asarray(air, dtype=float)
    v = np.asarray(valve, dtype=float)
    z = np.column_stack((
        (np.asarray(sat, dtype=float) - 295.) / 10.,
        2. * np.asarray(recirc, dtype=float) / max_recirc - 1. if max_recirc > 0. else np.zeros(len(a)),
        .2 * np.asarray(peak, dtype=float)**2 - 1.,
        2. * a.sum(axis=1) / cap_air - 1.,
        2. * v.mean(axis=1) - 1.,
    ))
    if not np.isfinite(z).all():
        raise ValueError('invalid native resource menu')
    return np.clip(z, -1., 1.)


def _v73_same_step_safe(actor, run, sat, recirc, peak, air, valve, current, idle, gain,
                        weights_area, outside, real_low, real_high, incumbent, challenger, cap_air, sigma):
    """Independent conservative same-state service admissibility test.

    No new off/on decisions, per-room requested OA non-decrease under any
    common proportional AHU cap (candidate total flow cannot grow), same
    local max effective water valve and no extra per-room water flow. Compare
    true-band cold/hot physical response in native return-corner forecasts,
    actual sensed tank and legal hot endpoint. This is a conservative model
    guard, NOT a proof of actual comfort; closed-loop test gates still apply.
    """
    i, j = int(incumbent), int(challenger)
    if not (run[i] and run[j] and math.isfinite(float(cap_air)) and cap_air > 0.):
        return False
    p = _v73_decode_running(actor, float(sat[i]), float(recirc[i]), float(peak[i]), air[i])
    q = _v73_decode_running(actor, float(sat[j]), float(recirc[j]), float(peak[j]), air[j])
    if p is None or q is None:
        return False
    vi, vj = np.asarray(valve[i], dtype=float), np.asarray(valve[j], dtype=float)
    if (vi.shape != vj.shape or vi.shape != p[3].shape or not np.isfinite(vi).all() or not np.isfinite(vj).all()
            or np.any(vi < 0.) or np.any(vi > 1.) or np.any(vj < 0.) or np.any(vj > 1.)
            or np.max(vi) != np.max(vj) or np.any(vj > vi)):
        return False
    # Exact same effective max in each changed AHU preserves the building
    # common pressure scale even when multiple units select a residual. No
    # modification of native final water/run/storage transaction is allowed.
    ai, aj = p[3], q[3]
    if (ai.sum() > cap_air or aj.sum() > cap_air or aj.sum() > ai.sum()
            or np.any(aj * (1. - q[1]) < ai * (1. - p[1]))):
        return False
    if p[4] == q[4] and np.array_equal(vi, vj):
        return False
    actual = actor._v73_raw_tank
    if actual is None or not 310. <= actual <= 350. or actor.ctx_tank != actual:
        return False
    x, f, g, wa, error = (np.asarray(z, dtype=float) for z in (current, idle, gain, weights_area, sigma))
    if (x.shape != ai.shape or any(z.shape != x.shape for z in (f,g,wa,error))
            or not all(np.isfinite(z).all() for z in (x,f,g,wa,error)) or np.any(g <= 0.) or np.any(error < 0.)):
        return False
    # Compare both sides of the actual true comfort band, for every room;
    # native vacancy labels do not waive this external resource guard.
    d = np.maximum(error, .02)  # .02 is the inherited native drift corner
    ret = float(x @ wa)
    for ret_off in (-.25, .25):  # inherited native return-air corners
        Si = min(p[0], p[1] * (ret + ret_off) + (1.-p[1]) * outside)
        Sj = min(q[0], q[1] * (ret + ret_off) + (1.-q[1]) * outside)
        # True physical V71 reheat model (water/air conductance bottleneck).
        # Include actual tank and hottest possible legal supply, and any coil
        # saturation breakpoints between them, not only nominal 350 K.
        points = {float(actual), 350.0}
        for air0, val, sup in ((ai, vi, Si), (aj, vj, Sj)):
            cond = np.minimum(actor.WATER * val, air0)
            cap = air0 * max(0., actor.DISCHARGE - sup)
            br = sup + np.divide(cap, cond, out=np.zeros_like(cond), where=cond > 0.)
            points.update(map(float, br[(cond > 0.) & (br > actual) & (br < 350.)]))
        # Temperatures are piecewise affine in tank temperature between
        # those coil breakpoints. Include each native/candidate crossing of
        # either comfort boundary within a linear segment as well; no
        # endpoint-only test can establish excursion dominance in between.
        t = np.asarray(sorted(points),dtype=float)[:,None]
        def coil(a0,vv,supply):
            c=np.minimum(actor.WATER*vv,a0)
            return np.minimum(c[None,:]*(t-supply),a0[None,:]*max(0.,actor.DISCHARGE-supply))
        qi,qj=coil(ai,vi,Si),coil(aj,vj,Sj)
        def dominates(ti,tj):
            return (np.isfinite(ti).all() and np.isfinite(tj).all()
                    and not np.any(np.maximum(0.,real_low-tj)>np.maximum(0.,real_low-ti))
                    and not np.any(np.maximum(0.,tj-real_high)>np.maximum(0.,ti-real_high)))
        for fd in (f-d,f+d):
            ti=(fd[None,:]+g[None,:]*(ai[None,:]*Si+qi))/(1.+g[None,:]*ai[None,:])
            tj=(fd[None,:]+g[None,:]*(aj[None,:]*Sj+qj))/(1.+g[None,:]*aj[None,:])
            if not dominates(ti,tj):return False
            if len(ti)<2:continue
            for bound in (real_low,real_high):
                for z in (ti,tj):
                    step=z[1:]-z[:-1]
                    frac=np.divide(bound-z[:-1],step,out=np.zeros_like(step),where=step!=0.)
                    mask=(step!=0.)&(frac>0.)&(frac<1.)
                    if np.any(mask):
                        ci=ti[:-1]+frac*(ti[1:]-ti[:-1])
                        cj=tj[:-1]+frac*(tj[1:]-tj[:-1])
                        if not dominates(ci[mask],cj[mask]):return False
    return True


def _v73_bidir_margin(native_lo, native_hi, resid, l, h, active, stable,
                       measured, current, idle, gain, sigma, group):
    """Only use native occupied safety margins as exploration envelope.

    Relaxation support is conservative and causal: an already-in-band
    occupied target, prior stable native thermal identification, current
    measured and pending predicted temperature robustly inside true band,
    and retain at least the existing drift/sigma uncertainty proxy. The
    uncertainty proxy is not a statistical guarantee. Native true-band
    first-step/rollout risk logic and equipment/plant guards remain intact.
    No altered occupied AHU demand-skip status, late recovery, vacancy or
    emergency logic. The learned head, not these bounds, decides sign/size.
    """
    lo0, hi0 = np.asarray(native_lo), np.asarray(native_hi)
    n = len(lo0)
    d = np.asarray(resid, dtype=float)
    active, stable, group = np.asarray(active, dtype=bool), np.asarray(stable), np.asarray(group)
    measured,current,idle,gain,sigma = map(lambda z: np.asarray(z,dtype=float),
                                          (measured,current,idle,gain,sigma))
    if (lo0.ndim != 1 or lo0.dtype.kind != 'f' or hi0.dtype != lo0.dtype or hi0.shape != (n,)
            or d.shape != (n,2) or any(z.shape != (n,) for z in (active,stable,measured,current,idle,gain,sigma,group))
            or stable.dtype.kind != 'b' or group.dtype.kind not in 'iu' or np.any(group<0)
            or not np.isfinite([l,h]).all() or not l<h or not np.isfinite(d).all() or np.any(np.abs(d)>1.)
            or not all(np.isfinite(z).all() for z in (lo0,hi0,measured,current,idle,gain,sigma))
            or np.any(lo0>hi0) or np.any(gain<=0) or np.any(sigma<0)):
        raise ValueError('unsupported bidirectional occupied-margin input')
    if not np.any(d):
        return lo0.copy(),hi0.copy(),{'margin_relief_admitted_rooms':0,'margin_tightening_rooms':0,
                'margin_relief_requested_rooms':0,'margin_relief_uncertainty_veto_rooms':0,
                'margin_demand_skip_veto_ahus':0}
    lo,hi = lo0.astype(float,copy=True),hi0.astype(float,copy=True)
    mid = .5*(l+h)
    eligible = active & (lo>=l) & (hi<=h) & (lo<=mid) & (hi>=mid)
    # Both signs bounded by the existing inward margin, not by half of
    # the whole comfort band. A zero or unusual native margin stays native.
    left=np.maximum(0.,lo-l);right=np.maximum(0.,h-hi)
    lo += np.where(eligible,np.maximum(d[:,0],0.)*np.minimum(left,mid-lo),0.)
    hi -= np.where(eligible,np.maximum(-d[:,1],0.)*np.minimum(right,hi-mid),0.)
    error=np.maximum(sigma,.02)  # exactly the inherited V73/native drift corner
    requested = eligible & (((d[:,0]<0.) & (left>0.)) | ((d[:,1]>0.) & (right>0.)))
    support=eligible & stable & (measured-error>=l) & (measured+error<=h) & (current-error>=l) & (current+error<=h)
    # If existing margin was already smaller than error, do NOT tighten a
    # zero/wrong-sign action or silently alter the native band. Just abstain
    # from that relaxation coordinate.
    lo -= np.where(support,np.minimum(np.maximum(-d[:,0],0.)*left,np.maximum(0.,left-error)),0.)
    hi += np.where(support,np.minimum(np.maximum(d[:,1],0.)*right,np.maximum(0.,right-error)),0.)
    a,z=lo.astype(lo0.dtype),hi.astype(hi0.dtype)
    valid = eligible & (a>=l) & (z<=h) & (a<=z)
    # After dtype cast, verify actual nonzero relief still has robust
    # uncertainty room. Revert that coordinate if a cast crosses it.
    a=np.where(valid & ~((a<lo0)&(a<l+error)),a,lo0).astype(lo0.dtype,copy=False)
    z=np.where(valid & ~((z>hi0)&(z>h-error)),z,hi0).astype(hi0.dtype,copy=False)
    before_relief = (a<lo0)|(z>hi0)
    rejected_ahus=0
    for j in np.unique(group):
        ix=group==j
        old=np.clip(0.,(lo0[ix]-idle[ix])/gain[ix],(hi0[ix]-idle[ix])/gain[ix])
        new=np.clip(0.,(a[ix]-idle[ix])/gain[ix],(z[ix]-idle[ix])/gain[ix])
        # Exact native apply() dispatch-skip threshold. This does not claim
        # identical downstream native fan/resource choices, but it prevents
        # a target change from silently bypassing an existing dispatch.
        if (float(np.max(np.abs(old)))<.06)!=(float(np.max(np.abs(new)))<.06):
            a[ix],z[ix]=lo0[ix],hi0[ix];rejected_ahus+=1
    relief=(a<lo0)|(z>hi0);tight=(a>lo0)|(z<hi0)
    sign={'low_relief':np.maximum(0.,lo0.astype(float)-a),
          'high_relief':np.maximum(0.,z.astype(float)-hi0),
          'low_tighten':np.maximum(0.,a.astype(float)-lo0),
          'high_tighten':np.maximum(0.,hi0.astype(float)-z)}
    # Diagnostics on the selected post-veto targets only. Integer microkelvin
    # aggregate retains magnitude with no change to dispatch arithmetic.
    sign_counts={}
    for k,v in sign.items():
        sign_counts['margin_'+k+'_rooms']=int(np.count_nonzero(v))
        sign_counts['margin_'+k+'_microK_sum']=int(round(float(np.sum(v))*1e6))
    return a,z,{'margin_relief_admitted_rooms':int(np.count_nonzero(relief)),
                'margin_tightening_rooms':int(np.count_nonzero(tight)),
                'margin_relief_requested_rooms':int(np.count_nonzero(requested)),
                'margin_relief_uncertainty_veto_rooms':int(np.count_nonzero(requested & ~before_relief)),
                'margin_demand_skip_veto_ahus':rejected_ahus,**sign_counts}


class AdaptiveBuildingActor(AdaptiveBuildingActor):
    """V73 learned upstream residual, native occupancy and physical dispatch intact."""
    def __init__(self, *args, **kwargs):
        self._v73_theta = validate_theta(V73_THETA)
        self._v73_parameter_digest=theta_digest(self._v73_theta)
        self._v73_active = bool(V73_ENABLED and np.any(self._v73_theta[HEAD_MASK]))
        super().__init__(*args, **kwargs)

    def reset(self):
        super().reset()
        self._v73_predictions = None
        self._v73_previous_action = None
        self._v73_previous_tick = None
        self._v73_last_raw_tank = None
        self._v73_raw_tank = None
        self._v73_tank_slew = None
        self._v73_storage_blocked = False
        self._v73_menu_original = None
        self._v73_this = {}
        self._v73_changed_targets = 0
        self._v73_candidate_changes = 0
        self._v73_proposals_selected = 0

    def _v73_note(self, k, amount=1):
        self._v73_this[k] = self._v73_this.get(k, 0) + int(amount)

    def _v73_features(self, b, low, high):
        """Read only native decision-time state after response.predict/targets."""
        r = self.response
        hv = self.hvac_id
        old = self._v73_previous_action
        tank = self._v73_raw_tank
        if (r is None or hv is None or old is None or tank is None or not 310. <= tank <= 350.
                or tank != self.ctx_tank or self.ctx_outdoor is None or not math.isfinite(self.ctx_hod)
                or not math.isfinite(self.ctx_people) or self.ctx_people < 0.
                or self.ctx_empty or self.ctx_eod_off or self.holiday_mode or not (self.ctx_now or self.ctx_soon)):
            return None
        c_prev, d_prev = old
        if (not np.isfinite(c_prev).all() or np.any(np.abs(c_prev) > 1.) or not np.all((d_prev == 0) | (d_prev == 1))):
            return None
        forecast = r.wall_forecast if r.geometry_control and r.wall_forecast is not None else r.material_forecast
        if forecast is None:
            return None
        current, idle = map(lambda z: np.asarray(z, dtype=float), forecast)
        n = len(current)
        if not n or len(b.ahus) != len(self.ctx_outdoor):
            return None
        lo, hi = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
        real_lo, real_hi = map(float, b.comfort)
        half = .5 * (real_hi - real_lo); mid = .5 * (real_lo + real_hi)
        if not math.isfinite(half) or half <= 0. or lo.shape != (n,) or hi.shape != (n,):
            return None
        norm = lambda z: (np.asarray(z, dtype=float) - mid) / half
        measured = np.asarray(r.last, dtype=float); delta = np.asarray(r.last_delta, dtype=float)
        gain = np.asarray(r.gain, dtype=float); memory = np.asarray(r.memory, dtype=float)
        sigma = np.asarray(r.sigma, dtype=float); innovation = np.asarray(r.innovation, dtype=float)
        stable = np.asarray(r.stable, dtype=float); slab = np.asarray(r.slab_temp, dtype=float)
        if any(z.shape != (n,) or not np.isfinite(z).all() for z in (current,idle,measured,delta,gain,memory,sigma,innovation,stable,slab,lo,hi)) or np.any(gain <= 0.):
            return None
        vacant = (lo < real_lo - .5) & (hi > real_hi + .5)  # inherited native interpretation
        err = np.zeros(n, dtype=float); evidence = np.zeros(n, dtype=float)
        dep = self.departures
        if dep is not None:
            de = np.asarray(dep.confidence_err, dtype=float)
            if de.shape != (n,):
                return None
            mask = np.isfinite(de)
            err[mask] = np.abs(de[mask]) * gain[mask] / half
            evidence[mask] = 1.
        oa = np.empty(n, dtype=float); vw = np.empty(n, dtype=float); area = np.empty(n, dtype=float)
        group = np.empty(n, dtype=np.int64); ahu = []
        hd = np.maximum(0., lo - idle) / half; cd = np.maximum(0., idle - hi) / half
        at = 0
        wscale = math.sqrt(max(0., .5*(float(c_prev[b.water_pressure]) + 1.))) if d_prev[b.water_run] == 1 else 0.
        for j, unit in enumerate(b.ahus):
            z = unit['zones']; sl = self.slices.get(id(unit));
            if sl is None or sl.start != at or sl.stop != at + len(z) or not z:
                return None
            at = sl.stop
            if self.ctx_now and self.tail_safe:
                current_risk,forecast_risk=self._emergency_risk(current[sl],idle[sl],~vacant[sl],real_lo,real_hi,True)
                if current_risk or forecast_risk:
                    return None  # preserve native emergency/forecast path and targets
            weight = np.asarray(self.areas[id(unit)], dtype=float)
            if weight.shape != (len(z),) or not np.isfinite(weight).all() or np.any(weight < 0.) or not (weight.sum() > 0.):
                return None
            weight = weight / weight.sum(); area[sl] = weight; group[sl] = j
            peak = math.sqrt(max(0., 5.*(float(c_prev[unit['pressure']]) + 1.)))
            rec = .5 * (float(c_prev[unit['recirc']]) + 1.)
            sat = 295. + 10. * float(c_prev[unit['supply']])
            run = float(d_prev[unit['run']]); cap = float(hv.get_ahu_max_flow(j, emergency=False)) * self.AIR_RHO_CP
            if not math.isfinite(cap) or cap <= 0. or self.AIR <= 0.:
                return None
            damper = .5 * (np.asarray([c_prev[u['damper']] for u in z], dtype=float) + 1.)
            v = .5 * (np.asarray([c_prev[u['valve']] for u in z], dtype=float) + 1.) * wscale
            oa[sl] = run * (peak / math.sqrt(10.)) * damper
            vw[sl] = v
            prev_air = run * self.AIR * peak * damper
            ahu.append([norm(self.ctx_outdoor[j]), norm(float(current[sl] @ weight)),
                        cap / (len(z)*self.AIR), float(prev_air.sum()) / cap,
                        norm(sat), rec, .5*(float(c_prev[unit['pressure']])+1.),
                        hd[sl].mean(), cd[sl].mean(), vacant[sl].mean(),
                        float(np.min(current[sl]-real_lo))/half,
                        float(np.min(real_hi-current[sl]))/half])
        if at != n:
            return None
        R = np.column_stack((norm(current), norm(idle), norm(measured), delta/half,
                             gain*self.AIR, memory, sigma/half, innovation*gain/half,
                             stable, norm(lo), norm(hi), hd, cd, vacant.astype(float),
                             err, evidence, oa, vw, (slab-measured)/half, area))
        hours = self.hours_until_next_occupancy
        if self.ctx_now:
            hours = 0.
        elif hours is None or not math.isfinite(hours) or hours < 0.:
            # Public schedule only, never actual future occupancy.
            hours = (float(b.morning) - self.ctx_hod) % 24.
        slew = self._v73_tank_slew
        h = self.ctx_hod * (2.*math.pi/24.)
        P = np.asarray([(tank-310.)/40., 1., (slew if slew is not None else 0.)/40.,
                        float(slew is not None), float(self.instant_boiler is True), float(hv.is_ashp),
                        self.ctx_people/n, float(self.ctx_now), float(self.ctx_soon), float(self.ctx_empty),
                        float(self.ctx_eod_off), float(self.holiday_probability), hours/24.,
                        math.sin(h), math.cos(h), float(self.ctx_weekday)], dtype=float)
        return forward(self._v73_theta, R, np.asarray(ahu,dtype=float), P, group)

    def targets(self, baseline, now, soon, people):
        low, high = super().targets(baseline, now, soon, people)
        self._v73_predictions = None
        if not self._v73_active:
            return low, high
        if self._v73_storage_blocked or (self._v73_raw_tank is not None and math.isfinite(self.ctx_tank) and self._v73_raw_tank != self.ctx_tank):
            self._v73_note('storage_gap_abstention')
            return low, high
        try:
            pred = self._v73_features(baseline, low, high)
        except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError):
            pred = None
        if pred is None:
            self._v73_note('unsupported_calls')
            return low, high
        self._v73_predictions = pred
        self._v73_note('supported_calls')
        if not self.ctx_now:
            # Native pre-recovery hook owns existing glide targets; native
            # setback and occupancy semantics remain exactly as generated.
            return low, high
        l, h = baseline.comfort
        active = ~((low < l - .5) & (high > h + .5))
        try:
            r=self.response
            forecast=r.wall_forecast if r.geometry_control and r.wall_forecast is not None else r.material_forecast
            curr,idle=forecast
            group=np.full(len(low),-1,dtype=np.int64)
            for i,unit in enumerate(baseline.ahus):
                sl=self.slices[id(unit)]
                if (sl.start is None or sl.stop is None or not 0<=sl.start<sl.stop<=len(low)
                        or sl.stop-sl.start!=len(unit['zones']) or np.any(group[sl]!=-1)):
                    raise ValueError('unsupported overlapping public room/AHU mapping')
                group[sl]=i
            if np.any(group<0):raise ValueError('incomplete public room/AHU mapping')
            a,z,counts=_v73_bidir_margin(low,high,pred['room'],l,h,active,r.stable,
                                         r.last,curr,idle,r.gain,r.sigma,group)
        except (ValueError, TypeError, KeyError, AttributeError, ArithmeticError):
            return low, high
        changed = int(np.count_nonzero((a != low) | (z != high)))
        if changed:self._v73_note('target_rooms',changed)
        for k,v in counts.items():self._v73_note(k,v)
        return a,z

    def _pre_recovery_targets(self, outside, current, idle, sl, baseline):
        # Independent FIT experiment isolates normal in-band residuals.
        # Native recovery remains exact; no learned early-heating override.
        return super()._pre_recovery_targets(outside,current,idle,sl,baseline)

    def _build_candidates(self, outside, returning, current, idle, gain, low, high,
                          real_low, real_high, demand, lower, vacant):
        native = super()._build_candidates(outside, returning, current, idle, gain, low, high,
                                            real_low, real_high, demand, lower, vacant)
        self._v73_menu_original = None
        if not self._v73_active or self._v73_predictions is None or self._cur_ahu_idx is None:
            return native
        run, sat, recirc, peak, dampers, air, valve, labels = native
        self._v73_menu_original = len(run)
        try:
            bias = self._v73_predictions['resource'][self._cur_ahu_idx]
            tau = float(np.max(np.abs(bias)))
            ii = np.flatnonzero(run)
            if tau <= 0. or len(run) <= 1 or len(ii) <= 1:
                return native
            cap = self.hvac_id.get_ahu_max_flow(self._cur_ahu_idx) * self.AIR_RHO_CP
            if not math.isfinite(cap) or cap <= 0.:
                return native
            feature = _v73_resource_features(self, sat, recirc, peak, air, valve, cap)
            # Network proposes a continuous weighted combination of existing
            # RUNNING native command tuples, plus an exact bounded interpolation
            # from native candidate0/first runner. Zero output adds no row.
            logw = -(feature[ii] @ bias)
            logw -= float(logw.max()); w = np.exp(logw); w /= w.sum()
            anchor = int(ii[0])
            blend = lambda z: (1.-tau)*z[anchor] + tau*np.tensordot(w,z[ii],axes=1)
            S,R,K = map(float,(blend(sat),blend(recirc),blend(peak)))
            req = np.asarray(blend(air),dtype=float)
            if not (285. <= S <= 305. and 0. <= R <= 1. and 0.<K<=math.sqrt(10.0)):
                return native
            hv=self.hvac_id; R=min(R,hv.max_recirc);K=max(K,hv.min_peak)
            D=np.clip(req/(self.AIR*K),hv.min_damper,1.)
            A=self.AIR*K*D
            supply=min(S,R*returning+(1.-R)*outside)
            if not math.isfinite(supply) or supply>=350.:
                return native
            q=np.clip(lower-A*(supply-low),0.,A*np.maximum(0.,self.DISCHARGE-supply))
            V=np.clip(q/(self.WATER*(350.-supply)),0.,1.)
            # The downstream native projection may recompute these exactly;
            # all actual rows are rechecked against decoded gateway commands.
            if not np.isfinite(A).all() or not np.isfinite(V).all() or A.sum() > cap:
                return native
            if any(S==sat[i] and R==recirc[i] and K==peak[i] and np.array_equal(A,air[i]) and np.array_equal(V,valve[i]) for i in ii):
                return native
            self._v73_note('proposal_rows')
            return (np.append(run,True),np.append(sat,S),np.append(recirc,R),np.append(peak,K),
                    list(dampers)+[D],np.vstack((air,A)),np.vstack((valve,V)),list(labels)+['v73_learned_interpolation'])
        except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError):
            return native

    def _rollout_score(self, run0, sat0, recirc0, peak0, air0, valve0,
                       outside, weights_area, current, idle, gain, mem,
                       real_low, real_high, inner_low, inner_high, safe_margin, vacant,
                       w_elec, w_gas, occ, term_elec, term_gas, term_scale, sl, forecast_risk):
        parent = super()._rollout_score
        n = self._v73_menu_original if self._v73_active and self._v73_menu_original is not None else len(run0)
        n = min(int(n),len(run0))
        tail=(outside,weights_area,current,idle,gain,mem,real_low,real_high,inner_low,inner_high,
              safe_margin,vacant,w_elec,w_gas,occ,term_elec,term_gas,term_scale,sl,forecast_risk)
        # Score the ORIGINAL menu separately; the extra row cannot change
        # native numerical control flow or terminal-reference calculations.
        native = parent(run0[:n],sat0[:n],recirc0[:n],peak0[:n],air0[:n],valve0[:n],*tail)
        fallback=np.concatenate((native,np.full(len(run0)-n,np.inf))) if len(run0)>n else native
        if (not self._v73_active or self._v73_predictions is None or forecast_risk
                or self._cur_ahu_idx is None or not np.isfinite(native).any() or np.isnan(native).any()):
            return fallback
        try:
            bias=self._v73_predictions['resource'][self._cur_ahu_idx]
            if not np.any(bias):
                return fallback
            incumbent=_v73_native_index(native,self.min_gain_frac)
            if not np.isfinite(native[incumbent]) or not run0[incumbent]:
                return fallback
            costs=fallback.copy()
            if len(run0)>n:
                ext=parent(run0,sat0,recirc0,peak0,air0,valve0,*tail)
                # Return the original score vector bit-for-bit if vectorized
                # math depends on the new row. No tolerance/normalization.
                if np.array_equal(ext[:n],native) and np.isfinite(ext[n:]).any():
                    for j in range(n,len(run0)):
                        if not run0[j] or not np.isfinite(ext[j]):continue
                        q=_v73_decode_running(self,sat0[j],recirc0[j],peak0[j],air0[j])
                        if q is None:continue
                        duplicate=False
                        for k in np.flatnonzero(run0[:n]):
                            p=_v73_decode_running(self,sat0[k],recirc0[k],peak0[k],air0[k])
                            if p is not None and p[4]==q[4] and np.array_equal(valve0[k],valve0[j]):
                                duplicate=True;break
                        if not duplicate:costs[j]=ext[j]
            cap=self.hvac_id.get_ahu_max_flow(self._cur_ahu_idx)*self.AIR_RHO_CP
            F=_v73_resource_features(self,sat0,recirc0,peak0,air0,valve0,cap)
            ok=np.zeros(len(costs),dtype=bool);ok[incumbent]=True
            sigma=np.asarray(self.response.sigma[sl],dtype=float)
            for j in np.flatnonzero(np.isfinite(costs)):
                if j!=incumbent:
                    ok[j]=_v73_same_step_safe(self,run0,sat0,recirc0,peak0,air0,valve0,current,idle,gain,
                                             weights_area,outside,real_low,real_high,incumbent,int(j),cap,sigma)
            self._v73_note('eligible_resource_alternatives',int(ok.sum())-1)
            j=choose_resource_candidate(costs,F,bias,ok,incumbent)
            if j==incumbent:
                return fallback
            legal=ok&np.isfinite(costs);spread=float(costs[legal].max()-costs[legal].min())
            adj=float(np.clip((F[j]-F[incumbent])@bias/len(RESOURCE_FEATURES),-1.,1.))*spread
            trial=fallback.copy();trial[j]=costs[j]+adj
            # Original dispatch owns gain floor, reference option, and
            # emission. Do not change any other native scores or finite gates.
            if _v73_native_index(trial,self.min_gain_frac)!=j:
                return fallback
            self._v73_note('candidate_changes')
            if j>=n:self._v73_note('proposal_selected')
            return trial
        except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):
            return fallback


class TransferPolicy(TransferPolicy):
    """V73 context capture outside V71's measured-tank rollback transaction."""
    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        self.v73_statistics={k:0 for k in ('supported_calls','unsupported_calls','storage_gap_abstention',
            'target_rooms','recovery_target_rooms','proposal_rows','eligible_resource_alternatives',
            'candidate_changes','proposal_selected')}

    def _v73_seal_selected_parameters(self):
        # V71's native copy.deepcopy rollback preserves parameter bytes but
        # NumPy may copy a readonly array into a writeable one. Seal only
        # the selected actor's own residual weights, never native state.
        a=self.actor
        if theta_digest(a._v73_theta)!=a._v73_parameter_digest:
            raise ValueError('V73 actor parameter integrity failed')
        if a._v73_theta.flags.writeable:a._v73_theta.setflags(write=False)
        return a

    def get_action(self,obs):
        a=self._v73_seal_selected_parameters()
        if not a._v73_active:
            # Exact disabled/zero-head native action path, no new policy
            # features or storage modifications, no additional dispatch.
            result=super().get_action(obs)
            self._v73_seal_selected_parameters()
            return result
        b=self.baseline
        tick=_v73_tick(a,b,obs)
        tank=_v73_reception(a,b,obs)
        contiguous=(tick is not None and a._v73_previous_tick is not None and (tick-a._v73_previous_tick)%(7*288)==1)
        if not contiguous:
            a._v73_previous_action=None
        last=a._v73_last_raw_tank if contiguous else None
        a._v73_tank_slew=tank-last if tank is not None and last is not None else None
        a._v73_raw_tank=tank
        a._v73_storage_blocked=bool(self.storage_safety.fault_latched or self.storage_safety.outstanding_unverified)
        a._v73_this={}
        a._v73_predictions=None
        result=super().get_action(obs)  # exact V71 transaction; may replace actor on rollback
        a=self._v73_seal_selected_parameters()
        for k,v in a._v73_this.items():
            self.v73_statistics[k]=self.v73_statistics.get(k,0)+int(v)
        # Store only ACTUALLY emitted normalized gateway commands, not native
        # speculative commands.  V71 may compensate active valves or roll back.
        a._v73_previous_action=(np.asarray(result['continuous_action'],dtype=np.float32).copy(),
                                np.asarray(result['discrete_action'],dtype=np.int32).copy())
        a._v73_previous_tick=tick
        a._v73_last_raw_tank=tank
        a._v73_changed_targets=self.v73_statistics['target_rooms']+self.v73_statistics['recovery_target_rooms']
        a._v73_candidate_changes=self.v73_statistics['candidate_changes']
        a._v73_proposals_selected=self.v73_statistics['proposal_selected']
        return result
