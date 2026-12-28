"""Small causal hot-opening overlay for V76, embedded into the standalone notebook."""
from collections import deque


class OpeningHistory77:
    """One trace per observed opening, not one independent event per zone or tick."""
    def __init__(self):
        self.days = [deque(maxlen=5), deque(maxlen=5)]  # weekday / weekend
        self.last = self.arrival = self.record = self.slot = None
        self.day_ok = False
        self.zeros = 0
        self.queue = {}
        self.recent = deque(maxlen=6)
        self.air = None
        self.pending = False
        self.forecast = None
        self.previous_temperature = self.slope = None

    def begin(self, dow, hod, people, measured, weather, morning):
        self.forecast = None
        valid = (dow in range(7) and np.isfinite(hod) and np.isfinite(people)
                 and people >= 0 and np.isfinite(morning) and np.isfinite(measured).all()
                 and abs(hod*12-round(hod*12)) < 1e-3 and weather is not None
                 and weather.shape == measured.shape and np.isfinite(weather).all())
        if not valid:
            self.__init__()  # do not bridge missing public measurements
            return
        slot = round(hod*12) % 288
        key = int(dow)*288 + slot
        if self.last is not None and (key-self.last) % 2016 != 1:
            self.__init__()
        typ = int(dow >= 5)
        if self.last is None or slot == 0:
            # At a normal midnight transfer only completed earlier days to donors.
            if self.record is not None:
                self.days[self.record['typ']].append(self.record)
            self.arrival = self.record = None
            self.recent.clear()
            self.queue.clear()
            self.zeros = 0
            self.day_ok = slot <= round(morning*12)
        # Observed five-minute slope captures recent load/release directly.
        self.slope = (np.zeros_like(measured) if self.previous_temperature is None
                      else np.clip(measured-self.previous_temperature,-2.,2.))
        self.previous_temperature = measured.copy()
        self.slot, self.last = slot, key
        pair = self.queue.pop(key, None)
        if pair is not None:
            scored_slot, expected, context, valid_room, slope = pair
            err = np.clip(measured - expected, -1.5, 1.5)
            self.recent.append((scored_slot, err, context, valid_room, slope))
        # One first *observed* zero-to-positive transition. Do not equate the
        # known comfort schedule, an inferred room count or midnight with arrival.
        if people > 0 and self.arrival is None:
            self.arrival = slot
            if self.day_ok and self.zeros >= 3:
                self.record = {'slot': slot, 'typ': typ, 'samples': {}}
        self.zeros = self.zeros + 1 if people == 0 else 0
        if self.record is not None and slot <= self.arrival+5:
            for scored_slot, err, ctx, ok, slope in self.recent:
                offset = scored_slot - self.arrival
                if -3 <= offset <= 3:
                    self.record['samples'][offset] = (err, ctx, ok, slope)
        donors = self.days[typ]
        if not donors or (self.arrival is not None and self.record is None):
            # Positive at midnight, mid-session start, or insufficient observed
            # vacancy is not a first arrival. Never act on yesterday's opening.
            self.pending = False
            return
        # Median of the last three comparable openings; a real arrival
        # supersedes the forecast immediately. No cross-building state.
        clocks = [d['slot'] for d in list(donors)[-3:]]
        center = self.arrival if self.arrival is not None else int(round(float(np.median(clocks))))
        phase = slot+1-center  # scored interval; its sensor arrives ONE request later
        self.pending = -4 <= phase <= 3
        if not self.pending or (self.arrival is None and np.ptp(clocks) > 6):
            return
        rows = []
        for offset in range(phase, phase+3):
            mass = np.zeros_like(measured)
            signed = np.zeros_like(measured)
            second = np.zeros_like(measured)
            for age, day in enumerate(reversed(donors)):
                sample = day['samples'].get(offset)
                if sample is None:
                    continue
                err, out, supported, slope = sample
                # Nearby weather and recent days contribute more, not an arbitrary
                # weather-station ID. Shrink sparse data toward native (zero bias).
                w = .75**age * np.exp(-np.abs(weather-out)/4.-np.abs(self.slope-slope)/.5) * supported
                mass += w; signed += w*err; second += w*err*err
            mean = signed / np.maximum(mass, 1e-12)
            spread = np.sqrt(np.maximum(0., second/np.maximum(mass,1e-12)-mean*mean))
            # Conservative positive bias only. No room is declared vacant.
            rows.append(np.clip((mean-spread)*(mass/(1.+mass)), 0., .6))
        if any(np.any(a > 0.) for a in rows):
            self.forecast = np.stack(rows)

    def commit(self, idle, gain, air, intercept, valves, outdoor):
        if self.last is None or outdoor is None:
            return
        # At k, predict the post-action room temperature for the actually
        # issued command. Compare with public request k+2, not with k+1.
        # Log recent snippets even if an unexpected early opening has no prior.
        # Outside the early-occupancy collection interval no forecast is stored.
        if self.arrival is None or self.slot <= self.arrival+3:
            expected = (idle+gain*intercept)/(1.+gain*air)
            valid_room = (valves == 0.) & np.isfinite(expected)
            self.queue[(self.last+2)%2016] = (self.slot+1, expected, outdoor.copy(), valid_room, self.slope)
        self.air = air.copy() if self.pending else None


def v77_choose(current, idle, gain, memory, sigma, ret, outside,
               sat, recirc, peak, native_d, prev_air, bias, active,
               band, min_d, air_scale, max_flow, w_elec, fan_eff, air_cp, cop, urgency=None):
    """Compare native with a few quantized local cooling allocations at fixed AHU settings."""
    if bias is None or not np.any(active) or not np.all(np.isfinite(bias)):
        return None
    lo, hi = band
    mixed = recirc*ret + (1.-recirc)*outside
    supply = min(sat, mixed)
    scale = peak * air_scale
    native = native_d*scale
    if (scale<=0 or gain.min()<=0 or np.any(native_d<min_d-1e-6) or np.any(native_d>1)
            or not np.all(np.isfinite([ret,outside,sat,recirc,peak,w_elec,fan_eff,air_cp,cop,max_flow]))
            or min(fan_eff,air_cp,cop,max_flow)<=0 or w_elec<0):
        return None
    # Candidate rollouts share the *same* native follow-up command. These are
    # counterfactual estimates, never labels. Bias is an independently measured
    # error at the corresponding stage; don't recursively integrate it.
    def trajectory(first):
        x, free = current, idle
        out = []
        for h in range(3):
            a = first if h == 0 else native
            t = (free+gain*a*supply)/(1.+gain*a)
            out.append(t)
            free, x = free+memory*(t-x), t
        return np.stack(out)
    if urgency is not None and (urgency.shape != active.shape or not np.isfinite(urgency).all()
                                or np.any((urgency<0.)|(urgency>1.))):
        return None
    # Native planner urgency is an advisory signal, not a room-occupancy
    # label. Even a low-urgency active room retains half the comfort weight;
    # every room keeps the pointwise hot/cold protections below.
    role_weight = 1. if urgency is None else .5+.5*urgency[active]
    ref = trajectory(native)
    margin = np.minimum(.2,np.maximum(0.,sigma))
    risk = np.maximum(0.,ref+bias+margin-hi)
    supported = active & np.any((risk>0)&(bias>0), axis=0)
    if not np.any(supported) or supply >= min(hi, float(current[supported].min())):
        return None
    # Invert the dry-coil equation for additional cooling only where the
    # learned signed miss gives evidence. Do not enable AHUs or request heat.
    gap = np.maximum(0., np.max(np.where(bias>0.,risk,0.),axis=0))
    requested = np.divide(gap, gain*np.maximum(1.,hi-supply))
    add = np.minimum(np.maximum(0.,scale-native), np.where(supported, requested, 0.))
    add = np.minimum(add,.25*scale)
    donors = np.where(active & ~supported,
                      np.maximum(0.,native-min_d*scale),0.)
    menus = [('shift',add),('shift_half',.5*add)]
    if prev_air is not None and prev_air.shape == native.shape:
        hold = np.minimum(add, np.maximum(0.,prev_air-native))
        menus += [('hold',hold),('taper',.5*hold)]
    def cold(t):
        return np.maximum(0.,lo-(t-margin))
    def hot(t):
        return np.maximum(0.,t+margin+bias-hi)
    base_cold=cold(ref)
    base_hot=hot(ref)
    # Marginal fan/chiller electrical cost, unchanged controls/fuel. Preserve
    # native range + competition AHU/room bounds; penalize added airflow.
    kw_per_air = 200.*peak**2*(2.-recirc)/(1000.*fan_eff*air_cp) + max(0.,mixed-supply)/cop
    elec_per_air = w_elec * kw_per_air
    base_kwh = native.sum() * kw_per_air / 12.
    if V77_AUDIT is not None:
        V77_AUDIT('native',base_kwh,float(base_hot[:,active].max()))
    best = None
    best_delta = 0.
    for label, inc in menus:
        if np.max(inc) <= 1e-12:
            continue
        take = donors * min(1.,inc.sum()/donors.sum()) if donors.sum()>0. else 0.
        desired = native+inc-take
        # Round before comparison, exactly as gateway continuous_action.
        q = (np.asarray(2.*np.clip(desired/scale,min_d,1.)-1.,dtype=np.float32).astype(float)+1.)*.5
        a = q*scale
        if np.sum(a)>max_flow+1e-7 or np.any(np.abs(q-native_d)>.250001):
            continue
        t = trajectory(a)
        # No modelled cold-side regression in ANY room, and no new adverse
        # hot deviation in donor/non-target rooms. No permission from vacancy.
        ch, hh = cold(t), hot(t)
        if V77_AUDIT is not None:
            V77_AUDIT(label,a.sum()*kw_per_air/12.,float(hh[:,active].max()))
        if (np.any(ch>base_cold+1e-8) or np.any(hh[:,~supported]>base_hot[:,~supported]+1e-8)
                or np.any(t[:,supported] < lo)):
            continue
        # Same reward units as V76's local comfort proxy (not measured loss).
        delta = float(.6/(5.*max(1,int(active.sum()))) *
                      ((hh[:,active]-base_hot[:,active])*role_weight).sum()
                      + elec_per_air*(a.sum()-native.sum()))
        if delta < best_delta-1e-9 and hh[:,supported].max()<base_hot[:,supported].max()-1e-6:
            best_delta, best = delta, (label, q, a, supply)
    return best


def v77_meter_weight(actor, request_slot):
    """Use the start of the scored interval (k+1), not the request hour (k)."""
    slot = (request_slot+1) % (7*288)
    hour = np.array([(slot%288)//12], dtype=int)
    return float(actor._elec_gas_weights(hour, slot//288 < 5)[0][0])


class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def reset(self):
        super().reset()
        self._v77_history = OpeningHistory77()

    def dispatch(self, unit, outside, current, demand, lower, low, high, continuous, discrete, *, flush_only=False):
        result = super().dispatch(unit, outside, current, demand, lower, low, high,
                                  continuous, discrete, flush_only=flush_only)
        h = self._v77_history
        if (h.forecast is None or flush_only or not discrete[unit['run']] or
                self.ctx_eod_off or self.ctx_empty or self.holiday_mode or not self.mpc_enabled or
                getattr(self,'_v73_planner_blocked',True) or getattr(self,'_dayrx_failed',False) or
                not getattr(self.baseline,'_v73_complete_mapping',False) or
                not (self.ctx_soon or self.ctx_now) or np.any(result[2]!=0.)):
            return result
        sl = self.slices.get(id(unit))
        if sl is None:
            return result
        gain = self.response.gain[sl]
        idle = low-gain*lower
        lo, hi = self.baseline.comfort
        active = ~((low<lo-.5)&(high>hi+.5))
        if (np.any(demand>0.) or not np.any(active) or
                any(self._emergency_risk(current,idle,active,lo,hi,True))):
            return result
        d = np.array([(float(continuous[z['damper']])+1.)*.5 for z in unit['zones']])
        peak = math.sqrt(max(0.,5.*(float(continuous[unit['pressure']])+1.)))
        sat = 295.+10.*float(continuous[unit['supply']])
        limits = self._running_limits()
        recirc = min(limits.max_recirc if limits else .7,(1.+float(continuous[unit['recirc']]))*.5)
        area = self.areas[id(unit)]
        ret = float(np.dot(area,current))
        supply = min(sat,recirc*ret+(1.-recirc)*outside)
        if (not np.allclose(result[0],self.AIR*peak*d,rtol=2e-6,atol=2e-6)
                or not np.allclose(result[1],result[0]*supply,rtol=2e-6,atol=2e-6)):
            return result
        cap = self.MAX_FLOW_M3_S
        if self.adaptive_hvac and self.hvac_id is not None:
            cap = self.hvac_id.get_ahu_max_flow(self._ahu_index(unit), emergency=False)
        previous = None if h.air is None else h.air[sl]
        intent = getattr(self,'_v73_planning_intent',None)
        urgency = None if not intent or 'urgency' not in intent else intent['urgency'][sl]
        choice = v77_choose(current,idle,gain,self.response.memory[sl],self.response.sigma[sl],
                            ret,outside,sat,recirc,peak,d,previous,h.forecast[:,sl],active,
                            (lo,hi),limits.min_damper if limits else .10,self.AIR,cap*self.AIR_RHO_CP,
                            v77_meter_weight(self,h.last),
                            self.FAN_EFF,self.AIR_RHO_CP,self.COOL_COP,urgency)
        if choice is None:
            return result
        label, q, air, supply = choice
        self._v73_note('v77_'+label)
        if V77_SHADOW:
            return result
        for z, value in zip(unit['zones'],q):
            continuous[z['damper']] = 2.*value-1.
        return air, air*supply, result[2]


V77_AUDIT = None  # Optional paired proxy diagnostics; never used as control input.
V77_SHADOW = False  # Diagnostics only: still evaluates alternatives, never applies them.
