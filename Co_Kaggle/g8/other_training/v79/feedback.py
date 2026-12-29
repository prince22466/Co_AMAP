"""V79: causal, bounded selected-action forecast feedback.

All inputs come from the submission's own public observation and issued commands.
No score, evaluator room occupancy, or counterfactual outcome is used.
"""
V79_FEEDBACK_ENABLED = True

class V79Feedback:
    HORIZONS = 3
    WINDOW = 36
    MIN_SAMPLES = 12

    def __init__(self, n):
        self.n = n
        self.residual = np.full((self.HORIZONS, self.WINDOW, n), np.nan, np.float32)
        self.cursor = np.zeros(self.HORIZONS, np.int32)
        self.cold = np.zeros((self.HORIZONS, n))
        self.hot = np.zeros_like(self.cold)
        self.count = np.zeros_like(self.cold, dtype=np.int32)
        self.key = None
        self.service = False
        self.queue = []
        self.staged = None
        self.observed = 0

    def _refresh(self, h):
        r = self.residual[h].astype(float)
        counts = np.isfinite(r).sum(axis=0)
        # Conservative finite-sample quantile; missing rooms are never evidence.
        rank = np.clip(np.ceil(.90 * (counts + 1)).astype(int) - 1, 0,
                       np.maximum(counts - 1, 0))
        def upper(x):
            ordered = np.sort(np.where(np.isfinite(x), x, np.inf), axis=0)
            q = ordered[rank, np.arange(self.n)]
            return np.where(counts >= self.MIN_SAMPLES, np.maximum(0., q), 0.)
        self.hot[h] = upper(r)
        self.cold[h] = upper(-r)
        self.count[h] = counts

    def clear_pending(self):
        self.queue.clear()
        self.staged = None
        self.service = False

    def begin(self, key, temp, outdoor, people, service):
        self.staged = None
        if key is None or not np.isfinite(temp).all() or not np.isfinite(outdoor).all() or not np.isfinite(people):
            self.__init__(self.n)
            return
        if self.key is not None and (key - self.key) % 2016 != 1:
            self.__init__(self.n)
        self.key = key
        self.service = bool(service)
        if not self.service:
            self.clear_pending()
            return
        keep = []
        for q in self.queue:
            age = (key - q['key']) % 2016
            # The zone sensor observed at k+2 is the outcome of command k.
            # Horizons 2/3 are scored ONLY when intervening commands matched.
            h = age - 2
            # Any intermediate observed context change invalidates the future
            # held-action horizons, even if the context later returns.
            if people != q['people']:
                q['valid'][1:] = False
            else:
                q['valid'][1:] &= (np.abs(outdoor - q['outdoor']) <= 1.)
            if age >= 2 and h < self.HORIZONS:
                ok = q['valid'][h].copy()
                if h > 0:
                    ok &= (np.abs(outdoor - q['outdoor']) <= 1.) & (people == q['people'])
                if np.any(ok):
                    err = temp - q['pred'][h]
                    # Extreme readings are not allowed to poison the finite history.
                    ok &= np.isfinite(err) & (np.abs(err) <= 5.)
                    if np.any(ok):
                        slot = int(self.cursor[h] % self.WINDOW)
                        self.residual[h, slot] = np.where(ok, err, np.nan)
                        self.cursor[h] += 1
                        self.observed += int(ok.sum())
                        self._refresh(h)
            if age < self.HORIZONS + 1:
                keep.append(q)
        self.queue = keep

    @staticmethod
    def signatures(baseline, action):
        c = np.asarray(action['continuous_action'], dtype=np.float32)
        d = np.asarray(action['discrete_action'])
        signatures = []
        for u in baseline.ahus:
            ix = [u['supply'], u['pressure'], u['recirc']]
            ix += [z['damper'] for z in u['zones']]
            ix += [z['valve'] for z in u['zones']]
            signatures.append((int(d[u['run']]), c[ix].tobytes()))
        return signatures

    def stage(self, actor, baseline, current, idle, air, intercept, valves, outdoor,
              people, continuous, discrete):
        if not self.service:
            return
        gain, mem = actor.response.gain, actor.response.memory
        arrays = (current, idle, air, intercept, valves, outdoor, gain, mem)
        if not all(np.shape(x) == (self.n,) and np.isfinite(x).all() for x in arrays):
            return
        if np.any(gain <= 0.) or np.any(air < 0.) or np.any((mem < 0.) | (mem >= 1.)):
            return
        groups = []
        valid = np.zeros(self.n, bool)
        start = 0
        for u in baseline.ahus:
            stop = start + len(u['zones'])
            sl = slice(start, stop)
            groups.append(sl)
            # Wet reheat has an independent tank transaction; never attribute
            # unmodeled water changes to a dry-coil temperature forecast.
            # A dry coil can still be supplying warm air. Do not mix
            # heating-response samples into this cooling-only ledger.
            valid[sl] = bool(np.all(valves[sl] == 0.)
                             and np.all(intercept[sl] <= air[sl]*idle[sl]+1e-10))
            start = stop
        if start != self.n or not valid.any():
            return
        pred = []
        x, free = current.copy(), idle.copy()
        for _ in range(self.HORIZONS):
            x, free = actor._advance(x, free, gain, mem, air, intercept)
            pred.append(x.copy())
        self.staged = dict(key=self.key, pred=np.stack(pred),
                           valid=np.tile(valid, (self.HORIZONS, 1)),
                           outdoor=outdoor.copy(), people=people,
                           signatures=self.signatures(baseline, {
                               'continuous_action': continuous, 'discrete_action': discrete}),
                           groups=groups)

    def confirm(self, baseline, action):
        if not self.service:
            self.clear_pending()
            return
        signatures = self.signatures(baseline, action)
        for q in self.queue:
            age = (self.key - q['key']) % 2016
            # A changed action at k+1 invalidates horizons >=2, not the
            # already committed k command's first measured outcome.
            for j, sl in enumerate(q['groups']):
                if j >= len(signatures) or signatures[j] != q['signatures'][j]:
                    q['valid'][age:, sl] = False
        if self.staged is not None:
            q = self.staged
            for j, sl in enumerate(q['groups']):
                if j >= len(signatures) or signatures[j] != q['signatures'][j]:
                    q['valid'][:, sl] = False
            if np.any(q['valid']):
                self.queue.append(q)
        self.staged = None

    def margins(self, h, width, sl):
        # Safety ceiling relative to legal band width, not fixed 0.095 K.
        # Shrink supported residual tails at cold start; never widen native bands.
        h = int(h)
        cap = max(0., .25 * float(width))
        return np.minimum(cap, self.cold[h, sl]), np.minimum(cap, self.hot[h, sl])


def _v79_enabled():
    return globals().get('V79_FEEDBACK_ENABLED', True) is True


def _v79_begin(actor, dow, hod, temp, outdoor, people, now):
    if not _v79_enabled():
        return
    try:
        n = len(temp)
        if getattr(actor, '_v79_feedback', None) is None or actor._v79_feedback.n != n:
            actor._v79_feedback = V79Feedback(n)
        f = actor._v79_feedback
        actor._v79_called = True
        key = None
        if dow in range(7) and np.isfinite(hod) and abs(hod*12-round(hod*12)) < 1e-3:
            key = int(dow)*288 + round(hod*12)%288
        h = getattr(actor, '_v77_history', None)
        established = h is not None and h.arrival is not None and h.slot is not None and h.slot-h.arrival >= 6
        service = bool(now and people > 0 and established and not actor.ctx_empty and not actor.ctx_eod_off
                       and not getattr(actor, 'holiday_mode', False)
                       and _v79_context_ok(actor))
        if outdoor is None:
            f.clear_pending()
            return
        f.begin(key, temp, outdoor, people, service)
    except (ValueError,TypeError,AttributeError,IndexError,ArithmeticError,MemoryError):
        actor._v79_feedback = None


def _v79_context_ok(actor):
    return bool(getattr(getattr(actor, 'baseline', None), '_v73_complete_mapping', False)
                and not getattr(actor, '_v73_planner_blocked', True)
                and not getattr(actor, '_dayrx_failed', False))


def _v79_feedback(actor):
    f = getattr(actor, '_v79_feedback', None)
    if not _v79_enabled() or f is None or not f.service or not _v79_context_ok(actor):
        return None
    return f


def _v79_tune_bands(actor, low, high, idle, real_low, real_high):
    actor._v79_cooling_eligible = False
    f = _v79_feedback(actor)
    if f is None:
        return low, high
    active = ~((low < real_low-.5) & (high > real_high+.5))
    # Dry-coil residuals cannot support a heating or mixed-load redesign.
    if np.any(idle < low):
        return low, high
    actor._v79_cooling_eligible = bool(np.any(active))
    cold, hot = f.margins(0, real_high-real_low, slice(None))
    # A cold residual is evidence against overcooling, not permission to
    # create a positive heat demand from an originally coasting room.
    a = np.where(active, np.maximum(low, np.minimum(idle, real_low+cold)), low)
    b = np.where(active, np.minimum(high, real_high-hot), high)
    valid = (a<=b)
    return np.where(valid,a,low),np.where(valid,b,high)


def _v79_safe_margin(actor, native, sl, width):
    f = _v79_feedback(actor)
    if f is None or not getattr(actor,'_v79_cooling_eligible',False):
        return native
    cold, hot = f.margins(0,width,sl)
    return np.maximum(native,np.maximum(cold,hot))


def _v79_extra_risk(actor, t, h, sl, lo, hi, vacant, w_comf):
    f = _v79_feedback(actor)
    if f is None or not getattr(actor,'_v79_cooling_eligible',False) or h >= f.HORIZONS:
        return 0.
    cold, hot = f.margins(h,hi-lo,sl)
    if not np.any(cold) and not np.any(hot):
        return 0.
    # Incremental potential excursion above the native comfort cost; do not
    # alter native vulnerability checks, equipment constraints or energy tariff.
    base = np.maximum(0.,lo-t) + np.maximum(0.,t-hi)
    extra = np.maximum(0.,lo-t+cold) + np.maximum(0.,t+hot-hi) - base
    urgency = np.ones_like(cold)
    intent = getattr(actor,'_v73_planning_intent',None)
    if isinstance(intent,dict) and 'urgency' in intent:
        q = np.asarray(intent['urgency'])
        if q.shape==(f.n,) and np.isfinite(q).all():
            urgency += .5*np.clip(q[sl],0.,1.)
    return w_comf*np.sum(np.maximum(0.,extra)*urgency*(~vacant),axis=1)


def _v79_stage(actor, baseline, current, idle, air, intercept, valves, outdoor,
               people, continuous, discrete):
    f = getattr(actor,'_v79_feedback',None)
    if not _v79_enabled() or f is None or not f.service or outdoor is None:
        return
    if not _v79_context_ok(actor):
        f.clear_pending()
        return
    if not getattr(actor, '_v79_cooling_eligible', False):
        # A noncooling decision is not a training example. Invalidate
        # pending held horizons as well; do not bridge mixed-load periods.
        f.clear_pending()
        return
    try:
        f.stage(actor,baseline,current,idle,air,intercept,valves,outdoor,people,continuous,discrete)
    except (ValueError,TypeError,AttributeError,IndexError,ArithmeticError,MemoryError):
        f.clear_pending()


class AdaptiveBuildingActor(AdaptiveBuildingActor):
    def reset(self):
        super().reset()
        self._v79_feedback = None
        self._v79_called = False
        self._v79_cooling_eligible = False


class TransferPolicy(TransferPolicy):
    def get_action(self, obs):
        self.actor._v79_called = False
        result = super().get_action(obs)
        f = getattr(self.actor,'_v79_feedback',None)
        if _v79_enabled() and f is not None:
            try:
                safety = getattr(self, 'storage_safety', None)
                if (getattr(self.actor,'_v79_called',False)
                        and _v79_context_ok(self.actor)
                        and not getattr(safety, 'fault_latched', False)
                        and not getattr(safety, 'outstanding_unverified', False)):
                    f.confirm(self.baseline,result)
                else:
                    f.clear_pending()
            except (ValueError,TypeError,AttributeError,IndexError,ArithmeticError,MemoryError):
                f.clear_pending()
        return result
