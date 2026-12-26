# V75: native vacancy authority with learned occupancy as an advisory risk screen.
# Exact native matcher extracted from corrected Version 71 (6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456).
# It runs independently on the selected actor's own measured trajectory.
V75_HYBRID_ENABLED = True
V75_ADVISORY_ENABLED = True

class AdaptiveSafeOccupancy:
    """Headcount-consistent room vacancy inference for 1-, 2-, or 3-occupant buildings."""

    def __init__(self, size, room_cap=2, *, headcount_guard=True, adaptive=False):
        self.adaptive = adaptive
        self.size = size
        self.room_cap = max(1, int(room_cap))
        self.headcount_guard = headcount_guard
        self.counts = np.zeros(size, dtype=int)
        self.confidence_err = np.full(size, math.inf, dtype=float)
        self.people = None
        self.drops = (0, 0)
        self.previous = self.older = np.zeros(size)
        self.stable = np.zeros(size, dtype=bool)

    def update(self, people, innovation, stable, room_cap=None):
        if room_cap is not None and room_cap != self.room_cap:
            self.room_cap = max(1, int(room_cap))
        if not math.isfinite(people) or not 0 <= people <= self.room_cap * self.size:
            self.__init__(self.size, self.room_cap, headcount_guard=self.headcount_guard, adaptive=self.adaptive)
            return np.zeros(self.size, dtype=bool)
        if self.people is None or people > self.people:
            self.counts.fill(0)
            self.confidence_err.fill(math.inf)
            self.drops = (0, 0)
        if self.drops[0]:
            pulse = self.previous - 0.5 * (self.older + innovation)
            pulse -= np.median(pulse)
            error = np.abs(pulse + 0.07)
            if self.headcount_guard and not self.adaptive:
                tol = 0.014 if self.room_cap == 1 else 0.016
            else:
                tol = 0.020 if self.room_cap == 1 else 0.024
            possible = self.stable & (error < tol) & (self.counts < self.room_cap)
            matches = np.flatnonzero(possible)
            best = matches[np.argsort(error[matches])[:self.drops[0]]]
            self.counts[best] += 1
            for idx in best:
                prev_e = self.confidence_err[idx]
                self.confidence_err[idx] = float(error[idx]) if not math.isfinite(prev_e) else max(prev_e, float(error[idx]))
        self.older, self.previous = self.previous, innovation
        self.stable = stable
        drop = 0 if self.people is None else int(max(0, round(self.people - people)))
        self.people = people
        self.drops = self.drops[1], drop

        vacant = self.counts >= self.room_cap
        if self.headcount_guard and np.any(vacant):
            # Never mark more rooms vacant than total headcount physically allows.
            min_occ_rooms = int(math.ceil(max(0.0, people) / float(self.room_cap)))
            max_vacant = max(0, self.size - min_occ_rooms)
            n_vac = int(np.sum(vacant))
            if n_vac > max_vacant:
                cand = np.flatnonzero(vacant)
                order = np.argsort(self.confidence_err[cand])
                keep = cand[order[:max_vacant]]
                drop_idx = cand[order[max_vacant:]]
                self.counts[drop_idx] = np.minimum(self.counts[drop_idx], self.room_cap - 1)
                vacant = np.zeros(self.size, dtype=bool)
                vacant[keep] = True
        return vacant

def v75_learned_evidence(prediction, room_valid, people, ready, service, n):
    """Distinguish unsupported, valid no-admission, and valid admission.

    Reuse the frozen V72 projection and calibration threshold. A no-admission
    decision is NOT evidence of occupancy. Only two valid interval posteriors
    both favoring occupancy (>50% occupied) provide the optional advisory veto.
    The majority criterion is a logical diagnostic, not a calibrated guarantee.
    """
    unsupported = np.zeros(n, dtype=bool)
    try:
        if not (service and ready and v72_valid_total(people) and people > 0
                and isinstance(prediction, dict) and prediction.get('supported')
                and room_valid is not None):
            return unsupported, unsupported.copy(), unsupported.copy()
        valid = np.asarray(room_valid, dtype=bool)
        score = np.asarray(prediction.get('admission_score'), dtype=float)
        p_now = np.asarray(prediction.get('vacancy_now'), dtype=float)
        p_act = np.asarray(prediction.get('vacancy_action'), dtype=float)
        threshold = float(prediction.get('threshold', math.nan))
        if (not all(x.shape == (n,) for x in (valid, score, p_now, p_act))
                or not math.isfinite(threshold) or not 0. <= threshold <= 1.):
            return unsupported, unsupported.copy(), unsupported.copy()
        valid = valid & np.isfinite(score) & np.isfinite(p_now) & np.isfinite(p_act)
        for x in (score, p_now, p_act):
            valid &= (x >= 0.) & (x <= 1.)
        if prediction.get('room_supported') is not None:
            rs = np.asarray(prediction['room_supported'], dtype=bool)
            if rs.shape != (n,):
                return unsupported, unsupported.copy(), unsupported.copy()
            valid &= rs
        if prediction.get('admit_vacant') is not None:
            projection = np.asarray(prediction['admit_vacant'], dtype=bool)
            if projection.shape != (n,):
                return unsupported, unsupported.copy(), unsupported.copy()
        admitted, reason = project_v72_vacancies(prediction, people, service, ready, valid)
        if reason != 'learned_direct':
            return unsupported, unsupported.copy(), unsupported.copy()
        # Ties or disagreement between interval posteriors are ambiguous.
        occupied_majority = valid & ~admitted & (p_now < .5) & (p_act < .5)
        return valid, admitted, occupied_majority
    except (ValueError, TypeError, ArithmeticError, IndexError, KeyError):
        return unsupported, unsupported.copy(), unsupported.copy()


def v75_select_native_vacancies(native, learned_supported, learned_admitted,
                                occupied_majority, known_unsafe_coast):
    """Never expand the native vacancy mask; use learned evidence only to veto.

    Unsupported or ambiguous learned evidence retains valid native proposals.
    A learned posterior alone cannot create a vacancy, and a bare failure to
    cross the frozen vacancy-admission threshold is never an occupied veto.
    """
    n = len(native)
    arrays = [np.asarray(x, dtype=bool) for x in
              (native, learned_supported, learned_admitted,
               occupied_majority, known_unsafe_coast)]
    if not all(x.shape == (n,) for x in arrays):
        return np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    native, support, admit, occupied, unsafe = arrays
    veto = native & support & ~admit & occupied & unsafe
    return native & ~veto, veto


def v75_coast_evidence(actor, baseline, n):
    """Known and safe are separate: missing inputs are not a physical verdict.

    The safe flag uses the exact V74 2-sigma two-step coasting formula and no
    true occupancy or future simulator observations. Its uncertainty bound is
    an engineering heuristic, not a proof of physical safety.
    """
    zero = np.zeros(n, dtype=bool)
    try:
        if not getattr(baseline, '_v73_complete_mapping', False):
            return zero, zero.copy()
        r = actor.response
        ct = r._v72_predict_contract
        data = [np.asarray(x, dtype=float) for x in
                (r.last, ct['cur'], ct['idle'], r.memory, r.sigma)]
        lo, hi = map(float, baseline.comfort)
        if not (all(x.shape == (n,) for x in data)
                and math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            return zero, zero.copy()
        m, c, i, memory, sigma = data
        known = np.logical_and.reduce([np.isfinite(x) for x in data])
        known &= (memory >= 0.) & (memory <= 1.) & (sigma >= 0.)
        # If the thermal history itself is unsupported, it is not evidence
        # of either a safe or unsafe coast.
        if actor._v72_room_valid is None:
            return zero, zero.copy()
        valid = np.asarray(actor._v72_room_valid, dtype=bool)
        if valid.shape != (n,):
            return zero, zero.copy()
        known &= valid
        safe = known & v74_coast_support(m, c, i, memory, sigma, lo, hi, n)
        return known, safe
    except (ValueError, TypeError, ArithmeticError, IndexError, KeyError, AttributeError):
        return zero, zero.copy()


class AdaptiveBuildingActor(AdaptiveBuildingActor):
    """V75: retain native vacancy authority; use V72 posterior as risk advice."""
    def reset(self):
        super().reset()
        if not V75_HYBRID_ENABLED:
            return
        self._v75_native_tracker = None
        self._v75_native_tick = None
        self._v75_coast_tick = None
        self._v75_coast_known = None
        self._v75_coast_safe = None
        self._v75_vacancy_diag = {}

    def apply(self, b, obs, nominal):
        if V75_HYBRID_ENABLED:
            self._v75_vacancy_diag = {}
        return super().apply(b, obs, nominal)

    def _v75_native_vacancy(self, b, now, people, empty, eod_off, n):
        """Same V71 84-step lifecycle; never freeze native during a learned veto.

        Native evidence is positional and stateful. Additional invalid-frame,
        map and clock checks prevent stale room identity/history from granting
        fallback. They don't depend on learned model resource support.
        """
        zero = np.zeros(n, dtype=bool)
        tick = self._v72_call_tick
        eligible = bool(now and not empty and not eod_off and self.day_steps >= 84)
        if not eligible:
            self._v75_native_tracker = None
            self._v75_native_tick = None
            return zero, 'service_gate'
        try:
            if (not v72_valid_total(people) or people <= 0
                    or not isinstance(tick, (int, np.integer))
                    or not getattr(b, '_v73_complete_mapping', False)
                    or self.baseline is not b):
                raise ValueError('unsupported native frame')
            r = self.response
            innovation = np.asarray(r.innovation, dtype=float)
            raw_stable = np.asarray(r.stable)
            if (innovation.shape != (n,) or not np.isfinite(innovation).all()
                    or raw_stable.shape != (n,) or raw_stable.dtype.kind != 'b'):
                raise ValueError('invalid native response')
            stable = raw_stable.astype(bool, copy=True)
            cap = self._inferred_room_cap()
            prev = self._v75_native_tick
            tracker = self._v75_native_tracker
            if (not isinstance(tracker, AdaptiveSafeOccupancy) or tracker.size != n
                    or not isinstance(prev, (int, np.integer))
                    or (tick - prev) % (7 * 288) != 1):
                tracker = AdaptiveSafeOccupancy(n, room_cap=cap, headcount_guard=self.tail_safe,
                                                adaptive=self.adaptive_materials)
            # Copy observations so mutable response arrays cannot rewrite native
            # historical evidence; rollback deepcopy preserves independent state.
            native = tracker.update(people, innovation.copy(), stable, room_cap=cap)
            self._v75_native_tracker = tracker
            self._v75_native_tick = tick
            native = np.asarray(native, dtype=bool)
            if native.shape != (n,) or native.all():
                raise ValueError('inconsistent native vacancy')
            # The native matcher itself abstains when headcount exceeds its
            # inferred room capacity; report that explicitly.
            reason = 'native_supported' if people <= tracker.room_cap * n else 'native_capacity_unsupported'
            return native, reason
        except (ValueError, TypeError, ArithmeticError, IndexError, KeyError, AttributeError):
            self._v75_native_tracker = None
            self._v75_native_tick = None
            return zero, 'native_unsupported'

    def _v72_predict_vacant(self, b, now, soon, people, empty, eod_off, n_z):
        # Keep the existing learned call and V74 risk screening fully live,
        # even before the native/V75 authorization gate opens.
        if not V75_HYBRID_ENABLED:
            return super()._v72_predict_vacant(b, now, soon, people, empty, eod_off, n_z)
        try:
            guarded_learned = super()._v72_predict_vacant(b, now, soon, people, empty, eod_off, n_z)
        except (ValueError, TypeError, ArithmeticError, IndexError, KeyError, AttributeError, MemoryError):
            # Invalid optional model projection cannot take down physical
            # dispatch or authorize vacancy. Native inference has own checks.
            guarded_learned = np.zeros(n_z, dtype=bool)
            self._v72_prediction = None
            self._v74_last_coast_tick = None
            self._v74_last_safe_coast = None
            self._v74_vacancy_diag = {}
            self._v72_last = {
                'service': bool(now and not empty and not eod_off),
                'headcount': float(people), 'ready': bool(self._v72_ready),
                'reason': 'v75_optional_projection_failed', 'learned_supported': False,
                'vacant': guarded_learned.copy(), 'prediction': None,
                'room_feature_valid': np.zeros(n_z, dtype=bool)}
        native, native_reason = self._v75_native_vacancy(b, now, people, empty, eod_off, n_z)
        learned_supported, learned_admitted, occupied = v75_learned_evidence(
            self._v72_prediction, self._v72_room_valid, people, self._v72_ready,
            bool(now and not empty and not eod_off), n_z)
        tick = self._v72_call_tick
        known, safe = v75_coast_evidence(self, b, n_z)
        previous_known = getattr(self, '_v75_coast_known', None)
        previous_safe = getattr(self, '_v75_coast_safe', None)
        last = getattr(self, '_v75_coast_tick', None)
        if (previous_known is None or previous_safe is None
                or previous_known.shape != (n_z,) or previous_safe.shape != (n_z,)
                or not isinstance(last, (int, np.integer))
                or not isinstance(tick, (int, np.integer)) or (tick-last) % (7*288) != 1):
            previous_known = previous_safe = np.zeros(n_z, dtype=bool)
        # One or both contiguous physically known unsafe states are evidence
        # of insufficient reserve. Unknown states are NOT identified as unsafe.
        unsafe = (known & ~safe) | (previous_known & ~previous_safe)
        self._v75_coast_tick = tick
        self._v75_coast_known = known.copy()
        self._v75_coast_safe = safe.copy()
        # A separate causal feedback-consistency check may limit learned
        # influence. It never limits the native model or posterior diagnostics.
        checker = globals().get('v75_feedback_mask')
        if checker is None:
            feedback_ok = np.ones(n_z, dtype=bool)  # isolated hybrid ablation
        else:
            try:
                feedback_ok = np.asarray(checker(self, n_z))
                if feedback_ok.shape != (n_z,) or feedback_ok.dtype.kind != 'b':
                    raise ValueError('invalid feedback support')
            except (TypeError, ValueError, ArithmeticError, IndexError, KeyError, AttributeError, MemoryError):
                feedback_ok = np.zeros(n_z, dtype=bool)
        if V75_ADVISORY_ENABLED:
            selected, veto = v75_select_native_vacancies(native, learned_supported, learned_admitted,
                                                          occupied & feedback_ok, unsafe)
        else:
            selected, veto = native.copy(), np.zeros(n_z, dtype=bool)
        scoring_service = bool(now and not empty and not eod_off and
                               v72_valid_total(people) and people > 0)
        q = self._v72_last
        if isinstance(q, dict):
            q['v75_native_vacant'] = native.copy()
            q['v75_learned_supported'] = learned_supported.copy()
            q['v75_learned_admitted'] = learned_admitted.copy()
            q['v75_learned_occupied_majority'] = occupied.copy()
            q['v75_v74_guarded_learned'] = np.asarray(guarded_learned, dtype=bool).copy()
            q['v75_coast_known'] = known.copy()
            q['v75_coast_known_unsafe'] = unsafe.copy()
            q['v75_feedback_supported'] = feedback_ok.copy()
            q['v75_native_veto'] = veto.copy()
            q['vacant'] = selected.copy()
            q['v75_native_reason'] = native_reason
            q['v75_learned_reason'] = q.get('reason')
            q['reason'] = 'v75_native_advisory'
        self._v75_vacancy_diag = {
            'native_proposed_room_ticks': int(native.sum()),
            'selected_room_ticks': int(selected.sum()),
            'native_fallback_unsupported_room_ticks': int((selected & ~learned_supported).sum()),
            'native_retained_ambiguous_room_ticks': int((selected & learned_supported & ~learned_admitted & ~occupied).sum()),
            'native_retained_agreed_room_ticks': int((selected & learned_admitted).sum()),
            'native_retained_despite_occupied_evidence_room_ticks': int((selected & occupied).sum()),
            'native_vetoed_room_ticks': int(veto.sum()),
            'native_retained_feedback_unsupported_room_ticks': int((selected & occupied & ~feedback_ok & unsafe).sum()),
            'learned_only_disallowed_room_ticks': int((learned_admitted & ~native).sum()),
            'learned_unsupported_room_ticks': int((~learned_supported).sum()) if scoring_service else 0,
            'learned_not_in_service_steps': int(not scoring_service),
            'valid_learned_no_admission_room_ticks': int((learned_supported & ~learned_admitted).sum()) if scoring_service else 0,
            'known_unsafe_coast_room_ticks': int(unsafe.sum()) if scoring_service else 0,
            'native_gate_closed_steps': int(native_reason == 'service_gate'),
            'native_unsupported_steps': int(native_reason in ('native_unsupported', 'native_capacity_unsupported')),
        }
        return selected


class TransferPolicy(TransferPolicy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        if V75_HYBRID_ENABLED:
            self.v75_vacancy_statistics = {}

    def get_action(self, obs):
        if not V75_HYBRID_ENABLED:
            return super().get_action(obs)
        # Prevent a native gateway fallback from counting stale actor diagnostics.
        initial = self.actor
        initial._v75_vacancy_diag = {}
        answer = super().get_action(obs)
        for key, value in getattr(self.actor, '_v75_vacancy_diag', {}).items():
            self.v75_vacancy_statistics[key] = self.v75_vacancy_statistics.get(key, 0) + int(value)
        return answer
