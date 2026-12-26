"""Optional causal, prior-error-only support for learned occupancy authority.

This is NOT online retraining, a calibrated interval, or proof of occupant
presence. It merely withholds *learned-dependent* control where the preceding
thermal forecast failed its existing physical uncertainty screen. The native
policy remains authoritative; never feed this proxy into the occupancy target
or use it to create synthetic labels.

Embed before the V75 hybrid overlay. Intended call from its learned authority
selector: `learned_supported &= v75_feedback_mask(self, n_z)`; native
proposals and physical/emergency guards must remain independent.
"""

V75_FEEDBACK_GUARD = True


def v75_feedback_support(measured, prior_forecast, prior_sigma, skip_adapt, n):
    if n < 1:
        return np.zeros(max(n, 0), dtype=bool)
    empty = np.zeros(n, dtype=bool)
    if skip_adapt or prior_forecast is None or prior_sigma is None:
        return empty
    try:
        t, p, s = (np.asarray(x, dtype=float) for x in (measured, prior_forecast, prior_sigma))
        if any(x.shape != (n,) for x in (t, p, s)):
            return empty
        finite = np.isfinite(t) & np.isfinite(p) & np.isfinite(s) & (s >= 0.)
        # Match the existing V74 physical envelope; a declared engineering
        # 2-sigma screen, not a coverage probability or an occupant label.
        with np.errstate(over='ignore', invalid='ignore'):
            err = np.abs(t-p)
        return finite & np.isfinite(err) & (err <= 2. * s)
    except (ValueError,TypeError,ArithmeticError,MemoryError):
        return empty


def v75_feedback_mask(actor, n):
    if not V75_FEEDBACK_GUARD:
        return np.ones(n, dtype=bool)
    contract = getattr(getattr(actor,'response',None),'_v72_predict_contract',None)
    value = contract.get('v75_feedback_support') if isinstance(contract,dict) else None
    if not isinstance(value,np.ndarray) or value.dtype != np.bool_ or value.shape != (n,):
        return np.zeros(n,dtype=bool)
    return value.copy()


class AdaptiveMaterialZoneResponse(AdaptiveMaterialZoneResponse):
    def predict(self,temperature,*,outdoor=None,skip_adapt=False):
        if not V75_FEEDBACK_GUARD:
            return super().predict(temperature,outdoor=outdoor,skip_adapt=skip_adapt)
        # The prior prediction/sigma refer to this actual observation. Test
        # before calling parent: it expands sigma and updates gain/history.
        support = v75_feedback_support(temperature,self.prev_current,self.sigma,
                                       skip_adapt,len(self.gain))
        result = super().predict(temperature,outdoor=outdoor,skip_adapt=skip_adapt)
        self._v72_predict_contract['v75_feedback_support'] = support
        return result
