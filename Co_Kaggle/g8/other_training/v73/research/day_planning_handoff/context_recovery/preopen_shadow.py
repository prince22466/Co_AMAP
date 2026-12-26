"""Adapter appended to exact corrected V71 + frozen V72 observer runtime.

No action changes. The model is optional; the observation/recovery summaries are
consumed only by the FIT census evaluator after the legal policy call.
"""
class _V73FitTankGuard(V71TankSafety):
    def prepare(self, baseline, obs, actor):
        old = self.rate_transition_contradictions
        super().prepare(baseline, obs, actor)
        actor._v73_context_blocked = bool(
            not self.valid or self.rate_transition_contradictions != old or
            self.fault_latched or self.outstanding_unverified or self.actual != self.reference
        )


class AdaptiveBuildingActor(AdaptiveBuildingActor):
    # The V72 observer's apply/targets capture causal features, but V72's
    # aggregate-based closure override is NOT part of the controller under test.
    _closure_hours = _V73FitNativeActor._closure_hours

    def _pre_recovery_targets(self, outside, current, idle, sl, baseline):
        native = super()._pre_recovery_targets(outside, current, idle, sl, baseline)
        pred = self._v72_prediction
        count = pred.get('count_prediction') if pred else None
        row = dict(first=sl.start, stop=sl.stop, native_active=native is not None,
                   flush=native is not None and bool(native[2]),
                   storage_blocked=getattr(self,'_v73_context_blocked',True))
        self._v73_context_rows.append(row)
        if row['storage_blocked'] or row['flush'] or not count or not count.get('supported'):
            return native
        future = count.get('future_60min')
        if not future or not future.get('supported'):
            return native
        p = np.asarray(future['distribution'], dtype=float)[sl]
        x = np.asarray(future['count_values'], dtype=float)
        if (p.ndim != 2 or x.shape != (p.shape[1],) or len(x) < 1 or x[0] != 0
                or not np.isfinite(p).all() or np.any(p < 0.)
                or not np.allclose(p.sum(axis=1),1.,rtol=0.,atol=2e-6)):
            return native
        lo, hi = baseline.comfort
        sig = np.asarray(self.response.sigma[sl], dtype=float)
        gain = np.asarray(self.response.gain[sl], dtype=float)
        if (not all(np.isfinite(v).all() for v in (current,idle,sig,gain)) or np.any(gain <= 0.)):
            return native
        row.update(occupancy_mass=np.clip(1.-p[:,0],0.,1.),
                   expected=p@x, sd=np.sqrt(np.maximum(0.,p@(x*x)-(p@x)**2)),
                   cold_idle=np.maximum(0.,lo-idle), hot_idle=np.maximum(0.,idle-hi),
                   gain=gain.copy(), sigma=sig.copy(),
                   current_risk=int(self._emergency_risk(current,idle,np.ones(len(idle),dtype=bool),lo,hi,False)[0]),
                   active_target=np.abs(np.clip(np.zeros(len(gain)),(native[0]-idle)/gain,(native[1]-idle)/gain)) if native is not None else None)
        return native

    def apply(self,b,obs,nominal):
        self._v73_context_rows = []
        return super().apply(b,obs,nominal)


class TransferPolicy(TransferPolicy):
    def __init__(self,building_meta_data,action_spec):
        super().__init__(building_meta_data,action_spec)
        self.storage_safety=_V73FitTankGuard()
