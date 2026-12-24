"""Corrected-parent transaction guard for the transferred research residual.

The V71 prepare call remains single and exactly where the corrected parent
executes it. V73's old pre-prepare flag alone cannot see a contradiction or
fault first discovered by the new current-step V71 validation. Recheck the
actual result of that single prepare, before native actor planning. Never
change parent time/rate state, measured water, weights, or the native action.
"""

class _V73CorrectedTankSafety(V71TankSafety):
    def prepare(self, baseline, obs, actor):
        previous_contradictions = self.rate_transition_contradictions
        super().prepare(baseline, obs, actor)
        if getattr(actor, '_v73_active', False):
            actor._v73_storage_blocked = bool(
                actor._v73_storage_blocked
                or not self.valid
                or self.rate_transition_contradictions != previous_contradictions
                or self.fault_latched
                or self.outstanding_unverified
                or self.actual != self.reference
            )


class TransferPolicy(TransferPolicy):
    """The corrected V71 prepare is authoritative before V73 residual inference."""
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.storage_safety = _V73CorrectedTankSafety()
