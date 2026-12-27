"""Small, independently switchable timing patch on the pinned V74 source.

This controls routing only. It does not modify learned weights, state or legal
actuator limits, and must be applied before running the inference server.
"""

EOD_BEFORE = '''        # Positive or unknown headcount cannot justify an inferred early shutdown
        # within the public/overridden comfort schedule.
        eod_off = bool(self.end_steps >= 12 and near_eve and math.isfinite(people) and people == 0.)'''
EOD_AFTER = '''        # V75: isolate legacy EOD behavior for matched experiments. Keep the
        # positive/unknown-headcount veto by default until the tradeoff is
        # actually evaluated; the old rule can switch off an occupied building.
        eod_off = v75_eod_off(self.end_steps, near_eve, people)'''
ANCHOR = '''# V72 extension appended to the exact V71 notebook after replacing its direct'''
TIMING_HELPERS = '''# V75 timing ablations. Native closure routing is restored by default.
# The exact legacy EOD arm is opt-in; known-positive/unknown public headcount
# must not induce premature shutoff within the current service schedule.
V75_RESTORE_NATIVE_CLOSURE = True
V75_LEGACY_EOD = False


def v75_eod_off(end_steps, near_eve, people):
    if not (end_steps >= 12 and near_eve):
        return False
    return bool(V75_LEGACY_EOD or (math.isfinite(people) and people == 0.))


'''
CLOSURE_BEFORE = '''        hours=super()._closure_hours(baseline,dow,hod,now,soon,people,rooms)
        if math.isfinite(people) and people>0.:
            # Positive *measured* aggregate is evidence of occupancy. Native
            # calendar or inferred holiday must not suppress all-room service.'''
CLOSURE_AFTER = '''        hours=super()._closure_hours(baseline,dow,hod,now,soon,people,rooms)
        if V75_RESTORE_NATIVE_CLOSURE:
            # The native V68/V71 method has already handled credible holiday,
            # weekend and business-hour unscheduled arrivals. In particular,
            # it distinguishes ordinary closing (the count may describe the
            # preceding interval) from a new unscheduled arrival.
            return hours
        if math.isfinite(people) and people>0.:
            # Original V72 broad positive-headcount override; ablation only.
            # Native calendar or inferred holiday must not suppress all-room service.'''


def patch_source(source: str) -> str:
    """Guard exact unique source anchors; no partial or ambiguous edit."""
    pairs = ((ANCHOR, TIMING_HELPERS + ANCHOR),
             (EOD_BEFORE, EOD_AFTER), (CLOSURE_BEFORE, CLOSURE_AFTER))
    if any(source.count(old) != 1 for old, _ in pairs):
        raise ValueError('Expected exact V74 timing anchors not found uniquely')
    for old, new in pairs:
        source = source.replace(old, new, 1)
    compile(source, '<V75 timing-patched source>', 'exec')
    return source
