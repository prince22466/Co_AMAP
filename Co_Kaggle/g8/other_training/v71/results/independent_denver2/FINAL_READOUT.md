# V71: final independent diagnostic and experimental parent decision

**Decision:** retain exact e11944fc… as an experimental V71 development
parent, not a promoted controller. Preserve exact cc6026c… as rejected
research evidence. Both earlier exposed candidates failed the strict
per-room temperature-tail gate; the contextual design also has a
source-level symmetric reserve defect. No further tuning on these outcomes.

## Independent result: B4 / Denver weather station2, January15–February14
All three locked arms completed 8,640 five-minute decisions. The new
stock-derived date strip was selected before outcomes and avoids the
enumerated V70 and protected V72 exogenous sequences. No inference-time
future weather, hidden room occupancy or simulator outputs were used by
the controller. Geometry/weather station identities are not wholly new.

| 30-day result | V68 | e119 | cc602 |
|---|---:|---:|---:|
| Competition loss | .008987654634828417 | same | same |
| Weighted energy cost | .002506704085567445 | same | same |
| Weighted carbon | .006150827938845052 | same | same |
| Weighted discomfort | .0003301226228157797 | same | same |
| Raw gas kWh | 32406.1008386741 | same | same |
| Raw electric kWh | 785.1413926374 | same | same |
| Physical source heat proxy kWh | 32406.0903820153 | same | same |
| Cold/hot occupied room steps | 409/118 | same | same |
| Worst occupied cold/hot K | 3.328338623/.927825928 | same | same |
| Opening cold/hot room steps | 69/12 | same | same |
| Terminal hot-water tank K | 350 | same | same |
| Retained storage spells / active gaps | — | 0/0 | 0/0 |

**Exact closed-loop parity:** action, occupancy/time, reward and delivered
service hashes match across all three arms. Every per-room full and opening
count and temperature extremum matches. All three raw CSV traces are exactly
identical when decompressed, and terminal solved-room, building-CV, interior
mass and tank sensible inventory snapshots are identical. The physical heating
audit agrees with pre-coil native return-water balance on all 4,280 positive-flow
steps per arm (max absolute error 1.14e-13 kWh). No unprotected, unverified,
rejected storage transactions, clock gaps, observed rate mismatches or
cumulative budget exhaustions.

**Why no change?** Each candidate observed only three full positive slew
samples and no full negative slew samples. The native heating controller
kept the tank ready; the support requirement correctly refused all positive
retention. Neither model activated, so the exact parity is evidence of
abstention, not of active tank optimization on a fresh building. Energy and
carbon were not lowered. The strict improvement gate fails; no 10% or
competition-score improvement claim.

## Earlier exposed Denver5 diagnosis (1,160 steps)

| Experimental arm | Peak retained inventory | Sum once over independent spells | Whole-run physical heat-input change | Strict per-room gate |
|---|---:|---:|---:|---|
| e119 | 1.700846 Wh | 3.401693 Wh | −3.042336 Wh | FAIL room20 cold +1 ULP |
| cc602 | 19.772339 Wh | 19.772339 Wh | −19.153661 Wh | FAIL rooms14/19 cold +1 ULP |

One native float32 temperature ULP here is 0.000030517578125 K. No rounding
or threshold relaxation to make the earlier tests pass. Both aggregate
occupied/opening worst values and counts were unchanged, and all weighted
objective parts improved slightly; these remain exposed development tests.

Physical source heat proxy decomposition (candidate minus V68, Wh):

| Component | e119 | cc602 |
|---|---:|---:|
| Actual coil heat | +.242865 | +.048018 |
| Actual measured-temperature shell model | +.117000 | +.573616 |
| Signed endpoint tank sensible inventory | 0 | 0 |
| Unassigned cooling-release floor residual | −3.402201 | −19.775296 |
| Total physically-accounted source heat proxy | −3.042336 | −19.153661 |
| Separate official command-target thermal meter | −4.674592 | −33.791117 |

The floor residual is inferred because each physical heat input is floored
at zero; it is unassigned release from cooling (not a measured additional
physical sink). Peak stored sensible energy is a state quantity, not the
whole-run energy saved. Do not accumulate the same contained energy over
every standby tick. Model-native thermal meter differs because its flow/shell
formula uses a command target rather than actual measured temperature.
Proxy not a substitute for official normalized objective or actual boiler
efficiency. Candidate active water target never artificially lowered; both
exposed runs naturally converged to the same 350K tank inventory.

## Why selected e119 rather than contextual cc602?
e119 is the smaller, simpler stock-physical bound, with verified genuine
positive retained-water behavior in exposed development and no unprotected
active gap on those replays. It is not perfectly comfort-preserving and
not a material optimization. Context cc602 enlarges measured retained
inventory using an empirical causal return interval and directional valve
packing; nevertheless its symmetric mid-band profile incorrectly uses
max(upward slack, downward slack) instead of min, allowing a modeled signed
deviation beyond one available comfort slack. The stored standby budget can
also exceed the current active reserve. Even if a fresh metric had been
positive it could not qualify without a separate corrected implementation
and independent lock. Existing nonnegative direct model-risk sums do not
guarantee physical thermal/coupled feedback safety. Real optimization
beyond these candidates remains open research.

The source notebooks are unchanged throughout the locks. E119 exact
notebook SHA256 e11944fc6b5963f2ae109aec642249a5d5264f34765626df9fb88d6100594b23.
CC602 rejected exact notebook SHA256 cc6026cd861fc5084a48f62ec509e2b215e9fd410935109d05548a7ffd5fa6e9.
Evaluation lock SHA256 2241f20f6dd456b7a66e53f9129f4261e1fdecdd49468d09a2d7e050f10a5f5e.
Final comparison SHA256 d1141cdabaf0e7c4e7828a4cbe20cb5c8bd8e38ddfbc31326e6d496b0ffdd5f5.
