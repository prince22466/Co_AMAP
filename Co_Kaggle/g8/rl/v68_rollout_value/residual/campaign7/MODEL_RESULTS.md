# C7 outcome: prespecified native-only census stop

Large recorded menu streams are stored in checked gzip parts. From the project root run `python residual/campaign7/unpack_artifacts.py` before using data links or reproducing calibration. See [artifact manifest](artifacts.json).

**Stop; retain unchanged V68.** No gradient, line-search or blind simulator
trial was authorized or launched. No reward-gradient coefficients were
fit. This is a feasibility/support result for a particular bounded
shared correction family, not evidence that all repeated-feedback
policies fail.

The score mapping's 2D PCA features were genuinely fitted to the exact
8,655×243 earlier development input matrix, without reading its outcomes,
and frozen before the census. A prospective, outcome-free feasibility
test then asked whether symmetric perturbations in those two directions
could choose distinct proposed local command aliases across buildings within the
preregistered trust region.

## Honest source coverage

| Fixed direction-training case | Native prefix ticks | Eligible observed native menus |
|---|---:|---:|
| Layout 1 / Fairbanks (wg11) | 51 | 7 |
| Layout 2 / Phoenix (wg26) | 48 | 205 |
| Layout 4 / Atlanta (wg45) | 60 | 0 |
| Layout 7 / Atlanta (wg78) | 60 | 79 |
| **Total** | **219** | **291** |

These are four actual independently verified prefixes. The empty
layout-4 stream was retained at its full quarter case weight with
zero disagreement. It was not replaced or imputed. The
[pre-intervention census amendment](CENSUS_AMENDMENT.md) explicitly
handles that verified empty case and preserves all original thresholds.

## Fixed radius calibration (no outcomes)

Each of the four arms must select distinct proposed local command aliases on at least two
different cases; their mean equal-case changed fraction must remain at
most 10%. The same radius must pass both conditions. Native scores and
physical command aliases came from the pinned V68 menu, not simulated
performance labels.

| Radius (native menu-scale fraction) | d0− changes | d0+ changes | d1− changes | d1+ changes | Mean changed fraction | Eligible |
|---|---:|---:|---:|---:|---:|---|
| 1/64 | 1 | 0 | 0 | 0 | .02894% | No |
| 1/32 | 2 | 1 | 1 | 0 | .12297% | No |
| 1/16 | 4 | 2 | 2 | 1 | .27488% | No |
| 1/8 | 8 | 8 | 2 | 2 | .62159% | No |

**All changes in this table occurred in layout 2 / Phoenix.** None of
the other three cases selected a distinct proposed local command alias at any declared
radius or sign. Thus the 10% cap is not the limiting condition; the
cross-building identifiability requirement fails even at the largest
allowable radius. Counts are potential local choices on a pristine
native-prefix path, not independently applied interventions.

Stop was decided by the fixed rule before measured intervention
outcomes were available. The feature axes could shift native scores
without changing commands outside that Phoenix case; learning from
only those changes cannot identify a transferable policy gradient.
No claim of energy saving, discomfort change, absolute forecast
improvement or full-episode performance follows from this census.

## Reproduction records

- [Protocol](POLICY_PROTOCOL.md), [both-directions amendment](POLICY_AMENDMENT.md), [receipt-aware amendment](CENSUS_AMENDMENT.md), [runbook](MODEL_RUNBOOK.md).
- Frozen feature axes SHA-256 `1391ba7130d37e74ca8bad645ec8ded5dad44fdff482d8afe55eeb80e26bdc12`.
- Complete [calibration table and receipt pins](frozen/census_report.json), SHA-256 `a8bdb673d146112437b2b76d48bfe870df1137caf14ffc9a8c7e7813e2d47b72`.
- [Stop-policy artifact](frozen/gradient_policy.json), SHA-256 `860249a3871a6623a4fbbbd9b6f80fa0a4abf16b164d97cd709b8392d1990cb7`. A null radius and empty case assignment mean **do not launch**.
- All 21 collector, model and census amendment tests passed. The axes source/hash remained unchanged.

A future, newly planned experiment could learn shared score directions
using variation in *within-menu candidate differences* rather than the
dominant variance of previously executed native actions; eligibility
still must be tested on a new prospectively bounded native census across
building regimes before rewards are used. This is a next research
hypothesis, not a retroactive change to C7 or authorization to widen its
perturbation limits.

### Independent audit

All 21 tests and four exact source/trace receipts passed independently. The
axes, census report, and stop policy reproduced byte-for-byte; the audit
intercepted feature loading and confirmed only development X and row
provenance were read. Alias counts are proposed local commands on the
unchanged native prefix; shared plant or final actuator projection could
collapse even these differences. No alternative gateway command was
executed, and the census is not a measured policy outcome.
