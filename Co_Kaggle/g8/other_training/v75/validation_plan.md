# V75 evaluation plan (not executed)

## Endpoint and experimental controls

- Exact current V71: SHA-256 `6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456`.
- Exact current V74: SHA-256 `89c2997b3088911a1808d21035c318ffdc364c519e25dbd76b76a4058df40536`.
- Exact built V75: pin the build receipt before opening evaluation outcomes. Record the actual hosted artifact identity separately if available; a Git file identity is not a Kaggle submission identity.
- The V75 comparison is an engineering proposal, not a claimed win. No new official score and no 30-day rollout results are included. Historical development data must not be used as fresh validation.

## Design

Use matched 30-day (8,640-decision) episodes with identical buildings, weather, occupant schedules and simulator seeds. Freeze at least two separate case groups: stock-like scenarios and generated variable-occupancy scenarios (first arrivals, late arrivals, same-day reopenings, holidays and zero-net room transfers). Hold out whole building geometries and weather stations; include large headcounts and room counts near the V72 resource envelope, cold/heating and hot/cooling weather. Keep all eligible cases, including no-op cases. Do not select or tune a checkpoint using the public leaderboard or this final test. Use one record per scenario, not independent samples per room-tick.

First validate the unchanged V71 and V74 endpoints against their pinned artifact hashes, then run V75. To attribute the observed V71→V72 regression separately, use a factorial comparison of native vs learned vacancy bundle and legacy vs revised EOD, plus a fifth learned arm with the native 84-step authorization gate restored while inference continues. Also isolate any positive-headcount closure override from EOD. Compare V75's native-plus-advisory policy with a native-only control arm (keep recovery/plant model fixed). Do not combine independent timing and vacancy changes when assigning causal credit. If a streamed inference path is enabled for diagnostics, compare posterior/score/admission parity on small supported shapes, peak allocations/elapsed time and unsupported frequency on large shapes; do not allow unqualified large-shape forecasts to control HVAC.

## Scoring and diagnostics

- Primary: organizer equal-scenario mean weighted loss, official energy-cost, carbon and discomfort components, plus raw electricity/gas kWh separately.
- Report per-case paired changes, wins/ties/losses with explicit tolerance, median/worst differences and subgroup means. No risk claim from the public 33% subset.
- Opening/reopening: first 5/15/60 min occupied person-degree-min, worst cold/hot excursion and counts above 1/2/5 K, actual rewarded occupancy and service. Track rebound and worst-room metrics across entire episode.
- Vacancy: source-specific native proposals, supported learned probabilities, unsupported evidence, valid model veto, strong disagreement, physical veto, final vacancies, truth-aligned false-vacancy occupied room-ticks, actual airflow/reheat changes. Log `day_steps`, not wall-clock hours, and separate early/mid/late day. Measure forecast-count accuracy and intervention outcomes separately; factual shadow and actual trajectory are distinct.
- Resource fallback: rejected frames by resource reason, room-level support/veto/admit; no future realized headcount, raw room labels, or future weather as runtime input.
- Shutdown: positive/zero/missing headcount, public comfort clock, ordinary evening and unscheduled/holiday/weekend reopening, actual active equipment and first-hour rebound after reopening.

Acceptance: lower mean loss, energy cost and carbon without increased aggregate discomfort, no worse material per-room/occupied-opening tails, valid commands, and no new storage/transaction faults. Report any failed condition; a locally better mean is not independent or universal qualification.
