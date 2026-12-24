# V70 Denver safety repair — bounded standby storage with exact rejoin

**Development/diagnostic only; not a new held-out result or production policy.** Original V70 retains nearly all idle tank heat; Denver5 native first reheat follows 11 no-flow precharge ticks (310→337.5K), while V70's warmer actual tank is 350K. The changed physical coil dose perturbs later room feedback, so same commands alone do not ensure same service.

Two separate candidates were tested, without touching fresh panel:

1. **Strict full-precharge evidence guard** in ../v70-precharge. It rejects retention until a completed true native cooldown/no-flow precharge/first-service cycle proves the whole legal 310→350 swing could finish before any positive valve. Requires ≥3 unsaturated native warming increments and conservative lower slew from min observed minus 2 float32 ULP, a whole observed 350K witness before first valve, an extra control interval, and no contradictory past cycle. This is empirically conservative not a mathematical guarantee. In Atlanta 96h, both complete native cycles had 11 no-flow precharge ticks but conservative need18, so guarded policy blocked all 157 economic opportunities and issued all 1,152 native actions exactly (no score improvement). Denver diagnostics retain the same rollback logic.
2. **Bounded standby + exact precharge rejoin** here, frozen notebook SHA 69eee3aa33b3dd4d8e6f08dd969985b120d6deae8614c63235abf5442d9ac7d1. Extends the independently frozen physics-layer d2dad1764bbc6a51b06e0da5f0d8b41591180698fccd805c3f79e2fb309c2008 (CAPI exact source) by recording observed no-flow native lead cycles. Requires ≥1 complete actual native cooldown/service cycle. Earlier startup-only high-command lead can reduce the admissible lead but cannot provide positive support; native-cycle variation sets a larger reserve if needed. Lower rate bound = min observed actual native-supported rising rates minus two float32 ULP. Reserve max(2 sensing/actuation intervals, complete-cycle observed lead spread); these are causal conservative engineering guards, not fitted city rules.

The parent original storage-economic decision remains necessary. The retained target is capped by the native down-target plus safe lead×lower measured slew, never above measured actual tank. While actual held water is warmer than the planning-only virtual native reference and zero flow continues into native precharge, defer full top-up: command max(actual, next virtual reference) (ceiling native target); resume exact native command after observed rejoin. This avoids advancing held actual tank by native full heating slew prematurely. Any positive water demand before rejoin, or unverified reference after a data gap, disables further retention and records a diagnostic failure. Inherited inverse valve fallback was independently tested by physics lane; any reliance on it is explicitly recorded and does NOT count as exact rejoin safety. Runtime sees only current/past gateway/native commands, no private meter/future/room labels or building identity.

Causal observation history is not proof future first demand occurs after the historical lead. Consequently a later unexpected valve can cause a real gap that cannot be undone by lowering a tank target that instant. A deployment needs measured absence of such gaps and full independent safety tests. Do not equate exact source-level commands or approximate model supply with guaranteed equal physical room temperature.

## Verified utility on prior Atlanta1 Apr4, 1152 matched steps (96h)

- V68 loss .0013989429288257151 → rejoin .001292131132604861 (**−7.63518%**). Weighted discomfort exactly equal, energy cost −3.46336%, carbon −13.00131%.
- Gas 218.506174→181.125077 kWh (−37.381098). All electric equipment totals exactly equal, occupancy and initial/final CV/slab/tank inventory exact. Nominal retained sensible inventory 22.49945 K × 1.7416667 kWh/K ≈39.18654 kWh, consistent with model's actual gas saving after incremental shell dissipation; not a real-world energy audit.
- 159 capped retention commands (includes pre-divergence cap), 9 wait commands, 0 early active gap, 0 unsupported reference gaps and 0 inherited inverse fallback invocations. 984/1,152 complete action hashes match native; first change t405.
- At t565−571 sensed actual held332.49945K while native reference rises from312.5→327.5K. t572 stock reference330K, request332.5; t573 actual=reference332.5 and return exact native350 command; t575 first positive valve before-step tank **337.5K in both**. All 1,151 supported virtual tank observations matched measured native tank from independent strict rollback to ≤1e−4K; all 96 prior hourly native tank values exactly matched. Every step’s actual weighted discomfort and aggregate occupied maxima/counts exactly equal; full and opening-hour per-room tail receipts also match.
- These are matched actual simulator data on the prior development case, not a heldout or claimed 10% general improvement. Denver run is tracked separately in denver-comparison.json when complete.

## Reproduction

The scripts use the existing pinned local simulator and exact original notebook/receipt evidence, no changed scorer. Rebuild exact candidate by appending rejoin.py to parent-frozen.ipynb (verified parent SHA; the appended class inherits exact prior physics methods). Execute with single-thread BLAS:

~~~sh
python make.py
python -m unittest -v test_rejoin.py
python run.py atlanta
python run.py denver --steps 4370
python compare.py
~~~

First candidate (separate strict precharge evidence) is in ../v70-precharge; preserve its original hashes and results. The Denver prefix uses already exposed stock V68 exact action/reward archives from original V70 failure and includes both original peak timestamps (indices 1011 room70, 4320 room58). Atlanta uses exactly original April4 seed440031 occupancy and440032 convection, and exact original comparator config receipt; not a stock 30-day pair. Both actual corrected runs start from fresh simulator and same seed. No new blind scenario data/outcomes were accessed.

## Completed exposed Denver5 prefix through both original regression peaks

- 4,370 identical stock steps and matching actual occupancies, native loss .0037781080273181344 → rejoin .003773387071426542 (**−0.124956%**). Weighted discomfort exact equal; energy cost −0.112283%, carbon −0.134025%. Gas9,266.010940→9,253.474595 kWh (−12.536345). All electric totals (399.474499 kWh) and original native initial and terminal CV/slab/tank inventory match exactly.
- 4,206/4,370 full typed action hashes and 4,271/4,370 individual score decompositions match native exactly. All 4,370 actual per-step weighted discomfort/aggregate room tails, and every individual room's full and opening-hour tail metrics match exactly. Cold/hot steps 428/253, worst1.318176K/.525635K, opening87/49, exact native.
- Physical witness: **4,369/4,369 supported virtual native tank observations exactly equal actual native measurement; all 1,416 positive native valve-command observations match real before-command tank exactly.** Actual rejoin tank disagreed with stock only during 98 zero-flow steps (1045–1142). The native startup precharge (no prior true cooldown) observed 5 ticks, and complete native cycle observed 11. Startup lead caps the conservative allowable retained floor at317.499815K after one observed full cycle. 161 floor commands, three no-flow rejoin deferrals; first following positive valve after nine native precharge ticks (t1149): physical actual and planning reference both332.5K. No active gap, unsupported reference or inherited compensation.
- **Room70 at original hot t1011:** native and rejoin 296.95855712890625K with occupant present (original frozen V70 297.878998K). **Room58 at original cold t4320:** native and rejoin 292.68182373046875K with occupant present, cold miss1.31817626953125K (original V70 miss1.451019K). See independent physical-verification.json. This covers the two original worst events and all intervening actual trajectory, but is a prefix, NOT full 30-day safety.

Full Denver diagnostic with exact same frozen notebook is now separately executing all8,640 stock steps. No model or evaluation selection based on fresh panel; do not promote on prefix alone.

## Complete 30-day Denver repair diagnostic (8640/8640 actual stock steps)

The frozen exact rejoin notebook (SHA69eee3aa...) passes the original exposed Denver room safety gate through all 30 days, not only its two bad-event windows.

| Metric | V67 = V68 (original exact shadow) | Rejoin |
|---|---:|---:|
| Mean loss | .0032688458474742295 | .003263251141710605 |
| Relative loss | baseline | −0.1711523% |
| Weighted discomfort | 0.00007729053718952091 | exactly unchanged |
| Weighted energy cost | reference | −0.1427692% |
| Weighted carbon | reference | −0.1892935% |
| Raw gas | 15,410.353794070446 kWh | 15,380.728381878430 kWh |
| Every electric meter | native | exactly unchanged |
| Whole occupied cold/hot steps | 734 / 603 | 734 / 603 |
| Whole worst cold/hot miss | 1.3181762695 / .7520141602 K | exactly unchanged |
| Opening cold/hot steps | 153 / 126 | 153 / 126 |
| Opening worst cold/hot miss | 1.3181762695 / .5658874512 K | exactly unchanged |

Every one of 8,640 actual per-step weighted discomfort/aggregate room-tail observations matches the original frozen native benchmark. Every individual room's full-horizon cold and hot step-count and peak gate passes. Original full archive has only aggregate opening-hour metrics, not all room-specific opening extrema; supplementary per-room opening equality is directly established on the matched 4,370-step prefix. Original global opening-hour gate is fully checked on all 8,640 steps.

6961 complete action hashes, 7161 individual official score decompositions match native exactly. All exogenous occupancy, timestamps, stock input file hashes, simulator core-source hashes, existing V67 exact shadow parity verified. Same full final CV, slab and tank inventories, including exact final tank350 K. Gas saving29.625412 kWh is not borrowed terminal inventory.

Three partial-storage cycles; 1,671 capped no-flow commands, 8 defer commands. First actual water service after each hold cycle met the counterfactual reference exactly: lead9 ticks at332.5K, lead8 at330K, lead10 at335K. Recorded active gap0, unverified gap0, inverse fallback0. The independent physical audit against actual native water measurements is complete for the historically recorded 4,370-step prefix (4,369/4,369 reference values and 1,416 positive native valve-command physical water inputs exact). Full continuation independently matches actual stock room metrics/state-sensitive actions and measured electrical and inventory outcomes; it does not pretend a separate complete native water sensor trace was archived.

Both Denver target rooms' original temperatures and every original global safety metric fixed without changing incumbent room decisions in observed service. The corrected loss is 1.5937% higher than the original unsafe V70 (.00321206049); some prior claimed energy saving is relinquished to retain exact room service. **10% target not reached**, and this is the originally exposed failure case, not a new held-out or private leaderboard result.

Score precision: the original baseline reports mean official reward magnitude .0032688458474742295; its weighted component sum is .0032688458493115653 (difference1.8373e-12 from reward representation). Revised runner checks each actual returned reward against all measured official weighted components and reports their exact summed mean. Relative weighted-sum comparison is −0.17115238%; compare_full.py uses the original benchmark decomposition tolerance ONLY; every discomfort and room-tail safety test uses unrounded no-worsening. No threshold on safety changed.

Complete receipt, compressed actual traces and action hashes in denver-8640. Re-run against original stock complete baseline with python run.py denver --steps 8640; python compare_full.py. This completes the exposed repair diagnostic. The separate pre-registered fresh pair/date panel and independent candidate freeze are handled by the parent; no fresh environment was run here.

Portable package notes: set CO_AMAP_ROOT to pinned repository, V70_OLD_DENVER to original case1/v68 complete receipt+trace+terminal directory (adjacent original v70 receipt), V70_OLD_ATLANTA to original A1audit 1152-step native receipt/config/actions directory, and V70_STRICT_GUARD to adjacent strict guard handoff. To compare archived traces, unpack each trace.jsonl.gz at its run directory (retain original compressed copy). Set V70_NATIVE_PHYSICAL_TRACE to original Denver physical68/rows.jsonl for supplemental physical verification. Reproduce in new directories if rerunning a completed arm (runner refuses accidental overwrite). All simulation reproduction requires existing installed pinned simulator dependencies. Included prefix, Atlanta and full Denver receipts are all complete.
