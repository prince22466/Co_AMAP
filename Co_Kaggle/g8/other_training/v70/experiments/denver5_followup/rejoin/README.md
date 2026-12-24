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

Portable package notes: set CO_AMAP_ROOT to pinned repository, V70_OLD_DENVER to original case1/v68 complete receipt+trace directory, V70_OLD_ATLANTA to original A1audit 1152-step native receipt/config/actions directory, and V70_STRICT_GUARD to adjacent strict guard handoff. To compare archived traces, unpack each trace.jsonl.gz at corresponding run directory (retain original compressed copy). Set V70_NATIVE_PHYSICAL_TRACE to original Denver physical68/rows.jsonl for supplemental physical verification. All simulation reproductions require installed environment. Full8640 diagnostic is pending separately; included 4370 prefix/Atlanta96h receipts are complete.
