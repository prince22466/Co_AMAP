# Historical V74 pooled benchmark review

This is an audit of the frozen historical pooled research notebook, not an independent/hidden evaluation or acceptance. The actual notebook SHA-256 is `57a6995178809bb1d23f026affe0fd085c44c878d02981ae35ae5fac6f7e6934`. Its published source-pinned build command reproduces that exact file. All staged day-planning source/archive hashes verify.

## Existing evidence

Re-executing the historical aggregate script on the actual local paired receipts and reward arrays reproduces the published aggregate byte for byte (SHA-256 `c705b8689a330336b64fc340043d2ec0c18f4fec6a1982cfe064ec505c5f928b`). There are 23,328 distinct candidate calls, paired against each of three baseline families. All explicit baseline and candidate notebook pins, scenario capture/config hashes, input asset hashes, legal room ordering, shared true evaluation labels/comfort bounds, actual action hashes and weighted score components were independently checked.

The fit index confirms that six generated-schedule cases used in fitting and three stock-randomized cases used in uncertainty calibration are disjoint, but all nine also contribute to the development results. No test split is represented here. The documented `-14.3671879%` mean loss vs V73, energy `+0.7782279%`, carbon `+1.0794851%`, discomfort `-79.2851450%`, 8,080 changed actions, 146 strict tail failures, no new >2/5 K crossings, and zero jointly qualifying cases remain valid descriptions of that historical engineering experiment. They are NOT performance evidence for a new code revision.

## Findings

1. The historical opening helper counts the first **recorded** occupied tick in each day, even when the episode began occupied or with fewer than 60 recorded vacant minutes. This added three left-censored windows: cases 03, 04, 09. The correct uncensored denominator is **59**, not 62, for both 15- and 60-minute windows. Those extra windows have zero person-degree-minutes in all arms, so the existing aggregate first-hour PDM (V73 3908.0629 → V74 642.2331) is unchanged. The independent stricter helper is included in `audit_pooled.py`, excluding both left-censored first arrivals and intervals that do not fit entirely within the recorded day. See the aggregate `receipt_audit.json`.
2. The original summarizer asserts the candidate's exact notebook hash but does not enforce each comparator's hash; a mislabeled baseline could silently be accepted if data and labels match. The independent audit enforces historical V73 and R3 hashes and the exact per-climate diagnostic baseline hashes. All actual existing receipts pass. Regression checks detect a falsified baseline pin/action digest.
3. The historical benchmark's `active_target_steps` counts only V73 planner diagnostic keys, not V74's recovery or room planning keys, and consequently reports only 19 steps across the nine pooled runs (the service-comparison layer increments an inherited V73 key), despite many more recovery/room interventions. It does not affect the official reward or published changed-action count. Do not equate that counter with active V74 intervention; if extending telemetry, introduce a separately defined V74 control-level intervention counter.

No historical receipt is rewritten by the audit. Retain the original results as immutable evidence and clearly separate any later code changes and fresh benchmark.

## Reproduction

Run `audit_pooled.py --help` for the expected local-only arguments. It requires the exact historical archive and authorized FIT captures/replay receipts. The test module runs via `python -m unittest -v test_audit_pooled`. No raw room traces or oracle data are included.
