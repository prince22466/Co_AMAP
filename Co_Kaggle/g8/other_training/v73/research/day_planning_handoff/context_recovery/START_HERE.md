# V73 recovery timing: FIT research only

## Runtime and hypothesis

Canonical draft PR #309 (`1af39c0f`) still embeds the historical V73 checkpoint
on corrected V71; it does not consume V72. The old PR evaluator class pins the
historical e119 parent even though the canonical notebook was rebased. This
experiment instead uses exact corrected V71 `6157baff…a456`; the frozen V72
distribution observer `0c0436e7…` is optional and does not replace V71 occupancy,
closure, EOD, or physical control. We measure the actual organizer callbacks
subsequent to legal actions. Do not mix the archived failed ES benchmark with
these known-FIT prefixes; neither is independent acceptance.

The 864-step engineering census (`preopen_census.py`, `preopen_shadow.py`,
`census-aggregate.json`) matched action, observation and reward digests across
2,592 native/shadow decisions, with first-hour opening discomfort accounting for
16.14%/13.73%/21.67% of total loss in three FIT cases (pooled ceiling 17.23%).
At least 58% of that opening discomfort would need to disappear to reach the
10% target from opening discomfort alone, assuming zero additional resources.
There were only five potentially eligible active preopening AHU decisions with
usable future forecasts, safe storage and no present emergency, one with an
occupancy-weighted cold-risk rank change. V72's +60-minute count distribution
is not an exact first-arrival prediction: present counts cover [t-5,t), future
counts cover [t+55,t+60). Use expected count, occupancy mass, SD and matching-day
support as optional features, not labels or unconditional control signals.

## Registered single-AHU timing experiment

Ex ante timing registration in `timing_prereg.json`; selected anchors in
`timing_frozen_anchors.json`. On the native preopening shoulder, briefly move only
the native thermal countdown by ±1 step, two ticks, one AHU. It reuses the native
thermal glide, physical capacity, dispatch and legal output; the shift does not
alter clock, declared occupancy, native flush behavior or the V71 storage
transaction. ADVANCE means one fewer step until ready; DEFER means one more.
No changed normal/occupied setpoint, plant raw head or online reward update.
Same-step contradictions/faults/gaps abstain; current/strong forecast emergency
and flush paths are excluded. Compare two actual complete opening windows with
identical whole-building occupancy and byte-identical pre-fork observations and
commands, and check official delayed terms, all-room tails, later reopening,
storage state and actual emitted shared water setpoint.

Across six already-known FIT buildings in Fairbanks, Phoenix and Singapore, the
zero intervention path matched 6,912 native observations/action/reward records
exactly. Admitted dry timings: 0/0/0/3/1/4 causal AHU-ticks across case numbers
01/02/04/05/07/08. Only Phoenix 05 and Singapore 08 had a causally selected
anchor with a usable remaining prefix; Singapore 07 was right-censored at the
last tick. Both ADVANCE arms abstained exactly. Both DEFERs changed commands
at ticks 575 and 576, then diverged in 260/285 continuation commands; official
resource score terms marginally improved, but discomfort increased, so
continuation loss worsened by 0.0003022% and 0.00009766%. There were 25/18 strict
room/tail failures; no new storage faults, shared water setpoint unchanged on
intervened ticks, and exact actual occupancy timeline. No qualifying action
label, no learner fit; local step-level receipts remain private. All selected
runs have exactly two complete later openings. Full results: `timing_summary.json`.

## Reproduction

Needs repo Smart Buildings simulator environment, exact corrected V71 and
canonical V72, and an authorized local FIT-only development index for the named
scenarios. Reuse PR #309 `v73_eval.py`, `v73_metrics.py`, and `v73_model.py` helpers
at the pinned revision; no old evaluator class or sealed role loader is invoked.
Run `timing_fit.py --help`; `run_timing_fit.sh` shows the original local launch.
Run `native` and `discover` on all registered cases; compare exact parity and
freeze `summarize_timing.py freeze` before any `advance`/`defer` arm. Execute only
the frozen noncensored cases with `--plan` and matching `--plan-sha` and produce
aggregate-only `summarize_timing.py score`. The separate `resource_census.py`
is observational and must never be embedded as a model input. Public policy
inputs use only current observations, native state and previous emitted actions.

## Equipment and SAT follow-up

Reply to the same-flow fan/recirculation question using official meters, not
command frequency: `resource_aggregate.json` has 6 × 1,152 native decisions. With
the actual running fan floor and max actual damper, the fixed-flow pressure
ceiling was exactly zero in all 2,750 running AHU ticks. Recirc at cap in 2,698
running ticks. The warm cases had 1,577 compressor-active building ticks. Energy
shares are raw kWh, not the normalized competition score. Compressor uses the
absolute metered electrical rate per the official scorer; cooling signs are not
savings. A gas and compressor meter coincidence is not proof of actual reheat;
no running AHU had a positive applied reheat valve during a compressor-metered
step in this panel.

`cooling_prereg.json` and `cooling_frozen_anchors.json` pin a separate SAT-only
candidate set (+0.25 K / +0.50 K), native normal-MPC cooling, same airflow
commands, no reheat, true-band thermal corners. Four warm known FIT cases
(Phoenix 05/06 and Singapore 07/08) produced zero valid arms from 4,608
byte-parity replay decisions. The tightened all-room thermal-corner check excluded
1,018 diagnostic rows; no relaxed guard, active scored trial, or training.
This rejects the **pilot as specified**, not every warmer-SAT mechanism.
See `cooling_summary.json` and `cooling_gate_aggregate.json`.

## Cost and time feasibility

`audit_recovery_labels.py` joins 6 licensed local FIT-only capture arrays to the
matched native official score traces by exact config, action sequence and
verified t+2 count alignment. 18 fully observed first openings had 66 eventual
occupied rooms initially outside band at first causal vacant schedule-soon. 65
became in-band for three consecutive measured samples before the opening, but
40 of those 65 violated comfort again during actual occupied opening time. Label
range 65–195 minutes; none right-censored at the opening-hour end. This is
observational, on the incumbent, and the score terms accumulated over the
recovery window are building totals with shared fan/plant, not marginal room
cost, utility invoices or raw kWh. We cannot claim accuracy of an estimator from
these alone. Prefer a learned probability of *remaining in band through
occupancy* with survival/censor evaluation and uncertainty, rather than a model
that only predicts time to first band. More data and a causal intervention
design are required for an incremental action cost estimator.
