# New short-horizon training panel

This dataset is separate from the earlier cooling-only long-opening data. See [the prospectively fixed manifest](../collector/panel.tsv) and [collector instructions](../collector/README.md). Eight prespecified cases were executed, including two without activation. All labels use the native simulator reward at the actual 5-minute steps; **nothing here is a 4-hour, next-opening, or full-episode label**.

| Case | Building / weather strip | Split/cohort | Real 50-min pairs | Regime |
|---|---|---|---:|---|
| rh1 | 1/fairbanks_1 | train | 4 | heating |
| rc2 | 2/phoenix_6 | train | 4 | cooling |
| rm4 | 4/atlanta_5 | train | 0 | no mixed decisions |
| rs1 | 1/atlanta_2 | train | 3 | cooling |
| rk2 | 2/denver_8 | known layout, unseen city | 4 | heating |
| ru5 | 5/fairbanks_5 | unseen layout, known city | 4 | heating |
| ru7 | 7/singapore_6 | unseen layout and city | 4 | cooling |
| rm8 | 8/denver_6 | unseen layout and city | 0 | no mixed decisions |

**23 pairs, 11 train and 12 held out** (12 heat and 11 cool). Each compares the initial native V68 command with one different, finite existing candidate then follows V68, including learned physics updates, for the remaining nine steps. The no-change fork exactly matched the incumbent parent for every one of the 230 intervention-window ticks, and every parent action matched pristine V68 across 848 ticks. Exogenous occupancy hashes and timestamps matched the actual alternative branches. No original decision features, clock, meter or branch totals were synthesized.

The same-trajectory heating case rh1 did encounter five mixed-load score decisions, but its heat-only filter was declared before collection and those were not sampled. The two explicitly mixed-focused cases had no mixed decisions in their probe windows; zero-row receipts remain in the dataset provenance. A [separate mixed-only addendum](mixed_addendum/) was declared from activation observations, not loss outcomes, and is reported independently; it does not replace these results.

Candidate families include P10 reference, coasting, SAT, synchronized heating, pulse cooling, demand matching and edge trim. The 45-feature raw dictionary contains native decision-time estimates including continuous thermal margins, gain, memory, prediction error, clock, current controller occupancy inference and context, tariff/carbon proxy weights, commanded candidate aggregates and original robust scalar decomposition. The 7-entry legacy-compatible vector has cooling demand clipped nonnegative for pure heating. Layout, weather strip, date, case, and split are metadata only. The original score's terminal is signed and operating/terminal decomposition uses the same worst-total scenario corner. Actual component labels are in competition weighted units, not the native proxy units.

[Capture summary](capture_summary.json), [all case receipts](receipts/) and [installed simulator environment](environment.json) provide independent row/count/normalization and runtime checks. Normalize actual challenger-minus-incumbent component sums by the actual total incumbent loss over the same 10 ticks. Receipt columns store absolute/delta weighted energy cost, weighted carbon, weighted discomfort, electric kWh, gas kWh, cold and hot occupied room-steps in that fixed order.

Hindsight opportunity diagnostic: **2/11** training samples show material joint benefit (at least 0.1% lower total loss, lower both weighted energy cost and carbon, no increased weighted discomfort). On the 12 held-out samples, 3 show joint benefit but none material by that threshold. Six held-out alternatives lower total loss, which is not the same as the joint condition. These overlapping, single-action windows are not additive policy savings. Neither the sampled opportunities nor a model fitting them constitutes validation of a controller.
