# V74 whole-day opening/recovery research

## Main result

The user requested a swarm to fuse V72's adaptive occupancy prediction with a better whole-day controller, rather than keep tweaking small actuator changes. Six independent research tracks plus integrated closed-loop experiments identify **maintaining readiness until occupants actually arrive** as the highest-value opportunity.

**Single exact [V74 pooled fused research notebook](fusion/pooled_deadline/pooled_research.ipynb)**: 23,328 actual decisions across nine known FIT buildings, all using the same file. Weighted loss vs V73 **0.00865671164 → 0.00741298561 (−14.37%)**, discomfort −79.29%, energy +0.78%, carbon +1.08%. No new >2 K or >5 K occupied excursions. Eight of nine loss improvements, 146 strict tail-metric failures, 0/9 pass full E/C/D and room-tail acceptance. Six generated variable-arrival cases improve −16.42%; three stock-randomized cases only −0.61%. This crosses the weighted development target but is neither a qualified controller nor an independent Kaggle result. Do not equate loss improvement to stock simulator or real-building generalization.

## Navigation

| Research | What it establishes |
|---|---|
| [Cost and timing census](census/README.md) | 9 exact parity replays: gas 54.87% of weighted score, compressor 24.53%, fan/pump 2.99%, D 17.62%; ideal fixed-kWh tariff shift ceiling 2.93%. Most D appears immediately after opening; 97.9% of first15 D in 59 uncensored windows was in rooms already in comfort in prior 2 h. |
| [Public arrival and V72 room priority](opening_deadline/README.md) | Action deadline precedes observed public arrival by 10 min; historical point deadlines can be late. Past first15 expected-count ranks actual singleton first room top2 76.8% vs uniform 26.6% on 95 supported events. |
| [Causal room scheduling](room_planning/README.md) | Whole-day room count distribution + first-arrival CDF/recovery ETA improves four-case total loss 3.18%; energy/carbon and strict tails fail. No new severe crossing. |
| [Thermal recovery and rolling readiness](recovery/README.md) | Cross-climate-excluded rolling opening interval −14.21% loss vs V73 on nine known FIT; D−78.87%. Pooled model runs unchanged across climates. Early-heating deferral/pacing did not fix the energy increase. |
| [Plant timing and gas balance](plant/README.md) | Pure chiller retiming did not help. Cold gas in the pre-opening window mostly reaches coils; theoretical equal-net-heat/fresh-air-preserving savings negligible. |
| [Action-conditioned thermal prediction](active_thermal/README.md) | Online background residual improves typical prediction error but live cold opening fails; physical model better at matched actuator differences than learning uncontrolled response. No deployment. |
| [Longer-horizon objective](objective/README.md) | Scoring alone left earliest opening untouched or hurt loss; single-dose opener effects depend on continuation horizon; no safe learned selection support. |
| [Integrated V72 + recovery planner](fusion/README.md) | Three pinned cross-fit fusion ablations and the final one-file pooled fusion. Complete actual simulator receipts and deterministic notebook builds. |

## Next decision

A 10% average loss target is now demonstrably attainable on this development panel, predominantly by reducing opening discomfort. The stock-randomized gap and resource increases remain. Focus future work on retiming and suppressing provably unnecessary early preconditioning, calibrating action-conditioned thermal uncertainty at openings, then freezing a single candidate for fresh whole-building/climate evaluation before considering a canonical submission. Do not tune on an already-opened independent panel, claim a perfect occupancy predictor, or infer general performance from the generated occupancy regimes.
