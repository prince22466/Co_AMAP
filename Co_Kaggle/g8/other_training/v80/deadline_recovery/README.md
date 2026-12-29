# Deadline-aware opening recovery: matched physical experiment

## Scope and reproducibility
Singapore 7 (building_train_8/singapore_7), seed 184271, 4109 scored intervals (2023-10-15 06:05 through 2023-10-29 12:25), same initial state as V78 and enabled minimum-service. Tested notebook SHA256 e001a3b3bd1ed6790968dd8894edc9416671a37f0231a6047ce6877ef1d47fd3, exact prior shadow notebook with only V80_MORNING_ENABLED=True. No actual score or hidden occupancy supplied as input. No merge or PR update.

First physical process disconnected at 1414 completed trace records. Resume reproduced every command, observation, reward and physical diagnostic exactly; stopped within original budget at 1796. On separate approved 12-minute continuation, all 1796 previous steps reproduced exactly, then completed 4109. Final runtime 557.88 sec inclusive of replay; no fallback or exception. Final receipt continued/summary.json; candidate counters continued/candidate_diagnostics.json. 12 deadline defer, 17 uniform recovery selections; 735 legal and 1 margin minimum-service selections. First divergence step286; initial 286 matched exact commands/obs/rewards/diagnostics; 2518 exact command vectors vs V78 and vs minservice.

## Matched full results
| controller | mean loss | energy | carbon | discomfort | max occupied excursion K | AHU electricity kWh |
|---|---:|---:|---:|---:|---:|---:|
| V78 | 0.005519148494 | 0.004345208705 | 0.001030217582 | 0.000143722203 | .491912842 | 2379.968846 |
| minservice | 0.005518357500 | 0.004344349511 | 0.001030025322 | 0.000143982666 | .491912842 | 2379.764677 |
| deadline | 0.005511389140 | 0.004340973898 | 0.001029346034 | 0.000141069207 | .563659668 | 2377.657898 |

Loss -0.14059% vs V78, -0.12628% vs minimum-service. Actual AHU electricity -2.31095 and -2.10678 kWh respectively. Overall discomfort -1.846% vs V78 and -2.023% vs minservice but worse peak excursion.

## Phase ledger (new minus minimum-service)
Before 06:00: -10.13456 kWh (60.30924 -> 50.17469).
06:00-06:30: +5.53813 kWh (146.60588 -> 152.14400).
Combined 05:00-06:30: -4.59643 kWh (206.91512 -> 202.31869); weighted total phase loss -2.194%; discomfort sum -0.01434426.
Main occupied 06:30-16:00: +6.04655 kWh; late 16:00-19:00: -3.55690 kWh. Net -2.10678 kWh. The phase differences reflect distinct closed-loop trajectories, not a causal isolation of later changes.

Opening loss vs V78 -1.25181%; morning electricity -1.47117 kWh. Oct23 opening 42.6416 -> 40.0001 kWh vs minservice, loss .416161 -> .394095. First Monday opening 22.6060 -> 22.1538 kWh but discomfort .071007 -> .078562; worst opening excursion .56366 K. First cold-start defer is a diagnosed safety concern; not an accepted production policy. Retain prior method unless evidence arrives or further validation qualifies an adaptive guard. Need separate building/weather holdouts and full 8640-step scoring before claims beyond Singapore 7.

Comparison script compare_continued.py verifies exact timestamp and occupancy alignment, initial observations, exact prior prefix, reward-component agreement, notebook hash and no fallback. Aggregate comparison.json and comparison_continued.log. Private detailed traces remain evaluator-only. 

## Source and deterministic rebuild

From the V80 research directory, first build original V80 using `build_v80.py` from V78 (see parent README). Then:

```bash
python deadline_recovery/build_deadline.py --base V80-base.ipynb --output "submission-nb - Version 80.ipynb"
python deadline_recovery/test_minservice.py
python deadline_recovery/test_primary.py
```

The patch is pinned to the original V80 SHA-256 and checks the final exact physically tested notebook SHA-256. `minservice.py` and `morning_primary_helpers.py` contain the supporting implementation. The published submission notebook is standalone and both minimum-service and deadline recovery are enabled by default for research; passive OFF extension stays disabled. Tests verify modeled minimum service, dry-cooling context, legal projection, insufficient capacity rejection and synthetic deadline-cost qualification. No new physical run was conducted for this publishing step.

`physical_comparison.json` contains only aggregate scored results and candidate counters; `shadow_summary.json` contains aggregate proxy and public forecast error statistics. Detailed evaluator traces, hidden occupancy and private raw sensor data are not included. The 2313-step suffix after the first 1796 steps is a practical tie with V78 (~0.00496641 vs ~0.00496651), not independent validation. A cold-start defer guard and midday rebound investigation are recommended before promotion to a production replacement.
