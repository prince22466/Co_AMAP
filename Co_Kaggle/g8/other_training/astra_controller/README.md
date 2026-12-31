# Astra controller research (G8)

The environment, tool suites and experiments are deliberately separate:

| Directory | Role |
|---|---|
| [environment/](environment/README.md) | Original simulator-facing runner, contract/gateway, physical/scoring validation, regression tests and public example receipts. |
| [tool_suit_1/](tool_suit_1/README.md) | Original model-facing instructions, loss formula, causal-history query and strict command publisher. Thin CLI entrypoints delegate to shared canonical implementations in environment. |
| [tool_suit_2/](tool_suit_2/README.md) | New optional public-only advisory tools: physical AHU energy/cost/carbon estimator, named-command compiler, online adaptive flow and room-temperature forecasts, opening-rebound prior and candidate comparison. No automatic decision or submission. |
| [experiment_1/](experiment_1/README.md) | Original Astra 6.2 Ultra direct control experiment vs V76: one Singapore 7 scenario, five consecutive pilot segments, 4,109 committed actions. All existing pilot data preserved byte-for-byte. |
| [experiment_2/](experiment_2/README.md) | Two separate live attempts using both tool suites. Interrupted: 899 committed, 721 matched; replacement: 1,420 committed and matched, durably checkpointed. |

The simulator advances one five-minute step per valid building-wide command. The controller sees only public contract/readings and past applied commands/comments. Actual loss, hidden room occupancy, V76 outputs and future readings are not accessible to live Astra.

Experiment 1 used tool_suit_1 only. Tool_suit_2 was developed later from descriptive comparisons and public-observation replay; the initial development did not claim a new simulator run or score improvement. Experiment 2 records subsequent live partial results separately. Its predictions and uncertainty are not a formal safety guarantee, and AHU-only electricity estimates cannot account for unidentified boiler/pump/tank costs. Use the README in each directory to reproduce its appropriate validation, and separate any future live experiment from the archived baseline.


## Independent review (post-reorganization)

- The model-side publisher checks that the requested step equals the committed public release boundary, so it cannot recreate a missing historical command. The runner rejects reward feedback in Astra mode before it starts; public history queries whitelist public fields and tool_suit_2 rejects reward-feedback archives.
- Candidate electricity price and carbon rates advance to the next scored five-minute interval, including hour/day boundaries. Instantaneous inspect still estimates the observed state; plant energy remains unknown.
- Nine environment tests and seven tool_suit_2 tests passed. An archived 05:55 input confirmed the 06:00 tariff (0.18 USD/kWh) rather than the preceding rate. The numeric result is a forecast, not a simulator score.
- Original experiment_1 pilot files and receipts are unchanged. No new physical simulation, training or closed-loop qualification was performed. The filesystem bridge alone is not a security sandbox: give the live control agent access only to released agent_io, not evaluator logs, the comparator or future archive files.
