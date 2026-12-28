# Astra controller research (G8)

The four components are deliberately separate:

| Directory | Role |
|---|---|
| [environment/](environment/README.md) | Original simulator-facing runner, contract/gateway, physical/scoring validation, regression tests and public example receipts. |
| [tool_suit_1/](tool_suit_1/README.md) | Original model-facing instructions, loss formula, causal-history query and strict command publisher. Thin CLI entrypoints delegate to shared canonical implementations in environment. |
| [tool_suit_2/](tool_suit_2/README.md) | New optional public-only advisory tools: physical AHU energy/cost/carbon estimator, named-command compiler, online adaptive flow and room-temperature forecasts, opening-rebound prior and candidate comparison. No automatic decision or submission. |
| [experiment_1/](experiment_1/README.md) | Original Astra 6.2 Ultra direct control experiment vs V76: one Singapore 7 scenario, five consecutive pilot segments, 4,109 committed actions. All existing pilot data preserved byte-for-byte. |

The simulator advances one five-minute step per valid building-wide command. The controller sees only public contract/readings and past applied commands/comments. Actual loss, hidden room occupancy, V76 outputs and future readings are not accessible to live Astra.

Experiment 1 used tool_suit_1 only. Tool_suit_2 was developed later from descriptive comparisons and public-observation replay; no new simulator run or score improvement is claimed. Its predictions and uncertainty are not a formal safety guarantee, and AHU-only electricity estimates cannot account for unidentified boiler/pump/tank costs. Use the README in each directory to reproduce its appropriate validation, and separate any future live experiment from the archived baseline.
