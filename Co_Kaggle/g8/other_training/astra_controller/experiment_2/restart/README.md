# Experiment_2 replacement — 1,420 committed decisions

## Configuration and provenance

- Singapore 7 (`building_train_8/singapore_7`), seed 184271, 30 days/8,640 target steps.
- Astra 6.2 Ultra (`gpt-6.2-astra`), both tool suites; 283 readings, 71 continuous and four discrete commands.
- Fresh model decisions, no automatic policy, no realized reward, hidden per-room occupancy, future readings or reference controller actions exposed.
- Simulator/data/requirements verified identical to the original pinned source. Canonical code at commit `778660cd04fd604c21b75797a7a425abef0c472f`. The archived [implementation](implementation/) adds a separate public IO directory and logs tool calls; it does not change physics or scoring. Its original deadline is intentionally expired; the archival code is not a new running experiment.
- 16 regression tests passed (9 environment, 7 suite2); disconnected wrapper checks covered all public tool operations and rejection of stale/duplicate requests.
- Stopped due to the model usage limit on Friday 04:20 simulated time, 1,420/8,640 = 16.44%; runner timed out without fallback. Median response latency 2.60 s, wall duration 4,828.45 s including startup and final timeout.
- All 1,420 committed command/trace pairs were validated and archived in private durable storage. The final archive was downloaded and all ZIP CRC and manifest SHA-256 checks passed. Exact simulator restore/replay for this replacement checkpoint has **not** yet been executed.

## Matched partial results

Same step and scored-timestamp prefix confirmed against archived Experiment_1 and V76 loss CSV (the reference CSV does not retain per-room occupancy masks or reference peak excursion). Lower is better.

| Weighted mean loss | Replacement | Experiment_1 | V76 |
|---|---:|---:|---:|
| Total | 0.006657494 | 0.006933779 | 0.006496270 |
| Energy-cost component | 0.005321402 | 0.005604986 | 0.005075341 |
| Carbon component | 0.001255825 | 0.001320631 | 0.001200413 |
| Discomfort component | 0.000080267 | 0.000008162 | 0.000220517 |

Total loss was 3.98% below Experiment_1, 2.48% above V76. Relative to V76: energy cost +4.85%, carbon +4.62%, discomfort −63.60%. Relative to Experiment_1: energy cost −5.06%, carbon −4.91%, but discomfort was higher (especially Monday opening). The cumulative total includes the poor Monday opening.

On Tuesday opening the model reused previously observed room airflow allocation with colder supply; zero scored discomfort over the occupied day. Wednesday and Thursday opening losses were respectively 24.1% and 18.8% below V76. Across all four completed prep + first-30-minute windows, replacement saved 0.056360 summed weighted loss vs V76; outside those windows it added 0.285298, net +0.228938. Ordinary occupied cooling efficiency remains a priority. The days differ in weather and start state; this is not proof of causal learning.

## Tool utilization

1,420 successful named compiles and submits, 1,516 current queries, 2 inspect calls, 7 successful compare calls, 2 rejected compare calls. No invalid or fallback action applied. Every successful compare was by step 356; no fresh compare at the three subsequent improved openings. Named command compilation and observational adaptation are documented; the improvement cannot be attributed specifically to the adaptive forecast without an ablation.

## Files

- [Command schema](action_schema.json): static native action ordering, bounds and response format.
- [Committed commands and comments](commands.jsonl.gz): exact applied native + normalized action vectors, brief actor comments and latency. Decompress with `gzip -dc commands.jsonl.gz`. No raw sensor vectors.
- [Step loss comparison](step_losses.csv.gz): exact matched timestamps and weighted score components for all three trajectories.
- [Tool invocation index](tool_invocations.jsonl.gz): operation, step, status and elapsed time, excluding raw inputs/outputs and instance identifiers.
- [Aggregate/daily/phase comparison](comparison.json), [run receipt](run_receipt.json).
- [Archived implementation](implementation/): exact isolated runner, wrapper and model instructions. To reproduce, use the canonical environment and tool sets plus the archived wrapper; a fresh authorized runner/actor cutoff and public IO directory are required.

Private evaluator traces, hidden occupancy labels, raw readings, live request IDs, private archive and credentials remain outside GitHub. No new Kaggle submission, V76 change or full-scenario claim.
