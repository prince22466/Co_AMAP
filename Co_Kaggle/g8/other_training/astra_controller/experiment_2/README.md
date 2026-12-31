# Experiment 2 — live Astra with tool_suit_1 and tool_suit_2

Two independent attempts started from the same Singapore 7 training scenario (seed 184271, 8,640 five-minute actions). Both used Astra 6.2 Ultra (`gpt-6.2-astra`) and public causal readings/history. The tool suites are advisory; the model chose every committed action and never received realized loss, hidden room occupancy, or the comparator's actions.

- [Interrupted attempt](interrupted_summary.json): 899 actor-verified committed steps; only 721 had an independently matched score before the VM reset. Raw records were lost. Do not join that trajectory to the replacement or extrapolate a score to 899.
- [Replacement attempt](restart/README.md): 1,420 committed steps, with complete private checkpoints and verified matched scores. It starts again at step zero; it is **not** a continuation of the interrupted attempt.

Experiment_1 and the optimized V76 reference are unchanged. The results are partial same-scenario comparisons, not a held-out evaluation or competition score.
