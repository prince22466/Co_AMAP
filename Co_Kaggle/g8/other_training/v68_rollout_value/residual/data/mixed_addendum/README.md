# Independent mixed-load activation addendum

This separate 50-minute panel was predeclared **after** observing the main panel's lack of mixed samples and the presence of five mixed-score decisions in the Fairbanks heating case. The choice was based on **load activation observations, not the reward/benefit labels**. The previously frozen main panel, splits and results are unchanged. See [the distinct manifest](../../collector/mixed_addendum.tsv).

| Case | Building / weather strip | Role | Mixed-score decisions observed | Actual different first-action pairs |
|---|---|---|---:|---:|
| mt1 | 1/fairbanks_1 | train | 0 | 0 |
| mt4 | 4/fairbanks_4 | train | 0 | 0 |
| mu5 | 5/fairbanks_5 | heldout | 0 | 0 |
| mu8 | 8/fairbanks_8 | heldout | 44 | 3 |

All four cases were executed; every zero row remains recorded in [the receipts](receipts/). The 3 mixed actions in the sole activating held-out scenario passed exact native control replay for 30 overlapping-window ticks, with 500 pristine parent action checks across all cases. The native output schema has the same 45 continuous/causal features and 50-minute labels as the initial corpus. No 4-hour or opening labels were collected.

Two of the three mixed alternatives lowered both weighted energy cost and carbon without increasing weighted discomfort; the larger joint total saving is **0.0888%**, below the original 0.1% materiality threshold. This is measured single-intervention headroom, not full-policy improvement. The third alternative increased total weighted loss. In two cases initialized V68 chose P10 after its existing minimum-gain gate despite a lower alternative native proxy score.

**No mixed training support:** neither training day offered a mixed candidate. These rows are strictly a separate diagnostic challenge to the already frozen initial residual model. Do not select or refit parameters using these held-out mixed outcomes, replace nonactivating cases, or interpret three rows from one case as broad generalization.

Reproduce with the local environment and collector:

```bash
python residual/collector/run_panel.py --repo "$(git rev-parse --show-toplevel)" --manifest residual/collector/mixed_addendum.tsv --out /tmp/mixed-replay
```
