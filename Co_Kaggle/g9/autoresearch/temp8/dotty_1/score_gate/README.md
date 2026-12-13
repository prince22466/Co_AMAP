# Planning gate for shorter already-non-grid seeds

This is arithmetic on pinned S13, not a packing result or forecast. It complements the open-grid seed screens by asking what would happen if an already accepted size became shorter. Constrain each hypothetical side only by square-root-of-count area, and use the exact integer frame capacity. Report individual dependent size sets so we do not count the same downstream gain twice. The single-seed numbers are the side reductions needed to survive one worst return to S13. They do not model an official grid fallback or guarantee parser acceptance.

If five seeds all could improve by 0.005, n65/n82/n101/n122/n145 would affect respectively 13/12/11/10/9 sizes, all nested within the n65 family. The individual gains sum to 0.0188057, but improving all five by that amount would still give only the maximum for their shared destinations (0.0048781), not the sum. That is why selecting distinct integer n does not always make the expected score benefit independent. The team has reserved n82; this does not reserve a related target.

The most sensitive of these single hypothetical seeds, n65, would need a side reduction of about 0.03542 to retain the target after one destination reverts to S13. **No such layout is known to this experiment.** Small exact gains can still be worthwhile as evidence for a new solver, but neither a polishing-level change nor a stack of redundant targets is equivalent to reaching 22.04.

From `Co_Kaggle/g9`:
```sh
python -m autoresearch.temp8.dotty_1.score_gate.non_grid submissions/submission_13.csv non_grid_score_gate.json
```
