# Temp 8 real-count campaign

Best exact local baseline: **22.077132078057012**. Release target: Kaggle
**strictly below 22.04**. This document contains no candidate coordinates.

| Priority | Real size | Grid side | Portfolio milestone |
|---|---:|---:|---:|
| 1, active | 318 | 18 | ≤17.992 (stretch ≤17.9844) |
| 2 | 190 | 14 | ≤13.992 |
| 3 | 115 | 11 | ≤10.992 |
| 4 | 58 | 8 | ≤7.980 |
| 5 | 92 | 10 | ≤9.980 |

Pick one real count at a time; don't interpret this backlog as five new jobs.
The first three leverage the frame-transfer families at three grid sizes.
The last two are backups selected from a smaller, distinct-shell pool
of counts ≤100 with a necessary tilted-tile bound ≤14 at the chosen width.
That bound is not a prediction of difficulty. No width above is known to
be achievable. The first useful checkpoint for n318 is any legal 318
below 18, then the stronger milestones. n309–324 are all grid fallbacks
in S13; n308 is 17.995554 and n307 is 17.979231 (11 tiles short of 318).

The projection uses pinned v20, and uses the best candidate once per
scoring count even when multiple families overlap. If the first three
milestones and all their useful frames work, the modeled score is
**22.0377249076**, or **22.0384876777** after the worst single scoring
count falls back to grid. If n318 does not work, the other four widths
would model **22.0341172335** (**22.0367898460** after one worst grid
fallback). A hypothetical n318 at 17.9844 alone models **22.0389342844**,
or **22.0398231769** after the worst single grid fallback. These are
conditional estimates, not measured scores, forecasts of success, or
Kaggle submissions. The grid fallback is distinguished from restoring
S13's original non-grid geometry.

Reproduce from `Co_Kaggle/g9`, with the exact S13 file:
```sh
D=autoresearch.temp8.dotty_1.n318_campaign
F=autoresearch/temp8/dotty_1
python -m autoresearch.common.score_official submissions/submission_13.csv --output-dir s13_replay
python -m "$D.projection" submissions/submission_13.csv s13_replay/submission_details.csv
python -m "$D.shortlist" submissions/submission_13.csv s13_replay/submission_details.csv "$F/frontier_numeric.json"
```

All real candidates and each transfer must still pass pinned v20 from
saved strings and parser round-trips. Do not edit the baseline or
upload without Prince's authorization.
