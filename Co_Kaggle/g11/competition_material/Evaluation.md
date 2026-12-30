## Evaluation

Submissions are evaluated using Domain-Stratified Harrell's Concordance Index (C-index) across the two clinical study settings in the test set:

$$C_{\text{strat}} = \frac{C_1 + C_2}{2}$$

Within each `STUDYTYPE` stratum, concordance is computed identically to `lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)`. Higher predicted values in `prediction` represent higher risk of disease progression (shorter expected `PROGRESSDAY`). Higher scores are better, up to 1.0.

Let $t_i = \text{PROGRESSDAY}_i$, $e_i = \text{PROGRESS}_i$, and $r_i = \text{prediction}_i$ for subjects $i$ in the same study stratum:

A pair $(i, j)$ is permissible if $t_i < t_j$ with $e_i = 1$, or if $t_i = t_j$ with $e_i = 1$ and $e_j = 0$. Equal-time event pairs ($t_i = t_j$ and $e_i = e_j = 1$) are excluded.
Each permissible pair contributes 1.0 if $r_i > r_j$, 0.5 if $r_i = r_j$, and 0.0 if $r_i < r_j$.
The stratum C-index $C_s$ equals the sum of pair contributions divided by the total number of permissible pairs in that stratum.
Computing Harrell's C-index separately inside each STUDYTYPE makes the competition score invariant to arbitrary additive or monotone shifts applied across study types while weighing clinical trial and observational ranking performance equally. Both the Public Leaderboard (35% of test subjects) and Private Leaderboard (65% of test subjects) contain stratified subsets of both STUDYTYPE = 1 and STUDYTYPE = 2.

Submission Format
Submit a UTF-8 CSV file with exactly two columns, USUBJID and prediction, containing one row for every patient in test.csv:

USUBJID,prediction
001234abcd567890,0.0
00abcd1234ef5678,0.0
USUBJID values must match test.csv with no missing or duplicate identifiers (row order is aligned automatically).
prediction must contain finite numeric values (no missing strings, booleans, NaN, or Inf).