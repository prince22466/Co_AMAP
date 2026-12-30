[Novartis - Breast Cancer Progression Prediction](https://www.kaggle.com/competitions/novartis-breastcancer/overview)

Overview
Your challenge is to predict whether and when breast cancer that has spread will get worse, and find what drives it, using data from just the first 99 days of treatment.

Finding the right therapeutic approach is often trial and error. If care teams could tell early that one approach is failing, this could potentially support earlier treatment decisions.


Description
When breast cancer spreads, care teams often can't tell for months whether a treatment is working. Progression-free survival (PFS) tracks how long a patient lives before the disease gets worse. It’s one of the main ways to evaluate new therapies.

Today, PFS is estimated with statistical models built on established clinical and biomarker factors. These traditional methods may be time-consuming and miss nuances in patient responses. Newer approaches have the potential to uncover more complex patterns and interactions within the data.

In this competition, your task is to predict PFS early, using a patient's history plus their first 99 days of treatment, including the first follow-up visit. That's when the answer matters most, and when there's the least to go on. Bring any method, from classic survival analysis to modern machine learning.

You'll train your model on rarely shared real-world data from routine care, then test how well it generalizes across both real-world patients and tightly controlled clinical trials. The two sources differ sharply in completeness and structure, so a strong solution must bridge that gap. The dataset spans medical history, demographics, prior therapies, adverse events, and patient-reported outcomes.

Accuracy is only part of the goal. You also want to learn which predictors matter most. New early stage indicators of progression could inform how future trials are designed and how real-world evidence is used to treat breast cancer.

Can a patient's first few months of treatment reveal what comes next? Help them find out.

Evaluation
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
Timeline
December 17, 2026 - Start Date.
March 11, 2027 - Entry Deadline. You must accept the competition rules before this date in order to compete.
March 11, 2027 - Team Merger Deadline. This is the last day participants may join or merge teams.
March 18, 2027 - Final Submission Deadline.
All deadlines are at 11:59 PM UTC on the corresponding day unless otherwise noted. The competition organizers reserve the right to update the contest timeline if they deem it necessary.