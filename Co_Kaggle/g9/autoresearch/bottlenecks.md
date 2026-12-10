#  bottlenecks according to pusblished_scores(competition_material\pusblished_scores.txt) and submission_11.csv

The table ranks the ten largest potential v20 score savings across the 498 sizes in the published snapshot. Savings are `(Submission 11 side - published side) / sqrt(n)`, using the grid fallback for omitted sizes. The local v20 evaluator verified the two layouts that changed from Submission 9 (`n=367` and `n=491`). Both match their published sides to the displayed precision. [Published scores](../competition_material/pusblished_scores.txt) ? [Submission 11](../submissions/submission_11.csv) ? [Submission 9 verified sides](common/records/2026-12-09/submission_9_verified_sides.csv)

| Rank | n | Submission 11 side | Published side | Side gap | Score saved if matched |
|---:|---:|---:|---:|---:|---:|
| 1 | 738 | 27.673041202482 | 27.656970073001 | 0.016071129 | 0.000591586 |
| 2 | 456 | 21.846667192844 | 21.834217586871 | 0.012449606 | 0.000583006 |
| 3 | 794 | 28.681107141181 | 28.666983266916 | 0.014123874 | 0.000501238 |
| 4 | 730 | 27.511839134057 | 27.498475949651 | 0.013363184 | 0.000494594 |
| 5 | 499 | 22.827001016389 | 22.816226263848 | 0.010774753 | 0.000482344 |
| 6 | 371 | 19.776303382599 | 19.767032594710 | 0.009270788 | 0.000481315 |
| 7 | 962 | 31.503430152601 | 31.489390421201 | 0.014039731 | 0.000452659 |
| 8 | 914 | 30.724353120421 | 30.710783972941 | 0.013569147 | 0.000448828 |
| 9 | 414 | 20.840664048104 | 20.831865428326 | 0.008798620 | 0.000432429 |
| 10 | 332 | 18.739455512057 | 18.731707317077 | 0.007748195 | 0.000425237 |

Matching all ten published sides would save **0.004893236** points and reduce the locally verified v20 score from **22.077289362** to about **22.072396126**. [Kaggle score log](../submissions/submissions.txt)

#  bottlenecks according to pusblished_scores(competition_material\pusblished_scores.txt) and submission_10.csv

The table ranks the ten sizes with the largest potential v20 score savings among the 498 sizes in the published snapshot, using the local decimal-file verification of Submission 10. The saving is `(Submission 10 side − published side) / √n`, using the grid fallback for sizes omitted from the submission. [Published scores](../competition_material/pusblished_scores.txt) · [Submission 10](../submissions/submission_10.csv) · [Local v20 verified sides](common/records/2026-12-09/submission_10_verified_sides.csv)

Kaggle reported **22.0953271960**, consistent with charging the grid fallback at `n=367`. A float64 CSV round trip reproduces the overlap and score penalty. With that fallback, the effective side for `n=367` is **20** and matching its published side would save **0.017353883** points. [Kaggle score log](../submissions/submissions.txt) · [Local reproduction](temp4/n367_roundtrip/result.json)

| Rank | n | Submission 10 side | Published side | Side gap | Score saved if matched |
|---:|---:|---:|---:|---:|---:|
| 1 | 367 | 19.681510828511 | 19.667547420661 | 0.013963408 | 0.000728884 |
| 2 | 491 | 22.676803205552 | 22.661647867371 | 0.015155338 | 0.000683951 |
| 3 | 738 | 27.673041202482 | 27.656970073001 | 0.016071129 | 0.000591586 |
| 4 | 456 | 21.846667192844 | 21.834217586871 | 0.012449606 | 0.000583006 |
| 5 | 794 | 28.681107141181 | 28.666983266916 | 0.014123874 | 0.000501238 |
| 6 | 730 | 27.511839134057 | 27.498475949651 | 0.013363184 | 0.000494594 |
| 7 | 499 | 22.827001016389 | 22.816226263848 | 0.010774753 | 0.000482344 |
| 8 | 371 | 19.776303382599 | 19.767032594710 | 0.009270788 | 0.000481315 |
| 9 | 962 | 31.503430152601 | 31.489390421201 | 0.014039731 | 0.000452659 |
| 10 | 914 | 30.724353120421 | 30.710783972941 | 0.013569147 | 0.000448828 |

Matching these ten published sides would save **0.005448405** points and bring the total v20 score to about **22.073253792**. [Submission 10 score receipt](common/records/2026-12-09/submission_10.json)

#  bottlenecks according to Submission 9
Submission 9 scored **22.078702196586846** under Kaggle v20 across all 1,000 sizes. The tables use the effective side length, including the grid fallback where applicable. [Score receipt](common/records/2026-12-09/submission_9.json)

## Top 10 by gap to the area lower bound

The rank uses the v20 score contribution `(L − √n) / √n`. The top ten contribute **1.904928** points, or **8.63%** of the overall score. [Full ranking](common/records/2026-12-09/submission_9_bottlenecks.csv)

| Rank | n | Submission 9 side | Area lower bound | Side gap | Score contribution |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 2.000000 | 1.414214 | 0.585786 | 0.414214 |
| 2 | 6 | 3.000000 | 2.449490 | 0.550510 | 0.224745 |
| 3 | 5 | 2.707107 | 2.236068 | 0.471039 | 0.210655 |
| 4 | 10 | 3.707107 | 3.162278 | 0.544829 | 0.172290 |
| 5 | 11 | 3.877084 | 3.316625 | 0.560459 | 0.168985 |
| 6 | 3 | 2.000000 | 1.732051 | 0.267949 | 0.154701 |
| 7 | 12 | 4.000000 | 3.464102 | 0.535898 | 0.154701 |
| 8 | 18 | 4.822876 | 4.242641 | 0.580235 | 0.136763 |
| 9 | 17 | 4.675530 | 4.123106 | 0.552424 | 0.133983 |
| 10 | 7 | 3.000000 | 2.645751 | 0.354249 | 0.133893 |

## Top 10 by side gap to a reported packing

The rank uses the Submission 9 side minus the reported side for the same n. The December 7, 2026 frontier snapshot records reported side lengths only. The score saving is the side gap divided by `√n`. [Frontier snapshot](common/records/2026-12-07/frontier_targets.csv) · [Full ranking](common/records/2026-12-09/submission_9_frontier_gaps.csv)

| Rank | n | Submission 9 side | Reported side | Side gap | Score saved if matched |
|---:|---:|---:|---:|---:|---:|
| 1 | 738 | 27.673041 | 27.656970 | 0.016071 | 0.000592 |
| 2 | 491 | 22.676803 | 22.661648 | 0.015155 | 0.000684 |
| 3 | 794 | 28.681107 | 28.666983 | 0.014124 | 0.000501 |
| 4 | 367 | 19.681511 | 19.667547 | 0.013963 | 0.000729 |
| 5 | 962 | 31.503430 | 31.489480 | 0.013950 | 0.000450 |
| 6 | 730 | 27.511839 | 27.498476 | 0.013363 | 0.000495 |
| 7 | 914 | 30.724353 | 30.711162 | 0.013191 | 0.000436 |
| 8 | 456 | 21.846667 | 21.834218 | 0.012450 | 0.000583 |
| 9 | 804 | 28.822075 | 28.810061 | 0.012015 | 0.000424 |
| 10 | 915 | 30.738149 | 30.726517 | 0.011632 | 0.000385 |

The ten largest potential **score savings** are at n = 367, 491, 738, 456, 794, 730, 499, 371, 962, and 914, in that order. Matching all ten reported sides would save **0.005433** points.
