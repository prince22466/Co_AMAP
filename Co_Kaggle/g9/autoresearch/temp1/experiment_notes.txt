Submission 8 research
=====================

The acceptance target is a Kaggle metric score strictly below 22.05. All runs
and intermediate coordinates are stored here. Submission 7 is the starting
point. Its recorded Kaggle score is 22.0787277053 and the geometric replay is
22.078727705344. The starting gap is 0.028727705344.

Evaluator
---------

The published Kaggle metric notebook was retrieved from
https://www.kaggle.com/api/v1/kernels/pull/metric/squares-in-squares.
The response metadata identifies version 20. The unchanged notebook is
official_v20.ipynb. Its SHA-256 is
62a7f4f2d525a07643bfbee5dea1413e5829172b624046086824140e4b398703.
Kaggle publishes the notebook under Apache 2.0 at
https://www.kaggle.com/code/metric/squares-in-squares.

score_official.py uses score() from the pinned notebook. It preserves x, y,
and angle as strings when reading the CSV. The supplied solution frame contains
IDs for puzzle sizes 1 through 1000, which is the only information score() reads
from it. official_smoke.txt records tests for exact dyadic contact, rotated
near-contact, true overlap, an invalid literal, a duplicate ID and a partial
puzzle. The rotated gap was accepted and the rotated overlap was rejected.

Completed search results
------------------------

baseline_scores.txt and baseline_sides.csv contain the replays of submissions
1 through 7. Their rounding-level agreement with the Kaggle scores supports
using the geometric replay as a filter before official evaluation.

polish_trials.csv includes the positions-only linear program and sequential
linearizations with free angles. The full 559-size sweep saved about
0.000000074. The first run finished writing both outputs before its summary
failed to serialize a NumPy integer. The summary converts it to a Python
integer now.

crop_lift_log.txt records the exterior crop and border extension search.
The only two meaningful gains were copies of newer public layouts at sizes
694 and 926. They came from prvsiyan's A Square Deal dataset. The changes
were confirmed by the geometric replay of the unmodified public layout rows.
Source files and their per-size credits are in public/.
https://www.kaggle.com/datasets/prvsiyan/squares-verified-best-of-1105

pressure_trials.csv records 115 candidate sizes tested by tile insertion,
deletion and random starts under overlap pressure. No gains cleared the
existing layout bound. The numerical gradient was compared with central
differences before the run, with a maximum error near 1.01e-10.

graft_small_log.txt records 463,375 layout-pair grafts across sizes 30 to
380. No graft shortened the enclosing square.

orient_log.txt records a convex-hull search over global packing rotation.
The current geometries and the older layouts checked did not improve.

basin_trials.csv records 25 small-puzzle searches using local rotation,
stripe displacement, tile relocation and random grid vacancies. Each size
received 185 starts or basin moves. No gains cleared the existing bound.

gadget_low_log.txt records 741,210 rectangular-window searches, which found
no score improvements. The method used closed-interval sweep events and a
segment tree to count how many complete squares a rectangular window holds.

The public leaderboard records and public-coordinate explorer come from
Nevska's published datasets. The leaderboard data reports side lengths and
teams. A record length alone provides no placement coordinates.
https://www.kaggle.com/datasets/nevska/squares-in-squares-per-puzzle-records-history
https://www.kaggle.com/datasets/nevska/squares-in-squares-explorer-files

Verified candidate and remaining gap
------------------------------------

The full official v20 run on benchmark_merge.csv returned 22.078721791898563.
All 559 included puzzles were accepted and the other 441 received the required
grid fallback. Replacing two puzzles with certified local LP improvements
produced best_candidate.csv with a score of 22.078721717938997. The delta run
confirmed the two replacement layouts at n=261 and n=637. The other coordinates
match the previously certified CSV exactly. The candidate reduced the recorded
submission 7 score by 0.000005987361 and remains about 0.02872172 above the target.

frontier_targets.csv compares the baseline against the public coordinate archive
and the latest records in the v70 snapshot. Taking the best lengths across
all sources would sum to about 22.02802422. This calculation is based on
reported bounds for 355 sizes with a combined gap near 0.05070. The 25 largest
gaps contribute only about 0.01106. The gap is distributed across many sizes,
with the largest concentration at n=901 through n=1000. Published record
lengths are included in the comparison to prioritize search candidates.

The interior-strip search checked 40 smaller puzzles with donors from larger
bands. It did not find a shorter packing. The rectangular relaxation pass
checked 26 cropped components and did not improve the aggregate. Contact
reassignment with mixed-integer translation constraints checked 14 sizes with
large leaderboard gaps and recorded no improvements.

The GPU experiments use the local Intel Iris Graphics 540 OpenCL device.
opencl_pressure.cl computes a soft overlap gradient on many layouts in parallel.
The host ranks the results in double precision, then refines promising poses
with the CPU contact solver. Float32 GPU poses are search inputs. Certification
uses the original decimal CSV and the official v20 metric.

The cavity insertion pass tried 556 insertions. The row-refill pass tried
52 sizes, keeping their tilted squares and rebuilding the upright rows.
The targeted soft graft pass checked 35 sizes, and the angle-family pass
checked 24. These searches produced no improvements.

The GPU search completed 10,276 relaxation chains across 351 distinct
puzzle sizes. None produced a shorter certified layout. After the search,
opencl_benchmark.py ran the same OpenCL kernel on the Intel Iris Graphics 540
and on the local Intel Core i7-6560U CPU. Each timed run used identical input
poses, 24 chains and 960 steps per chain. Median elapsed time across three
trials for n=367 was 0.398 seconds on the CPU and 0.142 seconds on the GPU
(2.81x). For n=738 it was 0.799 seconds on the CPU and 0.419 seconds on the GPU
(1.91x). The timings include preparation and transfer for the relaxation
batch. The CPU refinement and official scoring run separately. On the deeper
frontier pass, CPU refinement alone took a median of 19.54 seconds per size.
Individual timings and device names are in opencl_benchmark.json.

The verified score before the December 7 coordinate refresh was
22.078721717938997. The earlier CSV and scoring records are retained here.

December 7 public coordinate refresh
------------------------------------

The December 7 replay wrote refresh_candidate.csv, now retained as a
single copy at submissions/submission_8.csv. Its official v20 score is
22.078721631020564 and its SHA-256 is
c1a881dd7271998be3c4121250e167f545fe86f17809cc8daa65918bdacb1eb1.
It carries forward the certified n=637 improvement. The n=926 replacement
comes from the Hopper Records union dataset. Eight additional replacements
(209, 229, 234, 240, 261, 271, 273, 308) come from Evan Daniel's published
rational certificates at repository revision e4fa0bc3. Each download matched
the SHA-256 in issue 1135. The conversion script used rational center
coordinates, nearest floating-point angles and a 2e-12 center dilation
before submitting the decimal rows to the pinned official evaluator.
The public browser drawing atlas was used to identify leads. The converter
used the original rational witnesses for the eight selected placements.

https://www.kaggle.com/datasets/goodpjw2008/squares-in-squares-union-register-packings
https://github.com/jlevy/squares/issues/1135
https://evand.github.io/square-packing/frontier.html

The v20 delta proof replayed eleven offers against benchmark_merge.csv.
The n=261 offer from the previous candidate was accepted and then superseded
by the exact witness, leaving ten changed groups. The other accepted groups
are identical to the full v20 baseline. The score gain since best_candidate.csv
is 0.000000086918433, and the remaining gap to 22.05 is 0.028721631020564.
refresh_candidate.json and refresh_candidate_deltas.csv record the result.

The current A Square Deal download offered no usable improvement over the
Hopper update. Its identical earlier copy is public/square_deal_submission.csv.
The ten named completed and illustrative placements in the
Growing Packings code-and-data supplement likewise had no shorter side than
the refreshed candidate. growing_audit.csv contains the per-layout checks.

https://www.kaggle.com/datasets/prvsiyan/squares-verified-best-of-1105
https://www.kaggle.com/datasets/rosswade/growing-packings-code-and-data

December 7 local searches and GPU timing
----------------------------------------

neighbor_morph_trials.csv tested 696 starts across 24 high-gap groups.
It matched squares in neighboring sizes using minimum-cost assignment and
transferred the coordinates and angles globally or within a spatial patch.
No output shortened its reference group.

contact_release_trials.csv tested 956 starts across 24 groups.
The translation LP's active contact weights guided local shear and rotation
perturbations. A second pass recorded in contact_release_deep_trials.csv
tested 1,440 starts across six sizes at a shallower compression target.
Neither run found a shorter layout after CPU refinement.

rotated_crop.log records 4,185,706 combinations of donor geometry,
global rotation and target group. The search found no shorter candidate.
The smoke check recovered the known five-tile layout from a donor with
one extra distant tile. local_patch_trials.csv records 378 small
neighborhood refills using a binary non-overlap model across 21 sizes.
The smoke check filled a missing tile in a 5 by 5 grid. No targeted
packing got shorter.

contact_release_benchmark.json compares CPU and GPU screening of identical
40-seed batches. Screening medians in seconds were 3.908 on CPU and
0.816 on GPU for n=367, and 6.188 on CPU and 2.801 on GPU for n=738.
That is 4.79x and 2.21x for screening under the load during that run.
Seed setup and the final double-precision refinement ran on CPU in both
cases. Adding setup, the screening median and one CPU refinement gives
approximate whole-search speedups of 1.40x and 1.19x. The separate diagonal
search shared the CPU during the timing. Neither device route found a
shorter packing in those batches.

The local-buffer experiment in opencl_buffer_benchmark.json compared
copying a pose each iteration with swapping its buffer pointers. Outputs
matched bit for bit at n=367, 738 and 962, with screening time ratios of
1.03x, 1.04x and 0.98x. The search kernel still uses the original update.

paired_rectangles.log records a shared inventory of 3,122,866 rectangular
crop sizes, reduced to 116,713 orientations by dominance. Candidates used
up to two rectangular crops plus upright grid fill. The positive control
reproduced a 65-tile packing below side 9 from a five-tile corner crop.
The scan through n=1000 found no improvement over the verified candidate.
