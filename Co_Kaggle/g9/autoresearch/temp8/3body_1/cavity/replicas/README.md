# Four-corner divide and concur: useful cold calibration, no S13 improvement

**No score offer.** A compact C++ prototype searches with multiple deformed copies of each tile. The copies are bookkeeping; a packing always consists of full rigid unit squares. Reflection recovered sub-grid n11/n18 layouts from independent random seeds more often than plain alternating projections, but the improvement was sparse and did not transfer to our n38 recovery threshold. We stopped before a real n271 search.

| Cold fixed-work race | Alternating projections | Relaxed double reflection | General difference map |
|---|---:|---:|---:|
| n11, ≤3.92; 44 shared starts | 0/44; best 3.938044 | **3/44; 3.908482** | 0/44; 3.920571 |
| n18, ≤4.90; 80 shared starts | 0/80; 4.990953 | **3/80; 4.873015** | 1/80; 4.898065 |
| n38, ≤6.80; 40 shared starts | not tested | **constant 0/40; 6.802265** | not tested; linear wall ramp also 0/40 (6.836931) |

These are recovery gates, not record widths. Owned S13 is 3.8770835900 at n11, 4.8228756555 at n18 and 6.7071067812 at n38. All seven n11/n18 race successes already had maximum true pair and wall violation <4×10⁻⁹ before the common hardening step; three-route v20 evaluation is still required. Longer trajectories did **not** consistently improve results: on 16 separate starts per method n11 had 1 reflected recovery (best 3.905473), n18 had zero in either arm, and plain projections' best n18 was *better*. Rates are descriptive, not an assurance of a general method advantage.

## What changes compared with a direct coordinate search?

* **Divide.** Each unordered pair has its own two sets of four corners. If their convex hulls overlap, find a separating line minimizing the summed squared distances used to push offending corners into opposite closed half-planes. For a fixed divided set of offending vertices on both sides, the intercept is their mean projection and a minimizing normal is the minor covariance eigenvector. The implementation enumerates active sets, checks self-consistency, tests a candidate from support directions, and handles a degenerate covariance separately. A wall copy of each tile independently clips vertex coordinates. Convex hulls of deformed copies are only a search device; they need not be squares or preserve polygon ordering.
* **Concur.** Take the weighted mean of corresponding corners across pair/wall copies, then the least-squares rigid unit square by 2-D orthogonal Procrustes (translation plus rotation, no scaling or reflection of the tile). Nearby pairs carry more weight. Above n32, add pairs within 2.10 widths of the current rigid centers at every 32nd step and never drop registered pairs. This active set is a speed heuristic, not a completeness or validity claim. Irrespective of registration, every physical center pair is independently screened via distance and four true SAT axes at least every 16th step and on the final step.
* **Three distinct recurrences.** Plain projection: sync copies to C(D(z)). Relaxed double reflection: z ← z + 0.65 [C(2D(z)−z)−D(z)]. General difference map (β=0.5): z ← z + β [C((1+1/β)D(z)−z/β)−D((1−1/β)C(z)+z/β)]. C is the rigid consensus and D divides all registered pair/wall replicas. The last recurrence takes two divide calls per iteration; the race gives it half as many iterations. The race fixes maximum divide calls; successful runs may stop early.
* **Validate a physical endpoint.** Start from the best observed **rigid** shadow under all-pair and wall loss in the final-size square. One identical fixed-bearings LP adjusts centers/box with 1.5×10⁻⁷ clearance. A valid refit can widen the box considerably, so a valid CSV alone is not a gate success. Score the actual saved original bytes and the pandas round-trip/default serializations through the pinned v20; use the least favorable verified width. The optimizer never reads S13 (or any outside poses). Only the final comparison loads the incumbent.

This is an adaptation of [Gravel and Elser, Divide and Concur (2008)](https://arxiv.org/abs/0801.0222) and the hard-particle packing product-space formulation of [Kallus, Elser and Gravel (2010)](https://arxiv.org/abs/1003.3301) to a finite square container. No external packing coordinates are used.

## Calibration and stop

On 52 pair fixtures including overlapping, crossed-label, and disjoint quadrilaterals, the squared projector cost agreed within 1.0×10⁻¹⁵ with an independent angular search/bisection/minimization. Lowest attained separation was −3.34×10⁻¹⁶. Forty rigid single-tile comparisons differed by <1.6×10⁻¹¹. These are numerical validation checks, not a formal floating-point certificate.

The n38 paired test was specified in `n38-freeze.json` before running it: 40 identical legal-or-overlapping cold poses constructed from random numbers, no n37/n38 coordinates; 5,600 complete divide sweeps each at β=.65; no early stopping. The variable wall shrinks from 7.45 to 6.80 over the first 40% then holds; the direct arm stays at 6.80. Replica state carries through the excursion. Actual consensus candidates in both arms are ranked against **6.80 at every step**, never against the relaxed box. The fixed-wall arm produced 40/40 legal refits, the ramp 39/40. Median *legal* widths were 7.001490 and 7.000838; the ramp won 22/40 pairs treating its one invalid refit as a loss. The best stayed 0.095158 (fixed) or 0.129825 (ramp) wider than S13. Roughly 0.53/0.54 seconds per start including the verifier in one two-worker run; timing varies. A separate 304-step synthetic n271 timing test did not use real poses or give a near-record candidate.

## Reproduce

From the G9 scratch/export checkout with the pinned v20 environment and a C++17 compiler:

```sh
d=research_astra_solver/replicas
sh "$d/run.sh" s13.csv "$d/replay" local_replay
# Fast independent check of already saved finalist bytes and paired manifests:
PYTHONPATH=local_replay:seam:research_astra_solver:research_astra_solver/compact \
  python "$d/check.py" s13.csv "$d"
```

Files: `tile.cpp`, `kernel.py`, `projection.py`, `cold.py`, `holdout.py`, `race.py`, `timing.py`, `pressure.py`, `check.py`, `run.sh`, `n38-freeze.json`; `projector.json`, `scale_synthetic.json`, `cold_{0,1}.jsonl`, `cold_summary_{0,1}.json`, `holdout_{0,1}.json`, `race_{0,1,2}.json`, `pressure_{0,1}.json`, `pressurebest_{0,1}_trace.json`, `checks.json`; 18 `*best_*.csv` finalists. Recompile rather than ship `tile.so`. JSON containing runtimes will not byte-match a replay. `checks.json` contains all 18 finalized CSV hashes and all three parser results against the owned comparison. No submission or remote action.

The bulky initial cold/holdout per-run traces are generated by the wrapper; best endpoint CSVs, paired race traces and diagnostic pressure traces are stored. The static check verifies all saved best exact geometries plus matched race/pressure statistics without rerunning the optimization.
