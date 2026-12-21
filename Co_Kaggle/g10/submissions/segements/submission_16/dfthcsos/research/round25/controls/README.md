# Round 25 independent geometry controls

All experiments use the same originally supplied FeMoCo molecular
integrals and fixed organizer symmetry and beta shifts. The pinned initial
7-bit R33/B59/C28 archive is the last candidate in [Round 24](../../round24/followup/README.md):
E1 0.087624 Ha, E2 0.346503 Ha, raw pre-rejection cost 628.441M.
The starting verified best of 1.851791× is a different, full-verified
R19 archive. The round target remains 4.851791× or 691.621M.

## Shared chart change: measured negative

Starting with one common continuous retraction (true E2 0.245904 Ha),
compare 20 eligible encoding trees. They include the original, mass- and
one-body-ranked sibling orders, eight randomized controls, multiple
correlation/degree tree builders, and a star. Keep the same continuous
rays and weights across encodings and use the exact word evaluator on
the three survivors. The original tree wins after three equal refit
sweeps: **0.315404 Ha** versus **0.351320** and **0.367325 Ha**. It is
also cheaper at stock exact static **8,865** vs 9,261 and 9,204 T/pass.
Before the matched refits, the best alternative already started at
0.405308 vs the original's 0.333706. This rejects the tested global
recharting heuristics, not every possible shared-tree arrangement.

## Split teacher groups under the 11-bit address cap

Change R33/B59/C28 to R35/B56/C28. Retain the same spherical chart; split
the selected groups' old channel PSD blocks without changing their
teacher tensor and find new rank-one rows by local packed projection
pivots. Compare residual-guided extra orbitals against direct spectral
extra orbitals and seeded group selection at equal refit time. Best is
**0.518032 Ha**, versus seeded **0.522978** and direct spectral **0.533239
Ha**. All worse than leaving the stronger R33/B59 chart intact. The best
new shape has a fixed-span floor **0.215009 Ha** and stock static
**8,858 T/pass**. The slight static lookup change does not justify
discarding three important physical rows from every unsplit group.
No exact circuit replay is claimed for these rejected shape variants.

## Pursue missing global pair-space directions across all groups

Replace two small-weight rows in each group using bounded geodesic moves
toward rays from either a global residual eigenspace or combined
local/global searches. QR is maintained over all retained rows for
measuring the objective; final fitting and chemistry use the true
unsketched packed target. One arm reduces the global dictionary floor
**0.140537→0.135669 Ha** but worsens exact E2 **0.343789 frozen→0.372442
Ha**. The mixed arm is worse at 0.430445 Ha. This separates a
group-blind improvement in span from a useful group-structured physical
fit. Do not select solely on the span witness.

## Replay

Set R24 to the exact second rotated medium archive, S14 to the pinned
unchanged baseline, and add this folder and the Round 24 wide plus Round
18 low-rank helper directories to the normal Python imports. Use one
OpenBLAS/OMP/Rayon thread, a hydrated official FCIDUMP, and a fresh output
path. All emitted diagnostic archives are verified by hash in receipts.

```sh
python test_chart.py
python shared_chart.py "$S14" "$R24" "$OUT/charts"
python split_charts.py "$S14" "$R24" "$OUT/split"
python span_move.py "$S14" "$R24" "$OUT/span"
```

## Fit all groups or expand channel rank

A global simultaneous L-BFGS manifold fit used a spectral training
approximation to the same packed molecular target (retained rank 420,
discarded Frobenius tail 0.003262 Ha). The continuous checkpoint
reached **0.193145 Ha**, but direct b7 projection with equal refits
returned **0.288987 Ha** versus **0.344217 Ha** frozen. That rounded
result is worse than the exact-guarded medium optimizer in the
companion lane. Broad, uncoordinated nearest-grid rounding still costs
a large piece of the continuous gain. The fast objective's analytic
gradient passed a finite-difference check and only the unchanged
molecular word kernel was used for reported b7 results.

Running the grid directly in the forward pass with a straight-through
joint Adam update also did not help: none of 80 candidate updates
improved the initial training loss, and the saved endpoint collapsed
to exactly the matched frozen 0.344217 Ha result. This rejects the
specific tested unconstrained update, not discrete optimization.

Increasing per-group channels from 28 to 34 or 40 improved the
matched moved-and-refit E2 by at most **0.000097 Ha** (0.314577 control
vs 0.314481 at 40). At the held former normalization the stack cost
would rise **628.441M→678.450M** from C28 to C40; the larger shape
therefore offers no meaningful exchange in this trial. C44 exceeds
the cost cap in that held-price scenario. These are resource
censuses on the changed preparations, not measurements of a newly
calibrated normalization.

As a coordination control, five whole-group exact-loss combination
sweeps compared alternatives from the independent medium runs. No
donor group was retained and both mixed and fixed continuation ended at
**0.278830 Ha**. The pre-existing **0.099510 Ha** span floor was unchanged.

```sh
python channel_capacity.py "$S14" "$R24" "$OUT/channels"
python global_fit.py "$S14" "$R24" "$OUT/global" --steps 60
python lattice_adam.py "$S14" "$R24" "$OUT/lattice-adam"
python mix_groups.py "$S14" "$OUT/mix" "$SEQUENTIAL" "$PAIRED" "$PROFILED_CONTROL" "$CHART_ORIGINAL"
```

A smooth periodic penalty on the common physical angle lattice was also
tested in fully global optimization. Six continuation phases increased
the weight from zero to 1e-5, holding the same spectral training target
and requiring the unchanged word kernel at each b7 diagnostic. Final
exact E2 **0.324996 Ha** versus **0.341972 Ha** from its initial unpenalized
phase. This is a useful directional improvement, but remains worse
than the independent group-wise variable projection. Training on
whole packed Gram and training sequentially by groups are different
allocation choices; neither continuous figure is the official E2.

```sh
python lattice_homotopy.py "$S14" "$R24" "$OUT/homotopy" --steps 26
```
