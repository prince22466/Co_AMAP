# Continuous refill capacity: 19 witnessed, at most 26, 24 needed

**Inconclusive for n=65.** The exact 41-square exterior already has a verified
19-square refill. This test bounds **arbitrary centers and bearings**, not the
previous 987-site pool. One refinement reduced the continuous upper bound from
28 to **26** (12 left + 14 right). Since 24 additions remain possible under
this relaxation, it cannot prove the exterior impossible. Stop this lane rather
than claim that a finite pose-pool optimum applies to all positions.

| Method | Center-cell width | Bearing intervals per quarter turn | Upper |
|---|---:|---:|---:|
| Guaranteed-interior probe weights | 0.050 | 18 | 31 (16+15) |
| Reachable footprint area | 0.050 | 18 | 28 (14+14) |
| Reachable footprint area, single refinement | 0.015 | 45 | **26 (12+14)** |

## Why the bounds cover the continuum

1. Read the stationary 41 poses as **exact decimal rationals**. Work in a
   larger box, `[0,8.485536]²`, to avoid introducing an exclusion by rounding.
   Exact axis-aligned exterior endpoints in both directions prove this box
   contains any registration of a box up to side 8.48553530593275 enclosing
   these tiles. The original verified partial spans 8.485535305932744.
2. Cover the box by closed rational center cells, and all bearings by
   overlapping intervals modulo 90°. For each stationary square, discard a
   center-cell/angle interval only if **every** represented pose fails all
   four separating-axis tests. Projection bounds allow for center displacement,
   the full angular interval, and wall contact. Sin/cos coefficients come from
   rational Taylor polynomials with explicit remainder bounds. Retained cells
   may be infeasible, which can only weaken the upper bound.
3. Partition potential squares by their possible center cell's x coordinate
   (split at 4.25 units; ties may be assigned consistently). For each group,
   cover every output pixel that *could* contain any part of such a square.
   In reference-bearing axes, a square at angle offset at most δ projects at
   most `(1+δ)/2` from its center. Include uncertainty from both center and
   footprint cells, round the projected tests outwards, then remove only pixels
   proved entirely inside a frozen square. Dilation is implemented using row
   bitsets and compared with an independent slow offset loop on ten edge and
   angle cases. No point-sampling density assumption enters the area bound.
4. Interiors of valid new unit squares are disjoint. The number assigned to
   each group is therefore at most the **floor** of its covered footprint area.
   In the refined calculation the areas were `498897/40000 = 12.472425` and
   `574263/40000 = 14.356575` square units. Summing their floors gives 26.
   Overlap between the groups' outer covers does not invalidate either subgroup
   upper bound. Integer geometry/areas determine the result, not an LP status.

A separate weaker conflict bound places positive integer weights on rational
probe points. For each surviving cell/angle, add only weights of probes
*strictly inside every square* represented by it. Distinct unit-square
interiors cannot count the same probe twice. Total weight divided by the
minimum covered weight bounds count. The time-limited LP **only proposes**
weights; all coverage and final floor bounds replay in integer arithmetic.
LP times may change which weaker probe weights are proposed on another run.

**Controls.** An empty 1.25-wide box accepts a known unit square and proves
an upper of one, excluding a second. A 2.01-wide box with four explicit unit
squares retains all four and bounds the count at four. Both grids retain all
19 verified additional centers in the competition exterior (8 left, 11 right).
No new packing, aggregate score change, upload, or proof of impossibility.

## Reproduce

From `Co_Kaggle/g9` in the repository:

```sh
d=autoresearch/temp8/3body_1/cavity
sh "$d/capacity/run.sh" "$d/refill/exterior_41.csv" "$d/refill/partial_60_pool2.csv" "$d/capacity/replay"
```

Keep the sibling `three/certificate.py` rational-trig helper. `summary.json`
records the final result and input hashes. `area.json` contains exact area
fractions/controls, and `coarse.json` saves the optional integer probe
weights. `verify_capacity.py` rechecks the published weights without solving
another LP. One CPU worker. **Recommendation:** retire this n=65 exterior
unless a new exterior or a materially different constructive idea appears.
