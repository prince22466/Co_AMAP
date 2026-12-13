# n444: a four-wall constraint survives either splice

**No score gain.** Stage 2, registration `979a0cbb`, uses only the first two
saved [2,12] choices from `../sealed`. Nothing is initialized from an n444
layout. No other cut, tilt adjustment, lift or export. Both endpoints pass
all 98,346 SAT pairs and literal, round-trip and default v20 transports.
Neither reaches S13's scalar 21.56469316774955 or the 21.56450 admission gate.

| Result | Crossed | Straight |
|---|---:|---:|
| Initial guarded side | 21.564936347220328 | 21.564936347220328 |
| Final worst parser side (rounded) | 21.564936135950185 | 21.564936135950184 |
| Certified unpadded lower side | 21.564935730272 | 21.564935730272 |
| Minimum literal SAT gap, rounded down | .000000019999 | .000000019999 |
| Cross-parent contacts at gap ≤1e−7 | 179 → 147 | 36 → 37 |
| Guarded / relaxed simplex iterations | 838 / 782 | 831 / 816 |

The ~2.11e−7 contraction primarily consumes numerical clearance. The crossed
method did not achieve a legal admitted result >1e−7 better than straight.
The bounds are for **fixed literal angles with each coordinate of each
center moving at most .005 from the corresponding saved centered pose**.
They include alternative SAT axes inside those tubes. They are not global
bounds and say nothing about freely changing angles or other cuts.

## Two LPs per arm

Represent each center as its original .17g position plus dᵢ. Pair labels
are stage 1's matched A indices in both arms. For i<j take all signed face
normals from i followed by j, in quarter-turn order from each first axis.
Write gₘ for original signed center projection m·(xⱼ−xᵢ) minus both support
radii. Use s maximizing gₘ (first numerical tie). A pair initially farther
than 1.44 remains at distance >√2 in the whole tube; the LP omits it.
Both runs use the same initial per-arm face library and minimize centered
box side W. The collision model is hard, not an overlap objective.

1. **Guarded.** Require gₛ+s·(dⱼ−dᵢ)≥2e−8 and each wall slack ≥1e−8.
   Reserve 2e−14 inside the trust limit for decimal serialization. Audit
   actual .17g displacements and all-angle SAT projections independently.
   On each transport check all pairs by explicit corner projections.
   For literal data also check a witnessed signed axis by 50-digit interval
   arithmetic when distance ≤1.44. The far-pair split uses exact common
   integer units on the decimal centers. For distance >1.44, if all SAT
   inequalities had gap <1e−8, the center difference would lie inside
   the Minkowski octagon expanded by 1e−8 on each support line. Its radius
   is at most √2 + √2·1e−8 since all neighboring normals differ by ≤π/2.
   Thus the far pairs also satisfy the guard.
2. **Relaxed.** Any legal pair has some m with gₘ+m·(dⱼ−dᵢ)≥0. Hence for
   τ=.005, regardless of which axis actually separates,
   
       s·(dⱼ−dᵢ) ≥ −maxₘ [ gₘ + 2τ ‖m−s‖₁ ].
   
   Use **unpadded** walls. Write all rows as A·d + C W ≥ b, where C=.5
   on each wall and zero on pairs. Store the nonzero nonnegative dual
   weights y rounded to integers after scaling by 10¹². Without assuming
   an exact LP optimum or exact stationarity the following still holds:

       W ≥ (y·b − τ ‖yᵀA‖₁)/(y·C).

   `proof.py` recomputes b using all eight options and recomputes A,C
   solely from the .17g starts and stored selector indices. The bound is
   valid for **any** of these indices, even an imperfect numerical argmax.
   Sin, cos and sums use outward 50-digit mpmath intervals. Convert binary
   interval endpoints to exact dyadic fractions, subtract the upper residual
   from the lower numerator and round down to 12 decimal places. Reject
   nonpositive wall mass or internal uncertainty >1e−10. In both cases the
   residual charge is <1e−12 and the final bound is bracketed by
   [21.564935730272, 21.564935730273]. This brackets the certificate value,
   **not** the unknown true packing optimum.

The proof rests on 39 weighted pairs and four walls over 40 labels per
arm. Their pair sets are disjoint, and neither uses either of the opened
stage 1 contacts (6,27) or (60,65). Cross-parent labels count origin, not
necessarily physically distinct positions.

## Integrity and replay

Before real solves: two upright units at (±.5,0) yield relaxed RHS zero
and W≥2 by summing their pair and outside walls. At initial center
difference (1,.99), Δd=(−.01,.01) loses x but separates on y exactly;
the relaxed x-oriented RHS is −.01. The underlying interval uncertainty
is checked before the 12-place **outward** printed brackets, which can
straddle an exact multiple of 1e−12 by one printed unit on each side.

Four HiGHS dual-simplex calls, one thread, cap 10,000 iterations each.
A wrong library path stopped an initial import before solving. After
the two crossed calls, a variable shadow in the diagnostic SAT checker
interrupted the audit. Only the audit was fixed. `crossed_after_two.json`
is the original saved output; `resume.py` documents the one-time continuation
that reused those two outputs, then made the two straight calls. There
was no repeated solve. Of the 60 CPU seconds, 15 were reserved against
setup and the interruption (no exact process CPU sample from the failed
launches); the continuation used 3.5681 CPU seconds of the remaining 45,
including interval and v20 checks. The independent replay uses **no LP**.

Keep this directory next to `../sealed`. From here run:

    sh check.sh ../../../local_replay ../../../s13.csv

This checks both manifests, retained crossed solver outputs, dual supports,
analytic fixtures, physical endpoints, interval proofs and parser results.
For a fresh reproduction of the four original calls only, in a separate
budget, `sh replay.sh ../../../local_replay ../../../s13.csv /tmp/444-result.json`
uses the corrected audit and a single 60-second process. Do not run
`resume.py` for standard verification. Tested with the stage 1 versions
and mpmath 1.3.0. SciPy warns that threads=1 is passed directly to HiGHS.
