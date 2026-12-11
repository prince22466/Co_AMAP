# Oblique capacity for split-orientation windmill fans

**No score offer.** Target n=157 in side 12.98; pinned S13 n157 side is 12.99330261134324. The best exact pilot is 145 at 12.8343262070, which loses to S13 at its own count. No external packing coordinates or Kaggle upload.

## New modular family and constructive pilot
In a square of side L, let positive legs A+B=L and use central rotated square with vertices (A,0), (L,A), (B,L), (0,B). Each corner is an independent right triangle of legs A,B. The core contains a fully tiled square of side floor(sqrt(A²+B²)) in its own bearing. Each triangular fan can carry its own row direction and independent positions. The optional split divides each triangle into a trapezoid and a smaller triangle, and these admit two different tile bearings. No whole-box lattice or shared phases are assumed.

For a fixed polygon and tile bearing, rotate axes with the tile and erode the polygon by exact shape support (the implementation pads it by 2e−7). At every normal row coordinate y, the allowed centers on the row have an interval. Width is concave and piecewise linear, so the valid y for placing m centers in a strip is a single computable interval. For any row-count sequence, put each row at the earliest valid y ≥ previous+gap; moving a row later never improves reachability of later rows. A DP over rows and accumulated counts therefore solves the stated separated-strip construction, with each row free in *both* normal spacing and tangential translation. Neither periodic normal phase nor a common lateral lattice is imposed. DP floating arithmetic and finitely sampled bearings only produce constructive witnesses, not general upper bounds.

* 104 chamber shapes × 24 directions; twelve ensembles improve their pure-axial count. Seven near-balanced shapes reach 16 per fan where the matched pivot-free axial orientation fits 15. Best assembled side 12.8343262070 for 145 (S13 n145 12.5355339059).
* 60 split-chamber tests: best 144; the best forced genuinely mixed split has 141. Both lose at their own counts.
* Analytical six-square triangle and 24-square whole windmill controls pass three pinned v20 routes. The separate all-centers-moving solver also recovers the 16-square triangle from perturbations. Its coupled multi-bearing fits over two shape finalists, 7 runs each for 17/18/19 per fan (42 total), found no extension. For the still-open A=6.905/B=6.075 chamber, the best n19 returned a positive 0.19674826 wall slack after signed-contact LP. This diagnoses the tried basins only, not infeasibility.

## Exact capacity screen: combine axial and oblique combs
Represent a section direction by a rational unit vector, and take generic parallel line probes spaced h∈[.85,1]. For a square folded by t relative to the normal axis, put c=cos(t), s=sin(t), w=c+s. Its total chord length summed over this probe family is bounded below by the minimum of 1/c and (w−h)/(sc); axis case at least one. This follows by the plateau/triangular-tail profile: if the closest probe cuts the plateau the first bound applies; otherwise the sum of both tails is the second value, and if the farther probe misses the closer tail is at least that value. Over an interval of bearings the plateau lower is attained at the least folded t; the tail lower bound is attained at the greatest folded t (it is 2(w−h)/(w²−1), decreasing in w). The least/greatest folded bearings can be identified with rational dot/cross and endpoint/axis/bisector crossing cases. All bearing arcs here are narrower than 45°. This is a lower chord bound, not an assertion that all tiles can attain it simultaneously.

For a convex chamber polygon with rational vertices choose rational generic probe phases, and compute the total section *capacity* B_f along all probes by exact rational edge intersections along the unit tangent. A concrete probe phase is sufficient; no numeric phase minimizer is trusted as exact. For any pose allocation n_j into bearing arcs j, we obtain the simultaneous constraints ∑ c_fj n_j ≤ B_f. Exact integer enumeration certifies narrow menu counts. For arbitrary bearing, use twelve continuous half-angle-parameter arcs covering the whole quarter-turn. A numeric LP proposes nonnegative weights on the inequalities; convert those weights to exact rationals, rescale by the smallest column charge, and independently verify every column charge ≥1. Then floor(∑ weight·B_f) is an exact bound on count. Bad LP weights can weakly bound but cannot falsely reject a layout.

Also trim chamber corners before repeating the probes: any square's center must belong to the chamber eroded by its radius-½ inscribed disk; any point of that square is within circumradius √(.5) of that center. Use outward rational norm enclosures and rational support directions to bound the union of all square footprints by a convex polygon. This only removes regions no admissible square can reach.

**Measured difference:** In the balanced A=B=6.49 fan, even allowing every center and arbitrary orientations independently, the axial-only dual permits 19 (entire windmill 157). The combined oblique+axial bounds certify ≤18 (whole windmill ≤153). Active diagonal probes are rational near ±45°, and weighted chord cap is ~18.57. The fact this particular optimum uses diagonal probes doesn't diminish the operational comparison against axis-only. The first, restricted three-arc inventory excludes n157 in all 39 tested unsplit/split geometry profiles; scope is those chamber shapes and continuous arcs (near axis or ±16.5–27.8°). The all-bearing certificates are stronger in scope but for the mildly asymmetric A=6.905/B=6.075 fan the best exact upper is still 19, so a packing is not analytically excluded there.

### Continuous partition shapes
For each interval B∈[b₀,b₁], the actual fan lies in the enlarged right triangle of legs (L−b₀,b₁), and the core size is bounded from above at b₀ by monotonicity on [0,L/2]. Applying the exact arbitrary-bearing chord dual to that containing triangle proves a bound *for every shape in that entire interval*, not just its endpoints. This step assumes the same physical seam partition; it is not a claim about unrestricted whole-box packing. The 29 exact bands rule out n157 for **every** B≤5.615 (86.5% of the possible short-leg range 0–6.49). The seven remaining bands, B=5.615–6.49, all have upper 157, so the certificate does not settle them. B=6.49 itself has the sharper exactly-balanced upper 153; the enclosing last interval is wider.


Across 29 adjoining intervals, the proof excludes 5.615 of 6.49 units of the leg range, 86.5% by length. Seven adjoining bins from 5.615 to 6.49 remain open at cap 157 (including the endpoint at 6.49 in the coarse bins, although that exact balanced point is excluded individually). No numerical failure is counted as a proof.

## Replay from `Co_Kaggle/g9`

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p fans_run
python -m autoresearch.temp8.dotty_1.ultra_fans.fans fans_run/receipt.json --angles 24 --baseline submissions/submission_13.csv
python -m autoresearch.temp8.dotty_1.ultra_fans.capacity fans_run/capacity.json
python -m autoresearch.temp8.dotty_1.ultra_fans.widen fans_run/wide_receipt.json
python -m autoresearch.temp8.dotty_1.ultra_fans.refill fans_run/refill.json
python -m autoresearch.temp8.dotty_1.ultra_fans.intervals fans_run/intervals.json
python -m autoresearch.temp8.dotty_1.ultra_fans.audit fans_run --baseline submissions/submission_13.csv
```

The full receipts are generated on replay. The checked-in compact summaries preserve counts and key rational certificates, and `audit.json` identifies the full-input hashes. The four saved witnesses were independently rechecked through pinned v20 directly and after pandas default/round-trip serialization; none is a score offer.
