# n901: moved both loads in the fixture, hit a time limit on the real case

**Inconclusive. No n901 branch, no improvement.** The first bounded
linear diagnostic at width **30.50220** hit the 2-second solver limit
(HiGHS status 13, primal status None). The recorded 2.128 process seconds
includes matrix construction and solver overhead. The unbounded diagnostic,
necessary relaxation, replacement choices and physical comparisons for
n901 were **not run**. Thus there is no evidence about whether the trust
region matters, whether the original directions lock this width, or which
method would work better here. No n962 geometry was used or generated.

| What actually ran | LP attempts | Integer masters | Outcome |
|---|---:|---:|---|
| A: a changed face loads a new axis | 6 | 2 | True width 2.0033333333333333 |
| B: two disjoint horizontal chains | 7 | 2 | True width 3.005 |
| n901 | 1 | 0 | Timeout; no certificate, trial or candidate |
| All-in, 7.94 CPU s | 14 | 4 | Closed at the first unproved status |

## Why test it?

The owned Submission 13 file has SHA-256 ecadd035ce47f529b11fcf64a8e96d741617e8d397a5e2d62da9e6faf6680616.
Its exact n901 group (header included) is 66,374 bytes, SHA-256
47a892df084573185ca7429c93ce034d69d8dee616ec723aa75040aa3d7c0783.
It passed pinned v20 at **30.50322338563521144956…** on the literal
and round-trip routes and 30.50322338563521148956… with pandas
default. The target would save approximately 0.00003409 directly,
not including any hypothetical larger packing.

The [Temp 7 archive](https://github.com/prince22466/Co_AMAP/tree/79f77a3a395270502a2223c4acee7219aad920a1/Co_Kaggle/g9/autoresearch/temp7)
records the source as an earlier raw portfolio replacement, **not** our
own cold construction. Its five retained contact-refinement widths all
tied at 30.50322338563604. The n500 five-contact release left alternate
loads. The earlier n332 experiment covered many original signed-plane
certificates but prescribed the replacements afterward. Here a failed
*replacement* could itself add a weighted inequality for the next
assignment. The alternative assignment still has to place every square.

## Two synthetic checks

Use A, B, C, … in row order in model.py. All bearings are zero.

* **A:** The original A–B–C horizontal chain requires width 3. Putting
  B above A loads A–B–D vertically instead, still requiring 3. The next
  proposal puts C above B and fits A,B below D,C. Both arms tried the
  same first proposal. The frozen original-dual comparator exhausted
  its one distinct proposal; only the treatment tried a second. This
  test demonstrates retargeting, not a paired two-trial advantage.
* **B:** Both A–B–C–D and E–F–G–H span four unit widths. Switching
  only C–D cannot shorten the second; switching only E–F cannot shorten
  the first. The original weights selected C–D first. Choice two on
  the frozen comparator switched A–B and C–D together, still missing
  the entire second chain. With feedback, choice two instead switched
  C–D and E–F, allowing A,B,C on the bottom, E and D on the middle
  sides, F,G,H on top. Both arms used two distinct assignments.
  The changed projections fail by one full unit on the accepted output;
  exact minimum pair and wall clearance is 1/400. No production score
  or inference from either toy.

## What was enforced, and what the weights mean

For each signed normal r, a corner projection at yaw a is approximated
by its tangent at the literal source angle. Take the maximum of the
tangents. This is safe at a cusp: if every line approximates its own
corner to within R, the maximum approximates their maximum to within
R, even when the maximizing corner changes. Remove an affine line
only if another dominates it throughout the interval. Use every
remaining corner pair when enforcing a separating plane.

Normal components are multiples of 1e−10, norm between 1±1e−9. Each
corner has radius 1/√2, so the projection's second derivative is
bounded by .708. At |a|≤.004, the Taylor remainder .708·.004²/2 plus
coefficient rounding is below **R=5.665e−6**. Source angles have
magnitude <.5; the degree-24 trig remainder is below 2e−33, before
rounding to 1e−22 and then rounding the tangent coefficients to
1e−12. In the zero-angle wall check the active line switches between
slopes −.5 and +.5. The largest observed error at the five probe
angles was 4.005328e−6. The zero-yaw fixture roots allow just 1e−12
per support for coefficient arithmetic.

Minimize σ with A·x≤b+σ; variables x are center and angle changes.
The diagnostics use the tangent values with no R. The necessary
screen adds R to b per support; constructive testing subtracts it.
Geometry must ultimately use the real angles, all pairs, walls and
three readings of the actual saved bytes. All wall rows stay active.
No model beyond its fixed normal library is bounded here.

For a **relaxed** assignment and arbitrary nonnegative integer weights
λ from the proposal, compute the exact rational minimum

    D* = −Σ λᵣ bᵣ − Σⱼ radiusⱼ |Σ λᵣ Aᵣⱼ|.

Only D*>0 supports a cut. This includes the residual on every bounded
variable rather than relying on dual feasibility tolerances. The JSON
stores its numerator over the model denominator, and “bound” divides
the value by total integer weight to compare with σ. If a pair now
separates along k instead of r, source center difference d, individual
coordinate motion at most D, a deficit on the old plane is at most

    C = max(0, (k−r)·d + 2D ‖k−r‖₁ + √2 ‖k−r‖₂).

Indeed, a square's support changes by at most ‖k−r‖₂/√2, and the same
two true bodies must meet both comparisons. The relaxed row deficit
is no larger than the true deficit. Thus Σ λᵣ C must pay D*; unchanged
pairs and walls contribute zero. This applies equally to certificates
whose positive rows came from a previously selected alternative. The
radius term is rounded upward with an integer square root.

The n901 inventory contains **3,320** pairs, 1,736 native alternatives
and 3,320 pivot alternatives. It has **12,252** initial pair rows and
**5,964** wall rows, total **18,216**. Each of the other 402,130 pairs
starts beyond 1.768, greater than √2·(1+2·.125), and stays disjoint
under the prescribed center limits. This omission is not valid for
unlimited motion; the unbounded step diagnostic would only test a
linearized row system, never an actual geometry.

## Replay

From this directory with the adjacent pinned dependencies and S13:

    sha256sum -c checksums.txt
    ./run.sh ../../s13.csv out audit | cmp - out/audit.json

The read-only audit reconstitutes the inventory, checks the threshold
independently over all source pairs, checks integer residuals and cut
payments against exact axial fixture geometry, and verifies all selected
fixture contacts, retired directions and walls on three parser routes.
It checks the reported timeout and counters, not a reproducible speed
claim. Timing depends on hardware; replay does not run an optimizer.
See [frozen scope](PLAN.md), [fixture A](out/A.json), [fixture B](out/B.json),
[source check](out/precheck.json), [diagnostic](out/real.json) and
[static checks](out/audit.json).
