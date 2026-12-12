# n730: a fresh unrestricted square cannot enter either fixed n729 layout

Board 6595c6a. **Park: no n730, no score offer.** This does not re-solve or extend the donor cut. The only two inputs are the guarded n729 witness CSVs from astra63_cut785, identified by SHA-256. All existing centers, bearings and unit sizes are fixed in the width W=27.5091626 square. One additional square may take *any* center and bearing without regard to donor labels or anchors.

## Findings

| Fixed host | Feasible side ≤ maximum < excluded side | Approximate center | Bearing | Bottom support plus original donor labels |
|---|---|---|---:|---|
| Straight | [0.808570089, 0.808570090) | (7.111523324, 0.527450967) | −22.298459° | 38, 49, 64 |
| Free | [0.703116357, 0.703116358) | (9.858171144, 0.459008039) | −22.402373° | 81, 100 |

The unrestricted anchor selection changed 498 poses at fixed count but actually **lost about 0.105454 of maximum extra-square width** versus the straight crop. Even the better layout is over 0.19142 short of a full entrant. No 0.97 near-square exists, so the prerequisite for any local accommodation failed. No incumbent changes, upload, or shared board edits.

The fixed hosts themselves passed all four pinned v20 routes (decimal, Python repr, pandas default, pandas round-trip) again with at least 3.0e−8 separating-axis clearance across all 265,356 host pairs. Each extra *sub-unit* was separately checked against all 729 units and every wall for all four parses; minimum positive clearance over them exceeded 1.98e−10 in straight and 9.77e−11 in free after a conservative error allowance. A sub-unit is **not** submitted to the full-unit checker and is not counted as a 730th square.

## How the bracket was certified

1. **Fast admission screen.** A square of side g contains an inscribed disk of diameter g. Cover the full center domain with 64² rectangles, subdividing uncertain ones. For each host local axis project twice the possible center differences. Their worst absolute magnitudes U,V are bounded by absolute projection of the rectangle's doubled midpoint offset plus the directional support of its full widths. The true doubled distance to the unit host rectangle is at most the norm of (max(0,U−1), max(0,V−1)). If this is less than g, every such disk hits the host. Walls are checked similarly. Against g=.97 this closed all 4,128 tested rectangles in straight and 4,108 in free, counting intermediate nodes. Nearby host lists come from a spatial tree only to choose potential blockers; a cell is rejected only if a wall or a specific host rules it out. Missing a blocker cannot invalidate the exclusion.

2. **Positive witness.** For a candidate center and angle, the feasible side against a unit host follows from the separating-axis theorem. Write A, B for the largest absolute projection of doubled center separation on the host's and entrant's respective pairs of axes. Write H=|cos(α−θ)|+|sin(α−θ)|. Then non-overlap is A≥1+gH or B≥H+g. The active side limit is max((A−1)/H,B−H). Take the minimum over all hosts and walls. The straight witness comes from solving the three active supports against the bottom wall. The free one aligns with #81 and solves two active supports against that wall. These equations are only a way to locate witnesses. The actual side, x and y are explicitly rational (denominator K=10¹⁵), as is tan(θ/2) (denominator T=2⁴³), giving exact rational entrant axes. The receipt includes these numerators. Strict lower checks use all hosts independently of how the point was found.

3. **All-angle upper proof.** For the excluded endpoint repeat the disk test, passing the 65 remaining spatial cells in straight and 39 in free into a three-variable interval cover. Every bearing modulo 90° is represented by −1/2≤t=tan(θ/2)≤1/2. For t in [a,b] the angular distance to the midpoint bearing is at most b−a, since the derivative of 2 atan(t) is ≤2. The entrant therefore contains a concentric square at the midpoint bearing of side at least g/(1+b−a): the relative projection factor is |cos δ|+|sin δ|≤1+|δ|. For this inner square, the same exact rectangle supports bound A and B. A whole cell is excluded only if the wall test fails throughout or both strict collision inequalities hold, A<1+g_inner H and B<H+g_inner, for a single host. Subdivide x, y or t otherwise. All 4,075 and 55,195 interval nodes, respectively, terminated without unresolved boxes. The two leaf counts are checked by the binary-tree identity. An unresolved box or exhaustion of the node cap aborts the proof.

4. **Rounding.** Host CSV decimals are read as fractions. For |angle|<1/2, degree-16 Taylor series for cos and sin have remainder <(1/2)^17/17!<10⁻¹⁸. Each host x, y and direction component is rounded to nearest 1/K; the component error is <10⁻¹⁵. In a box <28 the doubled displacement components have magnitude <56, so a projected absolute support bound incurs <1.2e−13 error, the two-component distance <2e−13, and H <4e−15 error. The upper tests use an inner size rounded down and further reduced by G/K=2.5e−12; H≥1 on true axes. The positive tests charge the same error allowance against actual gaps. All geometric rejection inequalities are integer arithmetic. The tight upper proof is for the original guarded decimal CSVs at W; it is not a bound for arbitrary mobile hosts.

## Replay from Co_Kaggle/g9

First extract `n730_donor_evidence.tar.xz` following the donor experiment’s README so the four input CSVs are under `autoresearch/temp8/dotty_1/astra63_cut785/`.

    python -B -m autoresearch.temp8.dotty_1.astra63_entrant730.measure autoresearch/temp8/dotty_1/astra63_entrant730/replay
    cmp autoresearch/temp8/dotty_1/astra63_entrant730/receipt.json autoresearch/temp8/dotty_1/astra63_entrant730/replay/receipt.json

One thread, about 2.1 process CPU seconds. Receipt SHA-256 5a68c35c00c9177092e831f11eaed9344cc3fae5ec7207a26a1749369922d312.

