# n183 → n184: crossing the two terminal registers

**No 184.** With the same 172 retained labels, reconstructing the original terminal triple gives 183. The hand-swapped triple gives 179 at the sampled upper phase or 180 by mounting the middle seat on the west bank. Matched equal-handed terminals give exactly the same count in each case. The real bottleneck is already downstream of the lower seat choice: the 172 common held positions plus that seat prohibit even 183 under the stated guards, independent of how the entire upper exchange is rebuilt. This is a certificate for this family only, not for n184 generally.

From Co_Kaggle/g9 run `python -B -m autoresearch.temp8.dotty_1.astra63_corner184.run`. Reference: 3.57 process CPU s, peak 116204 KiB, one worker, no random steps. The receipt SHA-256 is `73b512f6e457a8edcc16cd2dd7eef2a4f93153bd66bf3c5233b45cdd3358a20a`. Geometry input only S13 n183, centered by its vertex bounding box in C=13.999893. Physical target 13.9999. No continuation to 13.995.

## Why this switch

On a .015 center screen in [0,9)² with 48 bearing options, the two largest spaced samples retained in x<5, 2<y<8 were:

* (2.34,3.39), side .64365688, between the western upright seats, shallow #11, and the negative grain;
* (3.42,5.835), side .50168415, where #111/114 and #112/141 meet.

These are fixed-center subunit samples. All 183 obstacles and walls are checked at the indicated points, but there is no maximal-hole claim. Release #7,8,9,10,11,111,112,113,114,118,141. The upper and lower gaps are linked by the narrow #8/111/113 throat. A gain requires **12** physical positions in exchange for 11, not 11 changed labels.

Take a=θ112=+.429631438, b=θ8=−.323264083 radians. Instead of leaving the low rank negative and the high rank positive, mount a new positive L at the low end and a new negative U high. Let g(t)=(1+|cos t|+|sin t|)/2. Set L.x=x7+g(a) and raise L to first contact over nominal #11, giving L=(2.662983958,3.687632722,a). These original contacts define the register, not obligations to return #11 in its old pose. U.x=x118−g(b) using the right shoulder's limiting x. It contacts #118 in the crossed geometry. In the equal-hand matched control substitute a for b *at U only*, preserving the projected stop; a transverse separator can then open a gap. For a specified bearing and x, intersect the four strict SAT conflict strips in y against the predecessor and take their upper endpoint. Thus the middle B touches L and U touches B simultaneously in every changed assembly.

* **Secant:** B has angle a. Solve on the local affine face branch for B.x giving U.y=5.835, using x117+g(a) and the next .02 as interpolation abscissae. Check the actual SAT endpoints at the interpolated x.
* **West stop:** choose B at x117+g(t), with t=0 (axis) or the south angle b. Allow the contact chain to set U.y instead of pinning it to the sample. This moves the competing support off the old #113 and opens one more real seat. For crossed south, B=(2.633089838,4.970299848,b), U=(3.346862300,5.785800567,b); the additional seat lands at (3.567319497,4.610925332,b).

## Simultaneous prices

For each of those two terminal hands and three middle choices, and for the held triple #8/111/112, construct a finite return list. Try the old 11 poses and intersections of support lines of nearby holders and all three pins at bearings 0, a, b, θ11 and θ10. Include intersections in [1,5.2]×[2,7.5] close enough to both incident holders. Deduplicate after screening, then test against all 175. Make an edge only for a pair that clears all SAT requirements (generation tolerance 5e−12). Search exact cliques of size 9 down to 2 on this finite menu; sort nonoriginal choices first to expose genuine rearrangements. The final padded decimals, not a numerically marginal LP or contact count, are the acceptance criterion.

| Assembly | Vertices in menu | Mutually paid beyond pins | Total | Still required |
| --- | ---: | ---: | ---: | ---: |
| Original pins reconstructed | 159 | 8 | 183 | 1 |
| Opposed, secant | 66 | 4 | 179 | 5 |
| Opposed, axis | 99 | 5 | 180 | 4 |
| Opposed, south | 94 | 5 | 180 | 4 |
| Equal terminals, secant | 78 | 4 | 179 | 5 |
| Equal terminals, axis | 126 | 5 | 180 | 4 |
| Equal terminals, south | 110 | 5 | 180 | 4 |

For the crossed south arm, #7,9,118 are actually restored. A new upright at (2.500156411,2.500156411) replaces shallow #11. The remaining seven original roles (#8,10,111,112,113,114,141) exchange for the three linked seats and one fresh south role. Thus three seats are lost relative to 183, not gained. The receipt lists all old-vs-new conflict edges and selected coordinates. No full-size 184 profile arose for shared-motion fitting.

## Lower-seat obstruction, with all other returns unrestricted

Even allowing [0,14]², keep only the original 172 positions and L, each independently movable by ±.005 per coordinate and ±.005 radians. Release B, U, all recovered old slots, and all other returns to arbitrary centers and bearings. Ten further units are impossible; hence **at most 182**, not a claim that 182 is attainable.
After snapping reference centers to J=3,200,000 and sine/cosine components to D=100,000 per unit, tests use integers. Signed 64-bit products are safe: projected-center terms including D have magnitude below 2·18·J·D², and summed squared coordinate differences below 2·(18J)². Grid cells start at pitch 1/10. We require the radius-.5 disk to fit walls through the relaxed W=14 and outward tests for each inner oriented trial box. Reference-center radial uncertainty fits b/J=32100/J, exceeding sqrt(2)·(.005+.5/J).

For each free orientation cover tan(θ/2) in [0,1] with k equal intervals. At midpoint u=(2i+1)/(2k), round the rational frame ((1−u²)/(1+u²),2u/(1+u²)) to D; the angular error before rounding is at most 1/k. The trial square contains the parallel inner square using these rounded axes with half-coefficient h1/J=.5−ceil(J/(2k))/J−.00002. Indeed its projected half-width on the actual axes is at most (h1/J)(1+1/k+.000011), below .5. The analogous snapped held inner square uses h0/J=.5−32100/J−.00002; its projected half-width plus translation is at most (h0/J)(1+.005+.000011)+sqrt(2)·(.005+.5/J)<.5. The extra .000011 bounds two rounded axis components along a true normal.

If even these inner squares must intersect, so must the units. For integer normal v and perpendicular v', against w,w', the necessary SAT test on v or v' is

    D·(max(|v·Δ|,|v'·Δ|) + ||v||₁·cell_uncertainty)
        ≥ h_v·||v||² + h_w·(|v·w|+|v·w'|).

Try both owners and retain every surviving angle mask. For two free cells, minimize the cross support over the other surviving angles, keeping an edge for either owner; pairs at possible distance ≥sqrt(2) are conservatively retained, while distance <1 is impossible. The cell diameter is always less than 1.

Any ten real returns would give ten distinct pair-compatible cells. Test each vertex for a nine-clique in its neighborhood with branch-and-bound: a greedy independent-set coloring gives an upper bound, never a feasibility claim. Preserve all vertices participating in any possible ten-clique. Subdivide them in four, reopen all angles, and repeat. No search limit was hit.

| Pitch⁻¹ | k | After disk tests | After SAT | Potential 10-clique participants |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 64 | 582 | 476 | 281 |
| 20 | 128 | 1067 | 957 | 259 |
| 40 | 256 | 986 | 813 | 0 |

## Hard audit

Each of the eight CSVs (source, held reconstruction and six changed assemblies) scales centers by 1.0000002 then adds .000001 per coordinate, keeping side lengths one. Row order is original for the source, otherwise the 172 retained original labels in order, followed by L,B,U or the three original pins, then the selected returns. Recompute the exported decimal geometry with 10²⁴ interval arithmetic and the pinned trigonometric helper, including every pair and wall. A coordinate difference above 1.5 immediately separates on a wall normal; other pairs use all four SAT axes. Verify decimal, Python, pandas default and pandas round-trip v20 routes. All spans are 13.999582778652307 (maximum parse), with gap ≥1.99999998·10⁻⁷ and wall slack >.0001575. No score change.

Independent portable replay matched all eight CSVs and the receipt byte for byte, using 3.58 CPU seconds and 116,564 KiB peak RSS. See the [companion capacity check](../astra63_cornerbound184/README.md) for all six fixed-terminal scopes and independent necessary conditions with the pins removed.
