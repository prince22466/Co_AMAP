# n184: paying outside blockers at the two-window bottleneck

**No 184.** With both ports fixed at y=4.60, twelve complete return squares can occupy the desired five–two–five split, but only after displacing three more host squares in the tested menu. The result is **181**, not 184. The first displaced role can re-enter after a half-pitch shift of three tilted units, but that dislodges #119 and its nine-role row only pays eight. The transported layout is legal and still 181. A separate global cell certificate below rules out any ninth return with the 173 remaining occupied seats guarded, even at arbitrary bearings and positions. The original source fits 183.

Run `python -B -m autoresearch.temp8.dotty_1.astra63_body184.run` from the repository's `Co_Kaggle/g9` directory. One local worker, no RNG, 5.65 CPU s and 110220 KiB peak RSS on the reference run. Receipt SHA-256 `f388c934ab3a8ca24c04e2f11a5a918933e89aa610c53dfacc2561f6b4ea9611`. All input pins are checked and recorded in the receipt. No n184 source, other packings or exterior poses.

## Selecting the actual debts

Use only the original S13 n183, centered in [0,13.999893]², target width ≤13.9999. The original eleven released IDs are 7,8,9,10,11,111,112,113,114,118,141. Indexing is zero based. W and E are upright, fixed together at x117+1 and x117+2 (2.500156411, 3.500156411), both at 4.60. This is the intermediate registration between opposite pressure thresholds, not a phase scan. It is legal against all remaining 172.

Generate actual returns from donor positions and intersections of signed square exclusion boundaries and aperture limits, with the three supports 0, θ8, θ112, plus θ11, θ10, π/4, −θ8, −θ112. Lower centers use [1.50,3.825]×[2.50,3.99985]; upper centers use [1.50,4.50]×[5.00015,6.99]. The rectangles admit changed corner posts while not merely counting each entire distant row as a local rank. A body post is considered only if each coordinate lies within 1.42 of the corresponding search interval. An entrant must differ by more than .10 in at least one coordinate from each newly vacated body position on that side. The search does not get to count a newly deleted label by trivially replaying it.

At each release cardinality examine **every** subset of that size in the respective local list before advancing. Rebuild the contact vertices, filter against W, E and all unreleased posts, and find cliques of true pairwise SAT-compatible placements. This is a finite floating geometry generator, with 10⁻¹¹-scale graph acceptance and eight-decimal pose deduplication, not an unrestricted minimum-over-all-angles claim.

| Bank | Initial count | Tests up to first payment | First five-seat releases |
| --- | ---: | ---: | --- |
| South | 4 | 1 + 14 singles | #12 only |
| North | 3 | 1 + 16 singles + 120 pairs | #88/115, #88/182, #115/182 |

None of the successful north pairs includes any lower shortlist role. The direct cross-checked tolls against all nominal occupied body posts are exactly #12 and the listed pair, not a sum of conflicting partial solutions. All three combinations are independently legal on a common 169-post substrate per combination. The five–two–five requirement was derived for a prior guarded chart: after releasing these posts it is a design constraint here, **not** a universal necessity.

## Reseating attempt

In all three return systems the fresh lower right upright lies at (3.500156411,2.500156411). Put the displaced #12 one pitch directly above, also upright. Only #181 conflicts. Rather than silently dropping it, shift #181,176,177 by half their common forward vector v=(−sin θ8,cos θ8), approximately (.158832,.474102) per center. The new positions are (4.643607,3.944498), (4.961270,4.892701), (5.278934,5.840905). All clear the new #12 and surrounding held pieces; the sole new row conflict is #177 against #119.

Free the **entire** row 119,120,98,99,100,101,102,103,104. At y=6.499736589 the sorted leftmost feasible upright x positions are 6.411866957, 7.411866957 and 8.499736590 through 13.499736590 in unit steps. Each is obtained by jumping to the next upper endpoint of a forbidden projected interval and respecting the preceding square. Eight fit; nine do not. This is not a proposed improvement by changing names: the lower register, three tilted centers, and first two returned row placements are physically different.

| Actual control | Occupants |
| --- | ---: |
| Original owned donor | 183 |
| Original donor minus #12,115,182 only | 180 |
| Fixed W/E, no outer release (4+2+3) | 181 |
| Every body case: 169 held + 5+2+5 | 181 |
| #12 re-enters, simply omit #181 instead (115/182 case) | 181 |
| Matched unshifted train and nine original row seats, #12 not re-entered | 181 |
| Transported train, #12 re-entered + eight repaid row seats, all three cases | 181 |

Thus transport buys zero vs the matched unchanged and omit-one controls. The other two nominated debts are not returned; the certificate accounts for fresh positions anywhere, not just on the chosen row. No generic fitter was launched.

## Independent count test for the released body

All three cases have the same limits. Work through [0,14]², allowing each held center coordinate and angle ±.005 independently around its nominal rebuilt pose. Free centers and angles are unrestricted.

* Hold 173: 157 original roles, the 12 changed ranks/ports, the returned #12 and the shifted triple. A complete grid at pitch .1 with 64 angular bins leaves 168 center cells. All centers have x≥6.3, x≤13.5 by the wall, y range ≤.4. Any nine would have eight ordered x-gaps, each ≥√(1−.4²) by unit inscribed disk separation. Their total exceeds 7.2. Therefore at most **8**, and **181 is tight** in this chart.
* Hold just 170: additionally remove the shifted triple outright. Pitch .05 and 128 bins leave 710, 710, 798 possible center cells respectively. Split at x=5.9. The right remainder spans x≤7.6 and y range ≤.30; 8√(1−.30²)>7.6. Thus at most eight seats there. The left 299, 299, 387 cells, respectively, have no five-clique in the necessary separation graph (greedy independent-set coloring alone suffices). This gives **≤170+4+8=182**, not a 182 witness. Neither proof constrains free pieces to prior labels or to their original rank.

After snapping reference centers to J=3,200,000 and sine/cosine components to D=100,000 per unit, tests use integers. Signed 64-bit products are safe: projected-center terms including D have magnitude below 2·18·J·D², and summed squared coordinate differences below 2·(18J)². Grid cells use pitches 1/10 or 1/20 as above. We require the radius-.5 disk to fit walls through the relaxed W=14 and outward tests for each inner oriented trial box. Reference-center radial uncertainty fits b/J=32100/J, exceeding sqrt(2)·(.005+.5/J).

For each free orientation cover tan(θ/2) in [0,1] with k equal intervals. At midpoint u=(2i+1)/(2k), round the rational frame ((1−u²)/(1+u²),2u/(1+u²)) to D; the angular error before rounding is at most 1/k. The trial square contains the parallel inner square using these rounded axes with half-coefficient h1/J=.5−ceil(J/(2k))/J−.00002. Indeed its projected half-width on the actual axes is at most (h1/J)(1+1/k+.000011), below .5. The analogous snapped held inner square uses h0/J=.5−32100/J−.00002; its projected half-width plus translation is at most (h0/J)(1+.005+.000011)+sqrt(2)·(.005+.5/J)<.5. The extra .000011 bounds two rounded axis components along a true normal.

If even these inner squares must intersect, so must the units. For integer normal v and perpendicular v', against w,w', the necessary SAT test on v or v' is

    D·(max(|v·Δ|,|v'·Δ|) + ||v||₁·cell_uncertainty)
        ≥ h_v·||v||² + h_w·(|v·w|+|v·w'|).

Try both owners and retain every surviving angle mask. For two free cells, minimize the cross support over the other surviving angles, keeping an edge for either owner; pairs at possible distance ≥sqrt(2) are conservatively retained, while distance <1 is impossible. The cell diameter is always less than 1.

The relevant coordinate limits use whole cell extents, not just midpoints. The sorted-gap inequalities are compared by exact integer squaring. The left graph uses only necessary pair conditions, so a failed coloring bound would not by itself establish feasibility. Here the verified coloring does reject five.

## Reproduction and cross-check

Eleven CSVs include the three common-body cases and three transported variants. The primary companion alignment is `body_115_182_train/assembly_181_13.99990.csv`: sorted original 157 held, W and E, five south, five north, the extra #12, shifted #181/176/177 and eight row placements. The sister analysis can release the rank choices separately; no sibling proof is required for these local certificates.

Every witness applies 1.0000002·center+10⁻⁶ without scaling tiles, then checks the exact exported decimals using 10²⁴ interval arithmetic and the pinned trigonometric helper. All pairs and walls and all four pinned v20 routes (decimal, Python, pandas default and pandas round-trip) pass. Peak width 13.999582778836048; minimum separation >1.9993·10⁻⁷, wall margin >.0001575. No score or challenge result is inferred.
