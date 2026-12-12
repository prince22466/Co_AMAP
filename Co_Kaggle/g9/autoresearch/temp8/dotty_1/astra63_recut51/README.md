# n51: a paid three-seat diagonal cut

Board 15424b3. **Park. No n51 offer.** At W=7.685355937288498, this clears one extra physical slot over the unmodified corner control, **49 → 50**. All three displaced uprights are present. A 51st unit is excluded in the two scopes below. This is not a score gain or a global lower bound. S13 n51=7.690355937288498, n50=7.571428571428577.

## Why these three seats

The earlier moving-bank proof in astra63_cap51 tied the middle B lanes at #28 to occupied points at #16 and #42 and their opposite partners. Rather than moving just the tip, rebuild the innermost step as a descending staircase and send a six-square C lane across the whole cut. With r=√2, let u=(x+y)/r and m=(x−y)/r, measured from the lower left. For six centers in the C band .38≤m<.93 and 3.10<u<8.48, the second, third and fourth must have u in (4.10,4.48), (5.10,5.48), (6.10,6.48), respectively. They need unit pitch because the m spread is below one. Each entire rectangle is individually blocked by one different original post, checked by integer SAT even with the smaller guaranteed rectangles below. The **three cuts are necessary for this six-C register**, not claimed globally minimal for a different lane or geometry.

| Original label | Old nominal center | Reinstalled center | Required C slot it blocked |
|---|---|---|---|
| #35 | (W−3.5, 2.5) | (.5, 2.5) | C₂ |
| #28 | (W−3.5, 3.5) | (1.5, 1.5) | C₃ |
| #27 | (W−2.5, 3.5) | (W−2.5, W−.5) | C₄ |

Corner row counts from their nearest horizontal wall become BL (2,2,1), TR (3,1), TL (4,3,2,1), BR (5,4,3,2,1), respectively 5+4+10+15=34. Unlike the symmetric point obstruction, the new pattern is asymmetric. Post-center wall offset .5000002, pitch 1.00000015. Three 45° rows at u pitch 1.0003:

- A: 5 from (u,m)=(3.410,−1.365).
- B: 5 from (3.340,−.340).
- C: 6 from (3.160,.680).

Unchanged footprint with those same sixteen positions causes eight overlaps, worst −.875369. Only #27/#28/#35 conflict. The independent physical control keeps the original seats and the 5+5+5 arrangement from astra63_cap51 at the same outer width. The paid construction keeps all of #16, #42, #9 and #1 in place and supports 5+5+6.

| Arm | Physical count | All-pair checks | Worst pinned side |
|---|---:|---:|---:|
| Unchanged footprint, old 5+5+5 | 49 | 1,176 | 7.685355537288498 |
| Three seats reinstalled, new 5+5+6 | 50 | 1,225 | 7.685355537288498 |

Both pass decimal, Python repr, pandas default and pandas round-trip. All walls and pair gaps exceed 1.4e−7. Smallest gap involving a diamond in the new design is .000300.

The attempted B₆ lies between B₅, C₆ and the two upright ceiling stops #1 and the reinstalled #27. A side-.896 diagnostic diamond physically clears at (u,m)=(8.2894,−.2682) with minimum gap .0002. The unit form at the same center strikes all four, worst −.061093. No partial square is counted. On these three faces, B₅ requires u≥7.8412+s/2, C₆ requires m≤.18−s/2, and the ceiling requires u−m+s≤r(W−1), giving s≤.896661. The two independent guards below do not assume the probe stays at this center.

## Guard 1: the count is sharp for this changed frame

All 45° centers are free to rearrange globally, independent of the above rows. Test in a padded side 7.70. With independent .08 coordinate envelopes about nominal inward post positions, each ordered adjacent seat in a row or column overlaps in the transverse coordinate. Starting from the wall the longitudinal pitch is at least one, so each post covers [i+.08,i+1] × [j+.08,j+1] in that corner's inward coordinates. The lower-left-justified property holds in every row and column.

The integer rectangle exclusion primitive in astra63_cap51 is reused with new geometry, eight new zones and three singleton blockers. At scale 10¹⁴ it brackets √2 by adjacent ticks and shrinks strict blocked intervals by 40 ticks. The 192 terminal boxes of the new zone cover establish for all possible diamond centers:

    3.10 < u < 8.48;   −1.62 < m < .93
    m < −.62                 ⇒ u < 7.90
    −.62 ≤ m < .38           ⇒ u > 3.205
    u ≥ 8.205, m ≥ −.62      ⇒ m > −.28
    u ≥ 8.10                 ⇒ m < .71.

Divide at m=−.62 and .38. Within each band all u distances must be at least one. A thus holds at most five; B and C at most six each. If B and C both hold six, their last centers have u>8.205 and u>8.10. Their u difference is below .38, and their m difference below .71+.28=.99. This violates non-overlap. Hence at most 5+6+5=16 additional diamonds, attained as 5+5+6.

This still covers independent ±.060 seat motions in x,y and independent ±.068° bearing errors on **all** seats and diamonds, at widths from W through S13. Each unit contains a concentric nominal-bearing square of side 1/1.0012. Scale by 1.0012, then pad to 7.70. Maximum new seat error is .06·1.0012+.0012·4.5+7.70−1.0012·W<.08. All these comparisons are checked with rational arithmetic. For narrower packings the same registration can be made in a padded W box.

## Guard 2: arbitrary-angle entrance in the actual 50 neighborhood

Separately, every one of the new 50 may move ±.015 in x,y and turn ±.004 rad. These units still cover the original concentric side-.95 proxies: .475(1+.004)+.015√2<.5. The entrant can be at any bearing and any center, even using the larger [.5,7.191]² center domain through the incumbent width. Eight angle arcs / 137 leaves exhaust the domain. The integer signed-axis disjunction code in astra63_cycle41/entry.py uses a midpoint proxy for each entrance arc with side 1/(1+half-width in radians), outward rounded projection bounds and 1.4e−6 support relaxation for coefficient errors. Neither guard rules out an unrelated design.

## Replay


Extract `n51_close_evidence.tar.xz` into `autoresearch/temp8/dotty_1` from G9 first. SHA-256: `047c1b1ad73be855229a2238f4cbb2dadcadd3f21db9e44225114afed4db011f`.

From G9 with the pinned evaluator:

    python -B -m autoresearch.temp8.dotty_1.astra63_recut51.recut autoresearch/temp8/dotty_1/astra63_recut51/replay
    cmp autoresearch/temp8/dotty_1/astra63_recut51/receipt.json autoresearch/temp8/dotty_1/astra63_recut51/replay/receipt.json

Typical runtime ~1 process CPU second, one thread. The old capacity module is used in memory only, and the original parameters are restored. No outside poses, shared files, board, PR or upload changes.

