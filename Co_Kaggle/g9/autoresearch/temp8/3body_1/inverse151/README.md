# A triangular order swap promises 151, but its two returns cap at 149

**Synthetic result.** At W=12.782 there is a legal 150. An asymmetric rearrangement raises its nominal inventory to 151, but two distinct defects cut that to 149. After four more releases, the resulting 145 admit four genuine repositionings, not six. This bound applies only to the 145 fixed units below and additions wholly inside the two prescribed chambers. It does not exclude other 151s, or even the different 150 control. No position files, target layouts, fits, parser or submission.

## Exact controls and the false gain

Take d=1/√2. In [0,W]² a corner Tm has upright units at inward lower-left indices i,j≥0, i+j<m. Write q=x+y, p=y−x. The panel is an 11×6 tilted rectangle of 66 touching squares at 45°, with centers D(i,j) given by

    q = W + b + (2i−10)d,   p = −.5 + (2j−5)d,    i=0…10, j=0…5.

Use NW T8 and SE T7 throughout. At b=0 add SW T4 and NE T4. This yields 66+36+28+20=150. The panel stays between the banks by W≥5+11d and W≥8.5+6d; the wall test is W≥.5+17d. Adjacent bank depths sum to at most 12. All 11,175 pairs and 600 wall inequalities pass exactly.

At b=1 instead try SW T5 and NE T3. The cap count rises from 20 to 21, but the only colliding pair is SW(0,4) and NW(0,7) with vertical overlap .218. Independently D(10,0) crosses the east wall by (1.5+17d−W)/2 ≈ .369408. Remove SW(0,4) and D(10,0) to get a verified 149.

Release SW(0,3) and NW(0,7) in the west; D(9,0) and D(10,1) in the east. **Keep the remaining 145 fixed** and require each new unit to lie entirely in one of

    west [0,2] × [3,5.782]     or     east [W−2,W] × [6.990,9.830].

No other constraints on any entrant's center, angle or chamber assignment. These regions can and do contain parts of the fixed obstacles. The two missing defect sites are in the same terminal neighborhoods; no part of an incoming square may stick outside its chamber. For an attained lower bound, replace the released four after moving the two west units vertically by +.100 and −.100 respectively, and the two east units horizontally by +.001 each. The 145, the original 149 and the repositioned 149 all pass every wall and pair test; the four units lie in the two specified boxes before and after the moves.

## Why the west permits only two

Every unit contains a radius-.5 disk. Each west center has .5≤x≤1.5 and 3.5≤y≤5.282. For y≤4.47 a center x≥.94 would be within √(.06²+.47²)<.5 of the fixed SW(1,3) cell [1,2]×[3,4]. For y≥4.47 such a center is within √(.898²+.409²)<1 of D(0,5), at

    ((W+1.5−15d)/2, (W+.5−5d)/2) in (1.837,1.838) × (4.873,4.874).

Thus every center has x<.94. Consecutive y gaps exceed .891 since .440²+.891²<1, so three centers exceed the available vertical span 1.782.

## Why the east also permits only two

Three retained diamonds D(8,0), D(9,1), D(10,2) are at (R,Y−2d), (R,Y), (R,Y+2d) with

    R=(W+1.5+11d)/2 in (11.030,11.031),   Y=(W+.5+5d)/2 in (8.408,8.409).

A center starts with x in [11.282,12.282], y in [7.490,9.330]. Its nearest one of these three lies within vertical distance d, forcing x≥R+d>11.737 by unit incircle spacing. The two terminal uprights at [11.782,W]×[6,7] and [11.782,W]×[9.782,10.782] are then at most .045 away horizontally. Since .045²+.497²<.25, we must have 7.497<y<9.285.

Assume three centers ordered by increasing y. Horizontal spread <.546 forces both y gaps >.837. Hence

    y₁ = Y−d−t,    y₃ = Y+d+p,   0<t,p<.210,    t+p<.374,    |y₂−Y|<.076.

Indeed y₁<7.611<Y−d, y₃>9.171>Y+d, and y₃−y₁<1.788. The middle center therefore has x₂>R+.997 by incircle spacing. For either outer center, with z=t or p, its distance along y from the nearest outer diamond is d−z. Thus its x is at least R+d+.6z because

    (d+.6z)²+(d−z)² = 1−.8dz+1.36z² ≤ 1.

The middle x also exceeds that threshold. For this pair the x gap is below .546−.6z, forcing a y gap greater than .837+.33z: the convex quadratic (.546−.6z)²+(.837+.33z)² is <1 at both 0 and .210. Summing yields

    2d+t+p > 1.674+.33(t+p),

impossible since 2d+.67·.374<1.674. Hence the sharp total for this return is 145+2+2=149.

**Score context.** The 150 control is wider than S13 12.778174593052034. At n151 the S13 scalar is 12.822875655532307. A hypothetical 151 at 12.782, with the 1+10⁻⁷ guard, would save ~.00437187 across 151 and 176 under the earlier diagonal price envelope. No such geometry, lift or score was achieved.

**Replay.** `python3 -B check.py` checks the formula layouts in integer (a+b√2)/4000 arithmetic and the bounds with rational enclosures. `python3 -B check.py ../../s13_scalar_spans_only.csv | cmp - receipt.json` includes the pinned comparison scalars. No search is performed.
