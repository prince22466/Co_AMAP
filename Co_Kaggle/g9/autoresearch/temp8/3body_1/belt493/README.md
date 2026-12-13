# n493: sliding the whole tooth belt still loses the center lane

**Two generated 493s at 22+1/√2. At 22.684 the specified moving belt
allows at most 486, even granting both endcaps for free.** Neither
endpoint improves the S13 scalar 22.70710678118663. A successful 493
at the target would have saved .00104068 directly. No incumbent
layouts, optimizer, candidate export or leaderboard evaluation.

## Geometry and controls

Let d=1/√2. A SW T(r) uses upright unit squares with lower-lefts
(i,j), i,j≥0, i+j<r. Reflect through box center for NE.
In a box of side W set u=(x−y)d, v=(x+y−W)d. A diamond (45° in the
original box) is a unit square parallel to u,v. An upright is a ball
of radius d in the L1 metric of u,v. A mixed pair must satisfy

    |Δu|≥d+.5,  or  |Δv|≥d+.5,  or  |Δu|+|Δv|≥1+d

by separation on the two pairs of edge normals.

At W₀=22+d take both T(21)s. Use diamond centers (u,v)=(i,0),
−15≤i≤15; alternatively use −14≤i≤14 plus upright caps in the two
empty box corners. All 493 units in each are checked exactly in
doubled world coordinates on all four walls and every pair.

## What is allowed at W=22.684

Keep only T(20) on each side (420). The 42 removed uprights become
independent teeth. For each crest c=2jd, −10≤j≤10, one upper and one
lower upright must have centers (c+s,t), |s|≤.50, t≥0 for the upper
and t≤0 for the lower. No fixed transverse depth. All other central
units are diamonds with unrestricted centers. Up to two additional
caps are credited without checking their interference or placement.
This does **not** cover another belt population, a tooth changing
side, larger longitudinal excursions, mixed new angles, or moving
the inner banks.

Write A=(W−21)d<1.191. The free vertical section at u=c+s for |s|≤d
is bounded by

    |v| ≤ A+d−|s|.

Indeed T(20) tips lie at u=±d,±3d,…,±19d, |v|=A. Their unit edges
have slopes ±1 in these axes, with each intervening valley of depth d.
Outside the extreme tips the wall |u|+|v|≤Wd supplies the same bound
out to |u|=21d. A tooth therefore has |t|≤A−|s|.

## No diamond interior crosses a crest

At u=c the upper tooth reaches down to t−d+|s|≤A−d, and the lower
reaches up to at least −(A−d). Both chords have positive length.
There is at most 2(A−d)<1 between them, too little for a diamond.
If a crossing diamond is outside the upper chord, its center (c+r,z)
has z≥t≥0, |r|<.5. Its horizontal projection reaches either the
nearest tip or |r|+.5 from the crest, whichever comes first. Hence

    z ≤ A−.5+max(0,d−.5−|r|) < .898,   |r|+z≤A.

Against the upper tooth |Δu|<1, |Δv|<.898 and their sum ≤A+.5<1+d.
All three separators fail. Reflect for the lower chord. Assign a
diamond touching a crest with its edge to the gap holding its interior.

## Charging doubles to actual empty gaps

Each of the two outer gaps holds at most one. For example at the right
end a diamond needs u≥20d+.5 and u+|v|≤Wd−1, so center spans in u
and v are <.398 and <.796. Each of the 20 internal gaps has center
span 2d−1<1 in u. Every diamond there covers the midpoint tip line,
so |v|≤A−.5<.691. At most two fit; a double has one center above
.309 and the other below −.309.

Consider the positive member of a double at its nearer crest, either
crest if tied. Measure longitudinally **toward** the double as positive.
The diamond center is (r,z) relative to this crest, .5≤r≤d and
.309<z<.691. For the upper tooth (s,t), 0≤t≤A−|s|, the vertical
separator fails. The longitudinal one requires r=d and s=−.5, the
**midpoint exception**. Otherwise r−s+|z−t|≥1+d. If t≥z the left
side is ≤d+A−.309<1+d. Therefore z−t≥.5 and s≤z−t−1, giving

    t<.191,   s<−.309.

Reflect this rule for the negative member and lower tooth. Both
members cannot have the same nearest crest: both teeth there would
be forced into the preceding or following gap on the same side.
If at least one uses the ordinary rule, their L1 distance is less
than .191+.191+.691<2d. If both use the exception their longitudinal
coordinates coincide and the distance is at most 2(A−.5)<2d. Either
violates upright separation. A midpoint member could choose the same
nearest crest as its partner, so no midpoint occurs in a double.

Consequently every double supplies an ordinary intruder from its left
crest into the preceding gap. That gap cannot contain a diamond:
relative to this tooth it would have |Δu|≤2d−.5−.309 and
|Δv|<.691+.191, violating all three mixed separators. These bounds
also cover the outer gap, using its stronger wall cut above.
Different doubles have different preceding gaps. Charge the extra
unit to that empty gap: at most **22 diamonds** in 22 gaps. Even
420+42+22+2=486 does not reach 493.

Replay with Python 3 and assertions enabled:

    sha256sum -c SHA256SUMS && python check.py | cmp - receipt.json

The checker verifies both controls, outward rational inequalities and
the finite gap accounting, not an unrestricted packing bound.
