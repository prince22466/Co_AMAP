# A nine-unit rail fits but displaces at least twelve old seats

In [0,W]² at W=11.667 the model below fits **124**. Even one of the
long rails reduces its upper bound to **121**. This is not a packing
limit for general 125. No candidate, fit or score change.

Each corner keeps the 15 upright units ending at inward integer
coordinates i,j≥1, i+j≤6. The four banks do not intersect (10<W).
Allow any number of translated complete straight 9×1 bars of nine
touching unit squares, directions (c,s) or any D4 image, where

    d=1/√2,  P=√7/2,  c+s=P, c−s=.5, h=P/2.

All other units are turned 45° with arbitrary centers. No broken bars,
other angles or displaced banks are covered. Without a bar put a
centered 8×8 field at 45°. Its inward corner sums are ≥W−8d>6,
and its Cartesian half-span 8d<W/2. This gives 60+64.

**A real local gain.** At W₀=5+5P≈11.61438, use center (1+h,4+h)
and eight steps (c,s). The other end has NE inward center (2+h,3+h).
The first square lies above and right of (1,4), and no SW bank square
can extend past both thresholds. All later ones move northeast.
The same reasoning applies to NE in reverse. Each center has
|x−y|≤3; adding diagonal support c still gives <W₀−6, clear of the
other two banks. All walls clear by the end coordinates. Centering
this entire bar in the larger frame by adding half the width difference
to both coordinates preserves these tests. It has nine seats rather
than an old chain's eight, but not a full compatible complement.

## Endpoint restrictions derived, not assumed

Use D4 to reduce one rail to the direction (c,s). At each end let
(x,y) be the end tile center in inward coordinates from SW and NE
respectively. Let A=floor(x−h), B=floor(y−h), nonnegative by the walls.
If A+B≤3 then the SW rectangle from the origin to (A+2,B+1) is
occupied. The only possible separating axes are x,y and (c,s):
the rectangle extends to the host walls and may be extended outward
as a quadrant, so any separating normal needs nonnegative components.
The first two fail by the floors and the last projection of the center
past the tip is <Ph−c<.5. If A+B=4 use (A+1,B+1). For fractional
parts u,v of x−h,y−h, this requires c(1−u)+s(1−v)≤Ph−.5=cs,
so u+v≥2−c and x+y≥5+P+(1−c). The same holds at NE.

Across both ends x−h sums to 3+Δ and y−h to 7+Δ, where Δ=W−W₀.
There is just 2Δ excess over the two minimum sums 5+P. As 1−c>Δ,
two rank-four ends fail. One would leave the other rank five and
its fractional sum <Δ. But rank four plus five forces a carry on
one coordinate, hence the opposite fraction exceeds Δ. Thus both
ranks are five and every fractional part lies in [0,Δ].

## Charging the free area by transverse lines

Use X=d(x+y−W), Y=d(y−x). The rail center lies within L¹ distance
dΔ of (0,bd), b=3−2A in {−3,−1,1,3}; this follows by subtracting
the centered (Δ/2,Δ/2) shift. Direction is (C,−S) with C=√14/4
and S=√2/4. D4 gives both slope signs and axis swaps.

At each X, |Y|≤(W−6)d+dist(X,√2·integers) for a free point:
the five bank tips at X=−4d,−2d,0,2d,4d have inward slopes ±1
from their occupied corner rectangles; the two virtual tips at ±6d
are supplied by |X|+|Y|≤Wd. On any interval of length 1 the minimum
distance to this lattice is ≤d−.5. Thus each 45° filler, an axis square
here, is wholly inside [−M,M]², M=(W−5)d−.5<4.215, by symmetry.

Stab with X=−3.5,−2.5,…,3.5 shifted by a common generic offset
<.0001 in magnitude. Every filler crosses exactly one in its interior.
An X-oriented rail has a full chord on each, since 3.5001+dΔ+S/2<4.5C.
Its center on the line differs from bd±X/√7 (nominal X) by <.038
including the offset; half-chord is 1/(2C). Charge each free segment
its length rounded down. Above a top rail of label b the eight-line
sum is bounded by the sum of nonnegative parts of

    floor(M − bd + X/√7 + .038 − 1/(2C)).

This gives 43,31,20,9 for increasing b; below use −b. For parallel
rails j label steps apart, the bound per line between them is
floor(2jd+.076−1/C), i.e. 0,1,3 for j=1,2,3. Identical labels and
slope overlap. All 15 nonempty subsets give total core caps (including
the rails) **61,60,56,54** for 1,2,3,4 parallel rails respectively.

Opposite slopes must differ by all three label steps: otherwise
their chord centers come within max(.076,4d+.076−7/√7)<1/C over
the continuous range |X|≤3.5. Thus a mixed pair excludes a third
rail. Its between-chord bound, summing floor(6d+2X/√7+.076),
is 22. With outer allowances 9+9 and two rails this gives **58**.
An X-oriented rail and Y-oriented rail cannot coexist: over
|X|≤3.9 the first centerline is interior to the bar and lies in
|Y|≤3d+.038+3.9/√7<3.9. The analogous second centerline must cross it
by continuity (compose the two maps on [−3.9,3.9]). With no bar,
eight lines times floor(2M)=8 suffice. This proves the claimed cap.

## Scalar comparison and replay

S13 scalar references: 124 at 11.656854249492390 and 125 at
11.707106781186557. A hypothetical 125 at W would price at >.004850561
across 125,537,584 after the nominal 1+10⁻⁷ guard, using the
[diagonal budget](../diagonal_price/README.md). Nothing here realizes it.
The geometry is ideal (contacts allowed); the price guard is not a
parser or physical verification. The checker uses rational radical
brackets, rounds capacities up before flooring, and reads only scalars.

    sha256sum -c checksums.txt
    python -B check.py ../../s13_scalar_spans_only.csv | cmp - receipt.json
