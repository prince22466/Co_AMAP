# The two crests have five seats each, not six

At W = 10.875 the fixed stairs and eight bars below give **96**.
Both ends independently take five more, with either of two different
physical inventories. Allow any mix of upright or either signed tilt and
arbitrary translations **wholly inside the declared end cuts**: the exact
maximum is **106**. In particular there is no 108 in this family. This
is not a bound for unrestricted placement in the actual cavities:
crossing the specified cuts, changing the core, or using other bearings
is outside the proof.

The S13 scalar widths are 10.822908044132856 for 106 and
10.904821012320367 for 108. Our verified count is wider than its
incumbent. No score change, real pose data, fit, parser run or upload.

## Physical construction

In [0,W]² take NW and SE T8 banks. NW uses upright unit squares at
inward integral offsets i,j≥0, i+j<8. SE is the central reflection
(x,y) ↦ (W−x,W−y). Set

    a=2.875, (c,s)=(165,52)/173, P=c+s, D=(WP−8)/2,
    t=sx+cy, v=cx−sy.

An oblique bar [t₀,t₀+1] × [v₀,v₀+3] in t,v coordinates consists
of three touching unit squares along (c,−s). For j=0,…,7 put t₀=D+j
and v₀=c(1+i)−s(a+i), with i=0,1,2,3,3,4,5,6 respectively. This
engages staggered teeth (1+i,a+i), (a+1+i,2+i) with v difference
ca+s(a−2)>3. A tooth separation alone does not ensure the other
walls and neighbors clear; verification covers all of them.

For the SW cut **t≤D**, use [0,2] × [0,1] tiled by two uprights,
and either of the following:

* [0,3] × [1,2] tiled by three uprights;
* one bar t₀=c(1+3s), v₀=−s(1+3s). Its x and y minima are 0 and 1.

Use either choice independently at NE by central reflection in the
cut **t≥WP−D**. The four combinations each pass all 5,565 pair and
424 wall checks, in exact rational arithmetic with contact allowed.
The second choice at both ends gives ten bars, **not twelve**.

## A separate preliminary calculation

For the *different* initial direction (c₀,−s₀)=(24,−7)/25, consider
twelve parallel 3-bars in **disjoint transverse intervals**. Each bar
has minimum transverse coordinate at least 3c₀s₀ by the lower and
left walls, and the same charge at the far end by reflection. Thus
only W(c₀+s₀)−6c₀s₀=11.8722 is available for twelve unit intervals,
even though c₀a+s₀(a−2)>3. This diagnostic is not the geometry of the
eight-bar core above and is not an upper bound on arbitrary arrangements.

## Why mixed end returns cannot add a sixth

By reflection it suffices to study SW. Keep t≤D and the walls,
and use just the SE bank's bottom row occupying x≥a, y≤1 inside the box.
For an entrant let (X,Z) be its center. Its bearing can be zero or
±α, with cos α=c, sin α=s. Define two horizontal cuts

    A=c,    Y=(D−s²)/c,    B=Y−c.

Here A≈.953757, B≈1.908712. Count only interior chord lengths, disjoint
on each cut. The lower line has at most a length available. An upright
meets at least one line in a full chord: A<1, B−A<1 and its top is at
most (D−s)/c<B+1 since its right edge is at x≥1. All-upright returns
therefore allow at most floor(a)+floor((D−cB)/s)=2+3.

For a tilt of either sign the top vertex is at x≥s, giving top height
≤Y. Its chord length at distance z from Z is

    max(0, min(1/c, (P/2−z)/(cs))),

by the two face strips. If Z lies outside [A,B], the nearer line is
within c−P/2=(c−s)/2, giving the full 1/c. If Z is between them,
either one chord reaches 1/c or the sum is at least (P−B+A)/(cs).
Thus each tilt charges at least

    G=min(1/c,(P−B+A)/(cs)) = 1.0443071…

The upper line needs a sharper x bound than the cut alone. Avoiding
the SE bottom row is equivalent here to avoiding the quadrant
x≥a,y≤1. A separating normal towards that quadrant must be one of
the positive x, negative y or a square face normal with those signs.
Thus either the whole entrant has x≤a, its bottom is at y≥1, or for
a tilt it lies on the permitted side of a support at (a,1).

* Upright: x≤max(a,(D−P/2−1.5c)/s+.5) < 3.038 from the center bound.
* Positive tilt: put d=(c²−s²+2cs)/2, the half-support along t.
  With bottom ≥1 we have x≤(D−d−c(1+P/2))/s+P/2 < 2.531. The
  remaining face option gives sX−cZ≤sa−c−.5, while sX+cZ≤D−d.
  Their intersection (X₀,Z₀) maximizes cX+sZ, since the objective
  is a positive combination of those two forms. At y=B this bounds
  x≤(cX₀+sZ₀+.5−sB)/c < 2.924.
* Negative tilt: the face option directly gives
  x≤M=(ca−s+sB)/c = 3.161382…. Only the **bottom ≥1** option needs
  a larger allowance. Its right vertex has height z≥1+c, and
  x-coordinate ≤(D−cz)/s. The adjacent v-support line then bounds
  x at y=B by

      J=(D−c(1+c))/s+(s/c)(B−1−c)=3.169795….

  This entrant pays the higher **1/c**: indeed
  1+P/2≤Z≤Y−P/2 places B within (c−s)/2 of Z.

If the exceptional negative tilt occurs, six entrants need at least
5+1/c=6.04848… but there is at most a+J=6.04480…. Otherwise in a
mixed or tilted return, six require ≥5+G=6.04430… but there is at
most a+M=6.03638…. Together with the upright case this proves five.

## Reproduction

Run `sha256sum -c checksums.txt` and
`python3 -B check.py ../../s13_scalar_spans_only.csv | cmp - receipt.json`.
Without the scalar argument the same geometric checks run independently.
The script uses rational arithmetic except display conversions. It checks
the four controls, both charges, the support constants and final strict
inequalities. The continuous endpoint argument above is analytic, not
estimated from a grid.
