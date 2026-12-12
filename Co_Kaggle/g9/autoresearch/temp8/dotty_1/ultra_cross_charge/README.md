# Cross-band transplant: charge the actual bridge, not half a square

The [T-287 registry account](https://squaremath.org/result/t-287.html) describes
a horizontal and vertical unit-width interior excision and rejoin before a
subsequent search. We read only the method text, not its or its ancestor's
poses. This is an independent axis phase calibration and a sharp reversible
narrow-corridor obstruction, not a reconstruction of T-287 or an S13 offer.

## Exact scalable physical control

Let `m≥2`, `k=2m`, `K=k+1`. Build a donor of side `K+1`, with four
solid `m×m` corners and a cross of width two. Write `A` for the `k`
integer unit starts in the two outer intervals, `B={m,m+1}` for the two
central integer starts, and `C` for the `k−2` half-integer starts in the
outer intervals, leaving half a unit at either end of each outer arm.
The donor is the disjoint Cartesian union
`(A×A) ∪ (B×B) ∪ (B×C) ∪ (C×B)`. Every retained or rejoined item is
one complete unit square. The donor count is `(K+1)²−8`.

Cut `[m+.5,m+1.5]` in each direction and discard any unit crossing either
band (touching an edge alone does not count). Translate the four intact
pieces toward the cut by one unit on each cut axis as appropriate.
Exactly `k²` original units remain; all others are counted as lost **once**.
The open cross of width one accepts both length-`K) bridge banks, but
they use the same central physical unit. Rejoin capacity is therefore
`K+K−1=4m+1`, and the final total is exactly `K²`.

**Matched best controls, not arbitrary poor cuts.** For a one-dimensional
unit excision, Pareto retention counts in `(A,B,C)` are
`(k−1,2,k−3)` and `(k,1,k−2)`. If the band misses B, it must cut at
least one A and one C; if it hits B, at most one B survives.
The maximal tuples are achieved by endpoint and central integer cuts.
For a crop of length K the front is `(k−1,2,k−3)` and
`(k−2,2,k−2)`: an interior crop anchor clips one A at both ends;
offset .5 retains all C. If x/y counts are `(a,b,c),(A,B,C)`, the full
co-keep count is `aA+bB+bC+cB`. Its largest value over arbitrary
independent straight cut locations is `K²−4`; over arbitrary translated
edge crops it is `K²−8`. Thus the rejoin is a true +4/+8 over the best
matched controls for every m. It closes the exact integer grid only; it
does not beat S13.

The integer rules are replayed for m=2..256. Donors, frozen transplant,
best straight and crop, and rejoined layouts at m=2,6,9 all pass pinned
v20 through four parsers, with a shared guarded containing bound for each
matched output quartet. At m=9: 392 donor units; 324 after the planned
cut; best straight 357 / best crop 353; joint bridges give 361. One-axis
labels or junction area cannot receive an extra credit.

## Why the same fixed-quadrant strategy does not transfer below the grid

Keep the four solid corner blocks, but let the new cross width be
`0 < w < 1` and write `a=w/2`. Center coordinates are relative to the
junction. Every possible unit square contains an open radius-.5 disk.
A disk with its center out in an arm is within distance `a<.5` of a
protected corner, so its center must sit in the junction. The distance
to the nearest protected corner there equals
`sqrt((a−|x|)²+(a−|y|)²)`. This distance must be at least .5.
Since `|x|+|y| ≥ a` would give distance at most
`2a−|x|−|y| ≤ a < .5`, the allowable centers all satisfy
`|x|+|y| < a`. Their mutual distance is strictly <1. Thus even allowing
arbitrary bearings and unrestricted bridge-center motion, the
**whole cross accepts at most one real unit**. No candidate can fit
when `w<1/√2` because even the junction origin is too close to a corner.
When `1/√2≤w<1`, a centered 45° unit attains the upper. At `w=1`,
the capacity jumps to `4m+1`. This is a fixed-material geometric
obstruction, not a global square-packing lower bound.

There is also a genuinely distinct joint collision control. At w=.9
two different insertions fit separately, a 3–4–5 bearing with offset
(.025,0), and a 45° bearing with offset (0,.025).
The L1 support radii are .8 and 1/√2, both below the clearance .875.
Both individually pass all four parsers; their common-junction center
distance squared is only 1/800, so their two physical unit squares
cannot coexist. Neither counts as a second independent arm unit.

**General safe retained-material gate.** If the center set allowed for a
radius-.5 disk against all protected originals has a certified
unit-separated-point capacity g, but r protected squares are allowed
to be lifted, any newly enabled center must be within .5 of a lifted
square. Each such neighborhood is enclosed in a 2×2 square in that
tile's frame, splittable into nine rectangles of diameter 2√2/3<1.
It can enable at most nine mutually legal centers. Thus a layout starting
from P protected originals is bounded by `P−r+g+9r = P+g+8r`. Compute
g using the actual retained geometry, and if no such upper is known
do not assume one. For the sub-grid full corners, `g≤1`, so aiming
`K²−d` needs lifting at least `ceil((4m−d)/8)` whole corner units when
this is positive. This conservative budget is a target-selection reject
criterion, not a sufficiency claim or a new numerical scan.

## Replay

From `Co_Kaggle/g9`:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m autoresearch.temp8.dotty_1.ultra_cross_charge.calibrate autoresearch/temp8/dotty_1/ultra_cross_charge
python -m autoresearch.temp8.dotty_1.ultra_cross_charge.audit autoresearch/temp8/dotty_1/ultra_cross_charge
```

All theoretical widths and rational counts apply before numerical padding.
A tiny uniform center dilation gives separate physical v20 controls with
strict nonintersection and certified walls; they are not score offers.

## Archived evidence

From `Co_Kaggle/g9`, with the pinned Submission 13 bytes at `submission_13.csv`, extract `tar -xzf autoresearch/temp8/dotty_1/check_0713/strip-evidence.tar.gz -C autoresearch/temp8`. Archive SHA-256 `cd73f9446d31745551989696533e8f931c91135c1752fb4aed9707f8c6f5382e`. The full strip scan receipt is regenerated rather than stored; digest is pinned in the compact `outcome.json`.
