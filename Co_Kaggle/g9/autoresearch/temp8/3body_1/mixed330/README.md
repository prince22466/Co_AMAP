# The 8×8 and 8×3 diagonal cores send opposite shifts down one row

**Side W = 18.664.** A generated 8×8 core and a **3×3** core with
256 upright fillers attain 329. The proposed upgrade to an 8×8 core and
an **8×3** core cannot reach 330 even if both cores translate freely
and all upright fillers are rebuilt. Each core must be an intact
rectangle tiled with touching unit squares at 45°. Either direction
of the 8×3 long side is allowed. No claim for more tilted fillers,
other bearings, broken cores, or general n330. The two configurations
are different; 329 is **not** asserted attainable with the mixed cores.

S13 spans are 18.649198436626037 at 329 and 18.687652888279107 at 330.
Our 329 is wider. Dilation of centers about the outer box center by
1.00000001, leaving tile sizes unchanged, bounds the new side by
18.66400018664, adding at least 10⁻⁸ pair and 5·10⁻⁹ wall separation
in unit normals against the enlarged box. A **hypothetical** 330 at
that width would save .001301 to .001303 directly. This is guard
arithmetic only: the failure proof is at W, not the enlarged width.
No source positions, fitting, parser check, lift or score change.

## Full 329 control, both seams paid

Write h=.664, d=1/√2, R=8d and r=3d. A corner Tk consists of upright
cells at inward nonnegative integer offsets i,j with i+j<k.

* In [0,12+h]² center an 8×8 tilted square, with a T6 at each
  corner. The minimum inward coordinate sum on the solid is
  12+h−R>7, clearing all 84 corner cells. Count 148.
* In [13,W]² use local coordinates. Center a 3×3 tilted square at
  (2.5+h/2,3+h/2). Use T3 at both bottom corners and T2 at both
  top corners. Omit only the southwest cell at offsets (2,0).
  Minimum inward sums are 5.5+h−r>4 at bottom and 4.5+h−r>3
  at top. Count 9+17=26.
* Use labels 0≤i,j≤17 not both below 12 and not both at least 13.
  If i≥12 and j<13 place an upright lower-left at (i+h,j),
  otherwise (i,j+h). This supplies 155. The first class clears the
  modules to the right and below; the second clears them above and
  to the left. An interior collision between classes would need the
  second label weakly right and weakly down from the first, which
  would make it first-class too.

Exact signs in the basis (1,d) check all 53,956 pairs and 1,316 walls,
including between modules and fillers.

## Upgrade: 242 exterior uprights would force phase saturation

Now take an 8×8 solid A and 8×3 solid B in [0,W]². In coordinates
S=x+y and D=x−y the projected radii are R,R for A and R,r in either
order for B. Assume 330 units; extras could be discarded. The remaining
330−64−24=242 units are upright. Use generic phases α,β∈(h,1);
the markers (i+α,j+β), 0≤i,j≤17, number 324. Exclude phases putting
a marker on any edge. Each upright takes exactly one marker.

Inside a solid the integer labels i+j and i−j lie in intervals about
its projected center minus α+β and α−β respectively, and must have
the same parity. Conversely every such parity match is in the box by
containment of the solid. A long interval holds 11 or 12 integers; a
short one holds 4 or 5. Thus A costs at least 60 markers (11 by 11
with opposite-parity middle integers); B costs at least 22 (11 by 4).
These exhaust 324−242. Every generic phase therefore has exactly these
minimal runs. At a long projection the center must stay within 6−R of
an integer; at a short one within 2.5−r of a half-integer. These bands
are disjoint. Density and connectedness of the phase domain hold each
run fixed throughout. Each projection of the phases has half-range 1−h.

Consequently, if the two fixed run midpoints are M,N, then the actual
center projections equal

    S = M+1+h+error,    D = N+error.

Each long error is ≤e=5+h−R<.007146 in absolute value, and each
short error ≤f=1.5+h−r<.04268. A's midpoint pair P,Q consists of
opposite-parity integers. For B write M,N; one is integer and one
half-integer. The upright labels are fixed too: increasing α cannot
increase any upright's i, yet their sum stays constant since both core
label sets are fixed; similarly for β. Taking phase limits gives each
upright lower-left (i+u,j+v) with 0≤u,v≤h. In a consecutive run of
uprights in one label row, u is nondecreasing left to right, because
they straddle the same marker line and require unit horizontal spacing.

## The common row is compulsory

Write nominal indices of the centers (subtracting h/2 on both axes) as

    A: a=(P+1+Q)/2, b=(P+1−Q)/2;
    B: x=(M+1+N)/2, y=(M+1−N)/2.

True centers add h/2 to both coordinates and then errors ≤e for A,
≤(e+f)/2 for B. A has integral indices 6…12 by wall clearance R.
B has odd-quarter indices in [3.75,14.25] by wall clearance (R+r)/2.
By reflecting and swapping axes arrange dx=x−a≥dy=y−b≥0. Thus
dx≤8.25, dy≥.25. Nominal S displacement is M−P=dx+dy, and D
displacement N−Q=dx−dy≤8.

The solids must separate on S or D. A long-long separation requires
nominal displacement ≥12 (integer ≥2R−2e); long-short requires ≥8.5
(half-integer ≥R+r−e−f>7.5). Hence only S can separate. Let m be
5 or 1.5 according as B's S projection is long or short, and n the
other value. B's smallest S label S₀=M−m is at least P+7 in both cases.
Write D₀=N−n.

B's occupied marker rows run through all integers from ceil(y−3.75)
to floor(y+2.75): subtract its two label intervals and retain even
differences 2j. Choose j=max(b,ceil(y−3.75)), which belongs to this
range and lies in [b,b+5]. A's markers end before i₀=P+6−j on that
row. The first B marker has column l≥S₀−j≥i₀+1. Therefore all columns
i₀…l−1 are upright, even when the run consists of a single cell.

## Incompatible horizontal shifts

At i₀ the labels add to P+6, and the difference is Q+5−2(j−b).
The x,y labels lie in [a,a+5],[b,b+5], so both coordinate projections
intersect the solid's projections: 5+h<h/2−e+R and h/2+e<1.
The D projection also intersects since 5+h−1<R−e. Separation must
be in S on the high side. Thus P+6+u+v≥P+1+h−e+R, giving

    u≥R−e−5>.649.

At l−1 the B marker (l,j) is in the same row; y cannot separate.
The upright is to the left on x, S and D in the sense that it cannot
separate on their high sides: the marker itself exceeds the upright's
minimum in all three (use 2h−1<2h and h−2<h−1). Write

    z=max(5+e−R, 1.5+f−r)<−.578.

B's lower S and D supports are at most S₀+1+h+z and D₀+z,
respectively. Since l+j≥S₀ and l−j≥D₀, there are three possible
low-side separations:

* S: l+j+1+u+v≤S₀+1+h+z, hence u≤h+z.
* D: l−j+u−v≤D₀+z, hence u≤h+z.
* x: l+u≤(S₀+D₀+1+h+2z)/2, hence u≤(1+h+2z)/2.

Even the largest allowance is **u<.254**. Nondecreasing offsets cannot
begin above .649 and finish below .254. This is an obstruction to a
common upright exterior, not merely a bounding-box overlap.

## Replay

Run `sha256sum -c checksums.txt` and
`python3 -B check.py ../../s13_scalar_spans_only.csv | cmp - receipt.json`.
Without the scalar argument the same geometric checks run independently.
The checker verifies the control, outward rational radical bounds and
price inequalities; the continuous arguments are supplied above.
