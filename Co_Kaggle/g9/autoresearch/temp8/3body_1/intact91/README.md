# The n91 ten-run inventory cannot shrink below 10

**Question.** Retain nine straight runs of ten edge-to-edge unit squares
and one independent unit. Can any translations and rotations get all
91 inside a smaller square? At width 10 the answer is trivially yes
for the inventory: use nine full rows of ten and one unit on the last
row. At **every W<10 the nine intact runs themselves cannot fit**.
A shared orthogonal frame permits at most seven runs. Even completely
independent run angles permit at most eight. These are upper bounds,
not witnesses. A bent, gapped or split run need not fill a 10×1 rectangle
and is **outside** this proof. No unrestricted n91 bound is claimed.

The scalar preflight at W=9.978 compared with S13: 89 fit at
9.9497474683, 90 at 9.9940387666, and 91 at 10. A hypothetical 91 at
9.978001 would save about .005787 combined across 90, 91 and a unit
frame to 110. This is not a score change. Neither producing a layout
nor polishing the intact runs is warranted.

## 1. Run projections

Center the container at the origin. Fold a run's long-axis angle into
α∈[0,π/4], write c=cos α, s=sin α, g=c+s and d=1/√2. In the
horizontal, positive-slope case the long and short unit vectors are
u=(c,s), v=(−s,c). For center C=(X,Y), the walls require

    2|X| ≤ W−10c−s,      2|Y| ≤ W−10s−c.
    2|u·C| ≤ Wg−10−2cs,  2|v·C| ≤ Wg−1−20cs.

The second line follows by triangle inequalities. Other folds use
reflections and axis exchange. Since 10c+s<10, the half-angle
substitution gives tan(α/2)>1/10. Consequently α>α₀=2 atan(1/10),
with (cos α₀,sin α₀)=(99,20)/101 and g>g₀=119/101. There are no
horizontal or vertical zero-slope exceptions.

**Shared frame.** A perpendicular pair's center differences along
each common axis are bounded by the sum of the two radii in line 2,
Wg−5.5g²<5; the quadratic decreases for g≥1. They would overlap.
All runs are therefore parallel. Their longitudinal center spread
is at most Wg−10−2cs<10, so each consecutive pair in transverse order
needs transverse spacing at least 1. Their count is at most

    Wg−20cs < 10g₀−10(g₀²−1) < 8,

using 2cs=g²−1 and monotone decrease. The loose unit cannot help.

## 2. Arbitrary angles, all slopes of one sign

Reflect to make all slopes positive. In this section c,s may be
interchanged individually, so u=(c,s) is the actual first-quadrant
orientation. The wall inequalities are unchanged with these labels.
Cut by X+Y=0. In the diagonal normal coordinate the center offset is
at most (2W−11g)/(2√2). Adding the projected half-thickness
|c−s|/(2√2) gives less than the projected half-length 5g/√2,
since 2W+1<21g. Thus the cut traverses each run between its long
edges, not the end caps.

Along the line, in direction (−1,1)/√2, the chord has length
ℓ=√2/g and midpoint z=ℓ(v·C). By §1,

    1 ≤ ℓ < L=√2/g₀,
    |z| ≤ R(ℓ) = W/√2 − 10/ℓ + (9/2)ℓ.

The disjoint chord interiors occupy a common interval of length at
most 2R(L)+L<9.49. Suppose there are nine chords, ordered along
the cut. For two of them enclosing j other chords with mean length b
of the **two outside chords**, their midpoint distance is at least
j+b. Since R is increasing and concave, this distance is at most
2R(b). Hence

    8b²+(10√2−j)b−20 > 0.

For the first and last (j=7) this forces b>1.19. For the second and
eighth (j=5) it forces b>1.10. The five others each use at least 1,
requiring more than 5+2(1.19+1.10)=9.58, a contradiction.

## 3. Opposite slopes cannot be on opposite folds

A horizontal-folded run has |slope|≤1 and a vertical-folded run has
|slope|≥1. A diagonal may be assigned either fold. For a putative
opposite-sign pair on opposite folds, reflect if needed so that the
horizontal run uses u,v as in §1. The vertical run has axes
(−t,q),(q,t) where q=cos β,t=sin β and α₀<β≤π/4.
Write K=cq+st=cos(α−β) and M=max(ct,sq).

A separating axis must be one of the four face normals. For the first
run, the largest possible absolute center projection minus the required
sum of half-supports on u and v is bounded above respectively by

    u: Wg−10−cs−10M−K,
    v: Wg−1−10cs−10K−M.

Indeed, besides the first center bounds in §1 use the second center
bounds 2|X₂|≤W−10t−q, 2|Y₂|≤W−10q−t. The required supports are
5+5|sq−ct|+K/2 on u and 1/2+5K+|sq−ct|/2 on v. Combining terms
uses ct+sq+|ct−sq|=2M.

* On u, M≥sq≥sd, so the bound is below
  10(c−1)+10s(1−d)−K ≤ 10(√(1+(1−d)²)−1)−K < 0,
  by Cauchy and K≥d.
* On v, Wg−1−10cs < 9−5(g₀−1)² < 8.85.
  Put Δ=|α−β|≤π/4−α₀. Since M≥sin Δ,
  10K+M≥10 cos Δ+sin Δ. This concave function has minimum at an
  endpoint, either 10 or 1269/(101√2); both exceed 8.88.

A quarter turn and exchange of the runs gives the same inequalities
with α and β swapped for the other two axes. This rules out separation.

## 4. Arbitrary angles, both signs present

By §3 every pair of opposite signs must have the same fold. Fixing
one run of each sign shows that **all** runs then share the fold.
Exchange axes if necessary to make it horizontal. The line X=0 cuts
each run through both long edges: (W−10c−s)/2+s/2 < 5c since W<20c.
Each chord has length 1/c≥1. Its midpoint has absolute height at most
(Wg−1−20cs)/(2c) by §1, also valid under reflection for negative
slopes. Including both half-chord endpoints, all such chords lie in
a common symmetric interval of length bounded by the maximum of

    10(1+s/√(1−s²)) − 20s,    20/101 ≤ s ≤ d.

This function is convex; its endpoint values are both below 9.
Thus nine disjoint chord interiors cannot fit. Together with §2
this handles all independent angles.

## Replay

    sha256sum -c SHA256SUMS && python check.py | cmp - receipt.json
    python check.py ../../../s13_scalar_spans_only.csv | cmp - receipt.json

The standard-library replay verifies the scalar constants and strict
arithmetic margins with rational bounds. The second command optionally
checks the scalar input and all possible frame/crop indices. The
continuous argument is above. No target positions or fit were used.
