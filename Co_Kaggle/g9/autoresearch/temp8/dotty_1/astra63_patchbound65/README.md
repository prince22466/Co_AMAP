# n65: circular phase debt across four independent short patches

**Scoped negative.** At W ≤ 8.530534 (rounded out from 8.530533905932745),
the family below fits at most **63** unit squares. No assertion for
unrestricted n65. Independent choices of the four hands, bearings within
guards, and continuous positions are included. No 5×5 core or two-slab
assumption. The positive matched constructions reach **61**; 63 is an
upper bound, not a witness. This is not a score change.

## Why this test

An isolated cardinal channel can pay eight real new squares. A real 33-role
host can surround it. Four rotated copies of those eight do not even
overlap one another. But the apparent 33 + 4×8 = 65 counts an incompatible
boundary state four times. Each of the four isolated 41 checks uses a
*different rotation of the host*. In a single shared host, 12 cross-pairs
fail. The worst SAT shortfall exceeds .56418. The general proof is not
that particular placement failure: it lets **all** the offered occupants
rearrange freely, forgets several blocking contacts, and still shows the
boundary state cannot close.

## Scope, centered coordinates; all labels carry full unit material

* One centered 45° key, and six canonical uprights per corner: in the NE,
  (3.765267−i,3.765267−j) for i,j≥0 integers, i+j≤2. Quarter-turn these.
* In sector k, pick independent d in [−.4,.4], t in [−.2,.2], and a
  hand σ in {+1,−1}. First use D=σd and
  r=min(.8+√.5,(.5+.8√.5−.1D)/.7).
  Set A=((r+D)/2,(r−D)/2), B=A+(.8−.6t,.6+.8t), both at +atan(3/4).
  For σ negative reflect the pair by swapping x and y, negating the
  folded bearing. Then rotate by k quarter-turns. In the unturned
  placement the signed A.x−A.y is **d**, for either hand.
* These 33 roles may EACH independently shift ±.0005 per center
  coordinate and spin ±.0005 radians. The rest are additional unit
  squares with entirely arbitrary centers, any inventory, independently
  within .0005 radians of axial or ±atan(3/4) modulo a quarter turn.
  The centered box has side ≤8.530534; the anchors are measured from
  this reference, not scaled inward with smaller widths.

Therefore a success at 65 retaining all 33 roles needs **at least two**
more units outside this angular menu, or it must break the held chart.
Indeed remove any such outside-menu extras before applying the bound.
Neither requirement asserts feasibility.

## The paired channel test

Turn a cardinal wedge to x≥|y|. Assign boundary ties arbitrarily. This
wedge sees its upper arm k and lower arm k−1. For the upper bound,
ignore the other two arms entirely and allow the two neighboring
patches to choose their d,t independently. Test all hands ++,+−,−+;
the −− case is ++ after reflection across the x axis, replacing
(d,h) by (−h,−d) with h=d[k−1]. This preserves the grade-order test.

Use three phase grades low [−.4,−.1), middle [−.1,.1], high (.1,.4].
Proof boxes are closed, so both assignments at the two shared endpoints
are harmless. For every combination of hand and adjacent d,h:

1. No wedge can pay nine. Cover d and h by the two half-ranges each.
2. Unless grade(d) < grade(h), no wedge can pay eight. Split [−.4,.4]
   into eight equal bins and check all 43 non-decreasing grade pairs.
   Both t ranges remain **full** in each test.
3. All 141 negative boxes pass. There is also one positive eight-seat
   box checked not to be rejected, with a matching physical witness.

Consequently any payment of eight forces a strict drop in the shared
three-level phase. At most two such drops occur in a circular word
of length four. Equivalently, of 81 grade words, 3 give cap 61,
48 give 62, and 30 give 63. The bound is 33+30 = 63. No argument
here depends on independently summing two intersecting pockets, or
on a scalar minimum chord.

## Integer verifier, no optimizer or sample-as-proof

`patch.cpp` uses coordinates scaled by 10^6 and closed boxes. The two
endpoints of each interval suffice for A.x and A.y because they vary
monotonically in opposite directions. The integer r expression rounds
at most 2 microunits from truth (use .70710678<√.5<.70710679). Five
extra microunits cover all center arithmetic including midpoint and
half-width divisions. The B.t terms have exact integer endpoints. Hulls
can only relax within-sector correlations.

Every spin-guarded unit contains a square at the registered bearing,
same center and side .9995, since .9995(1+.0005)<1. Keep the nominal
normals (5,0), (0,5), (4,3), (−3,4), (4,−3), (3,4), (1,1), (−1,1).
A projection on n of an inscribed square has half-width .9995 times
the sum of absolute dots with its two unit basis vectors, divided by
two. Divide by 5 exactly or use .707106 as a *lower* bound on 1/√2;
threshold sums round down. Two disjoint squares must separate along
one signed axis of the two rectangles. For a given pair of center
boxes, keep every signed normal that could meet its required threshold.
If none remain, the pair is impossible. If only one remains, use it
to tighten projections, rounding out; if several remain, leave them
all available. Omitted constraints and incomplete propagation relax
the computation. C++ integer checks trap signed arithmetic overflow.

The continuous center cover is by .08×.08 closed cells intersected
with the box and wedge constraints; no point samples. For each of the
three menu types keep all cells surviving the held-neighbor tests.
One cell cannot contain two centers because its diameter is <1.
Represent each cell/type by a vertex; edge means at least one signed
normal is still possible. Any legal set must form a clique. Greedy
color classes group only mutually incompatible vertices, so an upper
bound is the number of colors. In descending color order, try each
candidate as highest occupied color, retaining all lower-color
neighbors. Recheck forced interval contacts upon simultaneous selection.
Pruning rejects only impossible selections. Each legal clique has a
highest occupied color and remains on at least one branch. Exact
negative sweeps finish without a timeout, node cutoff, or LP status.

## Reproduction and calibrations

From Co_Kaggle/g9, with g++, pinned v20 and the prior astra63_recoverbound298
interval verifier:

```
python -B autoresearch/temp8/dotty_1/astra63_patchbound65/replay.py /tmp/check65.json
cmp /tmp/check65.json autoresearch/temp8/dotty_1/astra63_patchbound65/proof.json
```

The checker pins S13 and v20, runs all true pairs and walls, and checks
decimal, Python float repr, pandas default and pandas round-trip. No
external layouts. Owned n65 reads 8.5355339059327448. Calibrations are
constructed at 8.53050 and centers padded by 1.0000003:

* Two distinct paid 61s at 8.53050225915, including mixed signs +−+−
  with d=(−.2,0,−.19,.01), t=(.02,−.015,.01,−.02). The all-positive
  asymmetric control lies entirely in the lowest grade, attaining
  **its** cap 61.
* The eight-seat positive uses d=(−.4,−.4,.15,.4), t=0, all positive,
  paying the full east wedge after the high→low phase drop. The
  separate 33 and 32 sets and the four local 41s pass. The 65 decoy
  fails only on joining the host to all copies; coordinates are
  explicit in replay.py, not inferred from relaxed boxes.

One local worker, deterministic (seed none). Final regeneration took
9.66 process CPU seconds including checked compilation; peak 107,576
KiB, 209,449 negative search nodes. Earlier exploratory screens and
the single-wedge fixture search are not used to certify any upper.
Rows in proof.json sweep: upper hand, lower hand, attempted payment,
d and h midpoints, common half-range (microunits), surviving cells,
relaxation flag, nodes, terminal cliques. Only the last positive has
flag 1. SHA256 9854dc68022e20e7e8a8baaffaa1e84bd326585259fb50b31876edcf47b1991b.

