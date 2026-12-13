# n197: datum-independent upright debit of a diagonal chain

At outer side **14.531**, any translated exact 18-tile diagonal train
of the form found in the pinned n201 source blocks at least **25**
sites in a suitably phased 14×14 array of markers. Thus at most 171
other squares can be upright, and **at least eight additional
nonuprights** are necessary to reach 197. Allowing every train center
its own ±.020 x and y and each angle its own ±.010 radians still
requires **seven additional nonuprights**. These are counts outside
the retained train, not a global bound on a 197-square packing.
A construction retyping enough material or changing the diagonal
topology is not covered.

| Consecutive train roles | Exact debit | Debit with ±.020 xy, ±.010 rad | Debit with ±.050 xy, ±.010 rad |
|---:|---:|---:|---:|
| 14 | 19 | 17 | 15 |
| 15 | 21 | 19 | 16 |
| 16 | 22 | 20 | 17 |
| 17 | 24 | 22 | 18 |
| 18 | 25 | 24 | 19 |

No center coordinates from another file are used in the theorem.
Train positions are origin + j·(1/√2,1/√2), plus the stated guard
independently per center. Reflections, rotations by a right angle, and
arbitrary origins satisfying the wall condition are allowed. The
calculation retains only wall requirements on the first and last
tile, so it remains valid when arbitrary motion otherwise invalidates
some nominal trains, rather than assuming one exact alignment.
For gapped trains, let the span run from the first to last occupied
nominal position. Within spans up to 18, each missing position can
subtract at most two of the counted marks. This gives bounds for
every pattern with at least 14 occupied roles and span at most 18:
for 14 through 18 held roles respectively, the exact train needs
at least 4/5/6/7/8 extra nonuprights, and the ±.020/±.010 guard
needs 3/4/5/6/7. This includes arbitrary missing internal positions.

## Counting and exact certificate

In a box of side W≤14.531, any open interval of length one that avoids
being exactly aligned with the endpoints of the marker gaps has some
mark in one of 14 positions x=a+j, j=0,…,13, when W−14<a<1. The
first and last boundary gaps are both less than one. Choose a and b
independently. Every axis-aligned unit then contains an interior grid
mark; no two legal units can share an interior mark. Phase choices
only certify marks strictly within diamonds and strictly within the
wall phase interval, so use an arbitrarily small generic phase change
to avoid the finitely many exact alignments with upright edges. Thus
each counted distinct mark within the train lowers the upper bound
for upright units from 196 by one. Additional nonuprights are allowed
and need not obey a marker condition.

Use integer coordinates with scale 10¹². The enclosures R<1/√2<U
are checked by exact squaring. For a fixed axis mark, the maximum
coordinate difference over a box of possible origins and [R,U] times
the index is attained at an endpoint. Add the absolute upper x and
y differences. A mark with sum strictly less than
floor(R/(1+angle))-2·epsilon (in integer units) stays strictly
inside: the center motion adds at most 2·epsilon to the L1 norm,
and rotation by ±angle has L1 norm at most 1+angle. Using a fixed
phase pair for an entire origin cell is conservative; taking the
best certified phase pair cannot remove a valid packing. Even for a
possibly unrealizable origin there is no need to test physical
compatibility: any true packing has disjoint diamond interiors, so
counted marks are distinct. One slot supplies at most two certified
marks, because a trio of integer grid sites has a pair of L1
distance ≥2 but the inner diamond's diameter is <2. Therefore missing
interior positions cost at most 2 each. All operations determining the
certificate are signed 64-bit safe or use Python exact integers.
Binary subdivisions cover the full square of possible origins,
using closed children; an unresolved leaf fails the replay.

## Wider hard control and reproduction

The pinned S13 n201 at 14.707106781186561 has 183 literal upright
units and 18 spaced 45° units; these train center differences
agree with j/√2 to within 2e−12. A padding-only shadow preserves
all 201 counts, checks all 20,100 pairs and every wall with directed
trigonometric intervals, and passes the four pinned v20 routes at
14.707109522607913. It is intentionally wider than the target and
isn't an S13 gain. No n197 coordinates are input, and no score offer
or submission is made.

From `Co_Kaggle/g9`:

    P=autoresearch.temp8.dotty_1.astra63_mark197
    D=autoresearch/temp8/dotty_1/astra63_mark197
    OPENBLAS_NUM_THREADS=1 python -B -m "$P.mark" > /tmp/mark197.json
    cmp /tmp/mark197.json "$D/receipt.json"
    OPENBLAS_NUM_THREADS=1 python -B -m "$P.control" > /tmp/control197.json
    cmp /tmp/control197.json "$D/control.json"
