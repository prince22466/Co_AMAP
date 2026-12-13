# Two opposite corner keys: 9→17→27 vs 9→16→25

Only the exact synthetic triplet below. No n694 coordinates were
read and neither larger lift is offered. The final control 5+1/√2
matches an existing formula width, not a new incumbent.

Let d=1/√2. In [0,3+d]² put upright lower-lefts in three rows:

    (d,d)      (1+d,0)   (2+d,0)
    (0,1+d)    (1+d,1)   (2+d,1)
    (0,2+d)    (1,2+d)   (2,2)

Write L=k+h, k≥3 and d≤h<1. The SW frame translates the core
by (1,1) and adds a corner unit [0,1]² plus k upright squares
at lower-lefts (1+d+j,0), j=0,…,k−1, and their transposes. One more
unit is the 45° square with center (1+d/2,1+d/2) and L1 radius d.
The added uprights reach only k+1+d and meet the donor along exterior
walls. Their nearest L1 distances to the key center are at least d.
The key is allowed precisely if its interior does not meet the old
donor interior, equivalently test the donor's SW aperture at center
(d/2,d/2), L1 radius d in original coordinates.

For the next frame leave the first assembly in place and reflect
the k+1 recipe in both coordinates about (L+2)/2. Its key tests
the original donor's NE aperture: these two walls were not extended
on the first step. Each new upright lies beyond L+1 in one coordinate.
Each new key coordinate is ≥L+1−3d/2>1, hence it clears every old
frame upright, which lies below 1 in at least one coordinate; it
also clears the old key, whose coordinates are ≤1+3d/2, since L>3d.
For the matched ordinary control use no key and start each arm at 1.
Both arms in the synthetic 9-square donor have been checked exactly
with all pairs, not just endpoint tests.

A flush full row of k upright units on **any** one wall would block
this opposite pair: measure from the keyed end of that wall in donor
coordinates. The first upright starts at t∈[0,h]. At depth d/2 the
key's interior extends to 3d/2>1>h, hitting that upright strictly.
A single flush corner square also blocks that key. These are vetoes
for this specified registration only. The n694 side 26.812185874365575
alone gives no aperture certificate. Its hypothetical 748/804 savings
of about .000710 combined would require both actual apertures and
full guarded parser tests. Neither was attempted.

    python3 -B check.py | cmp - receipt.txt

Exact arithmetic in Z[d]/2. For each native unit axis the upright
and 45° half-supports are 1/2 and d. For the unnormalized diagonal
axes (1,±1) they are 1 and d. All wall, same-type and cross-type
separations allow tangency; no floating or production poses.
