# n487 screen: the three rooms pay eight real conflicts

This fixed inventory holds **481** at W=19+5/√2, six short. A nominal
count is not a packing. No poses were read, optimized or exported.

Let d=1/√2, B=5+5d, W=B+14. Put three B-square rooms with lower-lefts
(o,o), o=0,7,14. Each has a centered 5×5 block at 45° and a four-level
stair of 4+3+2+1 upright units at each corner. One wing is [0,7]×[B,W]
and [7,14]×[7+B,W], tiled with ordinary unit cells. Transpose for the
other wing. Nominal stock is 3×65+2×147=489.

At each joint o=0 or 7, index the four nearest cells of the southwest
room's northeast corner by inward depths i,j=0,1. Do likewise for
the northeast room's southwest corner with k,l. In x their intervals
are [o+B−1−i,o+B−i] and [o+7+k,o+8+k]. Their interiors overlap iff
i+k≤1. With j+l≤1 too, this gives nine edges per joint. Taking
(k,l)=(1−i,1−j) matches four disjoint pairs, and the two matchings
use distinct cells (opposite corners of the middle room). Thus at
least eight cells must go if nothing is moved. Drop the southwest
room's four matched cells at each joint. The checker verifies no
other conflicts and tests all remaining 481 units against the walls
and one another. This proves the exact best subset for these positions
only, not a general upper bound. No relaxed free-set count was used.

Replay with Python 3 and assertions:

    sha256sum -c SHA256SUMS && python check.py | cmp - receipt.json

The code uses doubled coordinates a+b/√2 and exact signs on x,y,x+y,x−y,
covering every edge normal present. The receipt gives the actual matching;
a bank label is (bank,o,high-x,high-y,inward-x,inward-y).
