# Six units fit the boundary; a single interlock cannot complete 30

**No score offer.** An end replacement shortens a 1.91-high strip by
3√2−4 at unchanged count. It brings six units below the proposed side
5.98 (S13 n30: grid fallback 6). But **any** remaining 24 units would
need at least two distinct incursions into the strip. One must penetrate
deeper than 0.5010678 and another deeper than 0.024. This does not rule
out all 30-unit packings or establish that a two-hook solution exists.

## The exact local exchange

Put H=1.91, W=5.98, R=W−H=4.07, r=1/√2. A 45° unit is a diamond
of L1 radius r. Alternate bottom- and top-tangent units in a horizontal
chain of m≥3. Permit contact but not interior overlap.

* Control: all diamonds. Horizontal pitch g=2√2−H makes each adjacent
  pair's center L1 distance g+H−2r=2r. Width √2+(m−1)g.
* Replace only the first and last units with upright end shoes, preserving
  the alternation. Give the two end links horizontal pitch f=1.5+√2−H.
  The mixed neighbors have L1 center distance f+H−.5−r=1+r: their
  projection intervals on the signed diagonal do not overlap in their
  interiors. All other adjacent pairs are unchanged. In either construction
  any two nonneighbors differ horizontally by ≥2g>√2; full horizontal
  projection alone clears them. The end diamonds do not protrude outside
  the shoes since f+.5>r. New width 1+2f+(m−3)g.

The difference is exactly **3√2−4** for every m. At m=6, the two widths
are 6.00634919 and 5.76370850. Both heights are H. These are geometric
statements, not serialized candidates or metric passes.

**One local hook really fits.** Put the low shoe on the left in [0,1]².
An upright with x interval [0,1] enters downward from y=H by p∈[0,1],
so its bottom is H−p. It must clear the shoe (p≤H−1). The next diamond
has center x=.5+f and top y=H. Down to its equator (p≤r) its leftmost
x within the entrant is .5+f−p, so clearance is equivalent to p≤f−.5.
For p≥r the equator already blocks it. Later units are farther right.
Thus precisely **0≤p≤√2−.91≈.50421356** is possible at this alignment.
The example p=.502 exceeds the first necessary depth below and leaves
more than .0022135 horizontal clearance from the neighbor. It is not
proof that the other 23 can follow.

## Joint chord bound for a rectangle, all bearings

In [0,W]×[0,C], use horizontal lines y=jh for j=1,…,4, h=C/5, and
vertical lines x=jv for j=1,…,5, v=W/6=299/300. Use **exactly these
interior lines**, not a generic shift, which could introduce an extra
line. Count lengths through *open tile interiors* so contacts cannot
double-count a segment. On each line they sum to at most the host length.
The combined budget is therefore 4W+5C.

For a unit fold its bearing into [0,π/4], with c=cos θ, s=sin θ,
w=c+s. The **same** c,s apply to both directions, by square symmetry.
For s>0 a line at offset |t|<w/2 from its center cuts length

    min(1/c, (w/2−|t|)/(cs)).

Indeed, in an axis section the two pairs of parallel faces give intervals
of lengths 1/c and 1/s whose midpoints differ by |t|/(cs). Outside the
support the length is zero, including any vertex tangency.

Take either pitch z∈[√2/2,1). The projected width w≥1>z guarantees a
positive chord. At most two are positive since w≤2z. A tilted tile has
zero-length intersection with any coincident box-end level, at most
a vertex, so counting only interior lines loses nothing. With one positive
chord, |t|≤z−w/2 (otherwise the neighboring level is also interior).
With two, the offsets straddle zero, since two on one side would put
the farther at ≥z≥w/2. Their absolute offsets sum to z. Consequently,
if any chord reaches the plateau its charge is at least 1/c; otherwise
the taper sum is at least (w−z)/(cs). An axis-aligned unit contributes
≥1 in each direction since an open unit interval contains an interior
level when z<1, even if a different level coincides with a side.

**First depth.** Define penetration p=max(0,H−bottom) and order the
24 non-strip units by decreasing p. If the deepest satisfies
p≤5(√2−.5)−R=5√2−6.57, all 24 fit in a translated rectangle of
height C=R+p. Then h≤√2−.5≤w−cs (minimize w−(w²−1)/2 on [1,√2]).
Each unit contributes at least one horizontally, but 4W=23.92<24.

**Second depth.** Take C=4.07 or 4.094; then h≤v. Each unit's total
charge is strictly greater than q=1.93, as follows:

1. Two plateau bounds give ≥2/c≥2. The axis case gives ≥2 too.
2. Two taper bounds give at least 2(2w−h−v)/(w²−1). Subtracting q
   and clearing the positive denominator gives
   4w−2(h+v)−q(w²−1). This concave quadratic is positive at both
   endpoints w=1 and w=√2 for both heights.
3. For one of each take the worse taper pitch v. Since w>1 and v<1,

       1/c + 2(w−v)/(w²−1) > 1/c + 2/(w+1)
         ≥ 1 + s²/2 + 1/(1+s/2−s²/4)
         ≥ 1.99 − .405s + .7025s² > 1.93.

   Here c≤1−s²/2 and 1/c≥1+s²/2. The reciprocal is bounded below
   by the tangent 1/z≥1.8−.81z for z>0. The final quadratic minus
   1.93 is positive because 4·.06·.7025−.405²=183/40000>0.

In either rectangle, 23 units would require **strictly more than 44.39**.
The actual line budgets are 44.27 and 44.39, respectively. So at most
22 whole units fit, irrespective of placement or orientation. If the
second-deepest penetration were ≤.024, discarding the deepest unit would
leave 23 in height 4.094, a contradiction. No claim that 22 is attainable.

## Replay

From this directory, `python check.py | cmp - receipt.json` rechecks
the scalar inequalities by rational bounds, including the endpoint signs
and discriminant. `python check.py ../../.. | cmp - receipt.json` also
checks the pinned prior n30 scalar receipt, not any pose files. Standard
library only. The proof uses the displayed geometric and chord identities;
no optimizer or fresh packing is needed.
