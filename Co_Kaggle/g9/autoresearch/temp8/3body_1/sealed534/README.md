# A scattered array of sealed S13 boxes cannot improve n534

**At most 533 units fit below side 23.596043116631794 in this model.**
Use the pinned two-column scalar table, treating each listed width as
the exact side of a reserved square containing at most its listed count.
Place any multiset of these boxes anywhere in two dimensions, with sides
parallel to the host and disjoint interiors. Add any number of upright
unit squares outside the boxes. Tangencies are allowed. There is no
diagonal-order, layer, common-phase or separated-row assumption.

This is a theorem about **nominal sealed boxes**. It does not bound the
actual competition problem, certify the rounded scalar widths as true
enclosures, or cover tilted fillers, rotated boxes, trimming a box,
breaking it open or using its unoccupied space. Deleting its contents
without releasing reserved space cannot help. No poses read or generated.

## Why this count

A hypothetical n534 module 0.010 smaller would save about **0.00172428**
over seven unique counts in the [diagonal price](../diagonal_price/README.md)
construction: 534, 581, 630, 681, 734, 789 and 967. In that construction a
module of side k+h containing k²+r has cost k+1, bonus r and fraction h.
For target j²+q take the least possible maximum fraction at cost ≤j+1
and bonus ≥q, counting each target once. The checker recomputes this
table before and after the hypothetical module, including a separate
1+10⁻⁷ width sensitivity. No claimed better module or score. The bound
below covers more general two-dimensional placements than that pricing
rule, including placements of modules with fraction larger than the host's.

## Inputs and exact comparisons

Write C=.596043116631794. Any smaller host embeds in one of side
W=23+δ with 0<δ<C. Drop all 467 entries of side ≥23+C; replace each of
the 263 integer-side choices by at least as many upright tiles within
its footprint. The 270 remaining choices have widths k+h and counts
k²+r, where k,r are positive integers and 1/2<h<1 (minimum h
.525338814630192). The proof retains even the dominated 290, 325 and
362, each replaceable by the next count in no more space.

* **Low** means h<C, independent of δ. For all 43 low choices, 5r≤k,
  with equality at 228 and 404. The n228 fraction is only
  **0.000000000000101** below C. It is low, not a tie.
* **High** means h≥C. For every one of the 227 high choices the checker
  verifies exactly
  `r − k/2 − (k+1/2)(h−C)/(1−C) < 0`.
  The least negative value, at n5, is −555318322773765/807913766736412.

These checks use integer multiples of 10⁻¹⁵ and rational arithmetic.
The exact ledger, not the digits omitted in the original measurements,
is what the statement covers.

## The line charge

Take p uniform in (δ,1) and the 23 vertical lines x=p+j, j=0,…,22.
They are exactly the lines of this unit-pitch phase meeting the host.
Ignore the finitely many phases through a vertical edge. Every upright
filler crosses exactly one line and takes one unit of length there.

A module with horizontal interval [a,a+k+h] meets k or k+1 lines.
Over the entire unit phase circle the extra line occurs on the arc
from a to a+h modulo 1, of length h. Restricting to (δ,1) removes at
most δ of this arc, whatever the offset. Thus its mean line count is
at least `k+max(0,(h−δ)/(1−δ))`. For high modules the extra probability
is at least (h−C)/(1−C), since the ratio decreases with δ.

On one line let H and L count high and low modules crossing it. The
number of fillers there is at most the floor of total free length:

    23 − Σ k − ceil(Σ h − δ).

This is generous even if the free intervals are fragmented. The ceiling
loss is at least **H/2 + max(0,L−1)/2**:

* For L≥1, the argument is strictly greater than (H+L)/2−1.
  Its ceiling is at least floor((H+L)/2), hence at least (H+L−1)/2.
* For L=0 and H≥1, it is strictly greater than (H−1)C, hence
  greater than (H−1)/2. Its ceiling is at least H/2. With neither
  module the loss is zero.

All 78 possible line-count pairs with H+L≤11 are checked as well;
every listed noninteger box has side >2 and W<24. Tangent boundaries
do not spend length twice.

Sum over lines and average over p. High modules pay k+1/2 per incident
line. Subtracting that expected cost from k²+r leaves at most the
strictly negative high expression above. A low module pays at least
k² in its integer part. In addition, the sum of max(0,L−1) across all
lines is at least max(0,Σlow k−23), since each low module crosses at
least k lines. This extra debit is separate from the high charge.

If R is the total low bonus with multiplicity, then Σlow k≥5R. Including
all fillers and boxes, the total is therefore at most

    23² + R − max(0,5R−23)/2.

For integer R≥0 the last two terms peak at 4 (R=4 or 5). Thus 533 is
the cap. A single nominal n533 box of side 23.583782190151972 attains
that count for some host below the threshold; this is not physical
verification of its bytes.

## Replay

From this packet, with the original scalar file or an explicit path:

    sha256sum -c checksums.txt
    python -B check.py ../../s13_scalar_spans_only.csv | cmp - receipt.json

Standard library only. The optional price calculation uses 10⁻²²
integer square-root brackets, rounding each term outward at 10⁻²⁵.
Its rounding interval does not quantify any uncertainty about the
input table or about finding the hypothetical module.
