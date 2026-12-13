# A three-row cut at n490 can return only the 45 squares it removed

At **W = 22.607** keep the 444 squares below and replace the center
ribbon with arbitrary unit squares lying wholly in |v|≤1.5. Each new
square can be either host-upright or turned by 45°. **The sharp count
is 489**, not 490. The four deep triangular pockets at the ends look
large enough, but using them necessarily wastes space at the ribbon
walls. No center lattice or row registration is required for replacements.

This does not cover a different cut, moving the 444, other angles or
placing new squares outside the ribbon. It is an analytical construction
and bound, not a numerical fit, new source file or score improvement.

## A legal count and the payment

Use the host [0,W]² and let d=1/√2. In each corner take the 66 upright
grid squares whose inward indices i,j≥1 satisfy i+j≤12. The unit with
indices i,j occupies [i−1,i] × [j−1,j] in those local coordinates.
Each bank spans 11, and 2·11<W separates adjacent and opposite banks.
The four outer walls are attained.

Take orthonormal coordinates

    u = (x+y−12)d,   v = (y−x)d,   L = 2d(W−12) < 15.00057.

The whole square |u−L/2|≤7.5, |v|≤7.5 is filled by 15×15 aligned unit
tiles. Every point has host-wall margin ≥W/2−15d>.69689. Its inward
coordinate sum at every corner is at least W−15d>12; every bank point
at its own corner has sum ≤12. This and the nonoverlap of each regular
grid prove all pair separations. Total **264+225=489**. Remove the
three middle v-rows, leaving **264+180=444**. The old 45 still fit;
to gain, 46 must return.

## How much can stick out?

A is an axis unit in (u,v), D a diamond of L¹ radius d there. In the
ribbon consider R=[0,L] × [−1.5,1.5]. At its left end the SW bank
includes the rectangles from the origin to tips (i,12−i), i=5,6,7.
For t=(12−2i)d, a host point with u≤−|v−t| is in that rectangle:
substitute x=6+d(u−v), y=6+d(u+v). So the outer depth at v is at
most the distance to the nearest of −2d,0,2d. The NE end has the same
bound with u replaced by L−u. At either end each positive-area
intrusion belongs to just one half, positive or negative v. On the
positive side the trough spans [0,2d]; the small tail [2d,1.5] cannot
be used independently by A (length <1) or D (its outermost point has
v equal to its center, at most 1.5−d). Reflect to handle the others.

Consider positive v on the left. An A protrudes at most d−.5, since its
unit v-interval must fit between two slopes of the trough at that depth.
Its center u is between 1−d and .5 and v between .5 and 2d−.5. A D
protruding distance e has 0<e≤d, center (d−e,v₀), and exterior area
e². The cross-section just outside u=0 gives

    e ≤ v₀ ≤ min(2d−e,1.5−d).

At most one unit can protrude per trough. Two A widths cannot fit. For
two D the center L¹ distance is at most |e₁−e₂|+2d−e₁−e₂<2d. A mixed
pair has |Δu|≤.5, |Δv|≤1 by the center bounds. Yet separation requires

    |Δu|≥.5+d, or |Δv|≥.5+d, or |Δu|+|Δv|≥1+d,

by the four face axes. This also handles tangencies. A shape crossing
the u=0 section cannot straddle a zero-depth tip with positive width
on both sides: its section at every strictly exterior level is connected.

## Wall space lost by a deep D

Suppose e>.49. Put M=1.5−d, b=M−v₀, so 0≤b<.303. At longitudinal
position u=d−e+w for 0<w<d−.011, the top interval of depth

    g(w) = min(b+w, 2d−b−w)

inside R must be empty (endpoints of intervals do not affect area).

* The original D reaches up to v₀+d−w, leaving b+w. For any other D
  centered at (a,z), separation gives |a−(d−e)|≥2d−|z−v₀|. If it
  intersects this line, its top is at most z−d+|z−v₀|+w, at most
  2M−v₀−d+w because z≤M. The remaining gap is ≥2d−b−w.
* An A entering this open interval would have center v in (1−d,1]
  since g≤d. Its v-distance to v₀∈(.49,M] is <.51 and its u-distance
  to d−e is <.5+d−.011. Even their sum is <1+d, violating all three
  mixed alternatives above.

Integrating g from 0 to d gives d²/2+b(d−b) by splitting at d−b.
Truncation costs at most .011d, so at least .25+b(d−b)−.011d of R
is lost. The four possible empty regions are **disjoint**: left and
right regions are within 2d of their respective ends and L>4d;
top and bottom depths are at most d and 2d<3.

Each pocket's exterior area minus this compulsory loss is <.248:

* A: ≤d−.5. D with e≤.49: ≤.49².
* .49<e≤.70: ≤.70²−.25+.011d<.248.
* .70<e≤d: b≥1.5−3d+e>.078 and d−b>.404, giving
  ≤.5−.25−.078·.404+.011d<.248.

Hence all new tiles together occupy at most **3L+4·.248<46** area.
The 45 returned by the original grid are sharp in this two-bearing cut.

## Price and replay

S13 scalar references are 22.604261918861621 at 489 and
22.637029401753537 at 490. This 489 is wider than its own baseline.
A *hypothetical* 490 at 22.607 would be worth .003572925 after nominal
center-transport guard 1+10⁻⁷ across counts 490,535,582,631,682 by
ordinary frames and deletions. The cut provides no such root.
A frame 22→k returns k²−22² upright squares alongside the root.
The scalar calculation checks all k=22…31 and bonuses 1…6; lower
counts already have side k or better. Bounds on square roots at 22
decimal places give outward-rounded savings in units 10⁻²⁵.

    sha256sum -c checksums.txt
    python -B check.py ../../s13_scalar_spans_only.csv | cmp - receipt.json

The standard-library replay verifies the scalar hash, symbolic support
and pair-class budgets, root brackets and area inequalities. The
continuous geometric argument is above. No target layouts are read.
