# n52 | rational fork with opposite upper teeth

**A real shoulder gain, no count gain.** Anti-diagonal reflection opens one
extra upright shoulder. Its return bridge loses exactly one seat. The new
fork physically retains 50, same as a same-sign control, not a 51 or 52.
Two 36-anchor capacity checks also cap both charts at 50 with the rest of
the positions and bearings unrestricted. No fit or score offer.

From Co_Kaggle/g9 run `python -B -m autoresearch.temp8.dotty_1.astra63_fork52.run`. Single process.
Rebuilds all hard coordinates, all-pairs checks, reader receipts, coverage,
and the angle-consistency falsifier. Reads coordinates only for owned n50;
n52's width 7.7071067811865532 is a scalar reference.

## Assembly

Normalize n50 at L=7.571428571428577 to the lower left. At nominal
C=7.702101 (gate 7.7021067811865532), remount the four corner banks to
the new walls, omitting donor shoulders #16 and #43. Keep these 32
uprights, regenerate twelve tilted teeth, and rebuild the junction.
The unrepaid roles were #16,#43,#23–26: **eight** full returns needed,
six merely preserve 50.

Work in the orthonormal directions e=(cos t,sin t), f=(−sin t,cos t);
write c=cos t, s=sin t, h=(1+c+s)/2. Put the #21-replacement at Ue+Vf:

    U=1.5(c+s)+h+1                  V=−(C−3.5)s+1.5c+h+1

This pays the chains (#4 → #18 → #21) and (new SE shoulder → #22 →
#21). In the same e,f frame, the offsets for #17–22 relative to #21
are (−1.19,.9), (−1,−.1), (−1,−1.1), (−.19,1.1), (0,0), (0,−1).
For the opposite arm apply (x,y,t)→(C−y,C−x,−t) to those six. For the
same arm apply (x,y,t)→(C−x,C−y,t). Thus the change uses genuine upper
−t geometry and a different junction, not a frozen old core.

**Why change the register?** A 45° line of three on x+y=C, beginning
at x=2+1/√2 with pitch 1/√2, must clear both #21 teeth. The middle
separating margin on that normal is

    (C−(c+s)U−(c−s)V−c)/√2 − 1/2.

At the donor bearing atan(3/4) this is −.00053291894; the other binding
corner (#2 → #17) has clearance c−s−.19=.01. Rebalancing them at
t=2 atan(42/125) = 37.144697° gives +.00367285 and +.00328311. The
line is then legal. Both arms use that same magnitude and same menu.

Generate ranks 4 through 6 from SE and NW, retaining every individually
anchorable upright post. Check the three-diamond line and a four-seat
stem in both cases; coordinates of the latter relative to the center
in e,f are (−4/21,1.5), (0,.5), (0,−.5), (4/21,−1.5).

| Hand | Shoulders paid | Stem | Line | Hard retained |
|---|---|---|---|---|
| Same | 2, one each at SE/NW | 4 fit | 3 fit | 34 upright +16 = 50 |
| Opposite | 3 at SE | 3 clashes | 3 fit | 35 upright +15 = 50 |

The opposite-hand attempted 51 has overlaps .019802, .095323 and
.807727. The last collision is between the newly won middle shoulder
and a stem tile. It is not a physical 51. The three shifted SE seats
are (C−1.5,3.5), (C−2.5,2.5), (C−3.5,1.5). No unsupported slot is
counted. Both paid outputs have side 7.702102340420199; only centers
receive the small 1.0000002 multiplier and +.000001 offset, never unit
sides. Source and both outputs each pass all 1225 pair checks, walls,
and four pinned v20 routes (Decimal, Python, pandas default and pandas
round-trip).

## Stronger check: keep only four of the twelve teeth

In each corresponding hand retain the 32 corner starts and only the
remade #21/#22 units and their counterparts. Unpin every other tile:
including all eight further teeth (#17–20 and counterparts), all shoulder
posts and every stem unit. Give each retained unit independent ±.0045 x
and y and ±.4° spin at width through 7.70711. A nominal fixed halfside
.49 proxy lies in every such unit because
.49(1+.4π/180)+.0045√2<.5. This guard is relative to the new teeth,
not a simultaneous release of every role in the box.

Free-square centers cover the whole box in 1/32 cells; angles cover a
quarter-turn in 80 bins. An inscribed proxy side
p=1/(cos ε+sin ε)−1e−8 with ε=π/320 is common to each orientation bin.
Filter first against walls and fixed proxies using all favorable cell
motion. For pairs, retain every possible edge: center distance could
reach one and some axis of one of the proxies could separate, giving
each axis the most favorable retained opposing projection. Use outward
guards. By open-neighborhood inclusion, fold cells to representatives.
Explicitly recheck no two original cells of a common color have an edge.

* Same: 4379 cells reduce to 14 colors. At most 14 simultaneous returns.
* Opposite: 4379 reduce to 15. To realize 15, every color must be occupied.
  Iteratively drop positions with no possible neighbor in any mandatory
  other color: 4379→3355→2666→1788→1339→1185. Position-only checks stop
  too early. Keep the **same angular bin** of each surviving position
  across every mandatory color. For each prospective pair of cells and
  angle i of the first, the required distance on a support axis is at
  least

      min_j p(1+|cos(i−j)|+|sin(i−j)|)/2,

  where j is still available at the second cell. The achievable projection
  is at most the larger of the favorable two projections at i and the
  best over all still-allowed axes j, including full relative cell motion.
  These independent relaxations only favor feasibility. If no partner
  cell in a mandatory color can pass both this test and the original edge
  test, eliminate i. Options 40379→18634→3786, then mandatory color 7
  empties. Hence the putative 15 is impossible.

Both hands physically attain the resulting cap **36+14=50**, verified
also against the distinct color labels. These are conservative numerical
geometry checks, not a claim about unrestricted n52.

