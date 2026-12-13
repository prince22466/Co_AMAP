# n209 | cyclic seam exchange with alternating support hands

**Scoped negative.** The new register packs 205 at 14.936317787263.
Its four seams cannot recover the missing four units, even if all 24
released roles can be placed anywhere at arbitrary bearings. The held
185 are specified below; this does not exclude other 209 topologies.

Replay from Co_Kaggle/g9: `python -B -m autoresearch.temp8.dotty_1.astra63_orbit209.run`.
This regenerates hard layouts, every-pair SAT and wall checks, four
pinned v20 reader receipts, both geometric count checks and receipt.json.
One CPU thread; no upload or score claim. The only pose input is owned
S13 n209. No external coordinates used.

## Recover the 52+52+52+52+1 arithmetic

World coordinates below are centered. A local index in this note is a
**new construction index**, not a donor row unless explicitly marked.
Let t be positive, c=cos(t), s=sin(t), h=(c+s)/2. The tilted grain has
bearing −t. Map its coordinates (u,v) to (cu+sv,−su+cv).

* Center: one tilted square. Core in each sector: nine positions
  (i+d,j−d) for i,j=1..3 and three positions (d,j) for j=1..3.
  Including the center this is a sheared 7×7.
* Wing: ranks k=4,5,6 with lengths 5,4,3. Write
  v(k,j)=k+d min(1,j+k−5) and
  u(k,j)=(side/2−4−h−s v(k,0))/c−j, for j=0..8−k.
  This registers all three right tips directly to the four-deep bank.
* Uprights: rows j=0..6 of lengths 7,4,4,4,4,3,2. Starting at
  b=side/2−.5, use (b−i,b−j) except that the last member of the
  top row is (7−b,b), belonging to the adjacent register.
* Rotate each set of 12+12+28 through four quarter turns. Indices
  0–51 are this seed in the listed order; add 52 per turn modulo 208.

Calibration uses t=0.311947506178301 and d=0.101399375850169,
measured from the common slant and donor #44's u. It reconstructs a
nominally legal pure C4 209 at L=14.941322441259507, even though the
source itself has tiny variations in a few near-axis angles. Both
original and reconstruction are also checked separately after adding
a serialization guard. This is a round-trip control, not a smaller 209.

## Transfer across an actual interface

Change to a rational grain t=2 atan(3/20), so (c,s)=(391,120)/409.
Choose d=.14 to let the sheared corner pass the three-deep upright
shoulder: 3.5(c+s)+d(c−s) ≤ C/2−3. Use C=14.936315 just inside
14.9363224412595. All collisions of the unmodified rank return are now
in four disjoint six-role seams. For the upper seam they are:

| pair | SAT penetration |
|---|---:|
| 20,103 | .008259235 |
| 23,29 | .025749432 |
| 23,30 | .020723045 |

#20 and #23 are the final teeth of ranks 5 and 6. #29,#30 come from
one sector and #102,#103 from the next. Release all six at each turn.
The remaining 185 are hard. The old released poses can return at most
four per seam by the two disjoint collision edges; #29,30,102,103 do.
This gives 201, not 209.

Replace the rank exit and the neighbor's upright shoulder by one
face-connected two-square bridge X,Y. With signed bearing b and
g=(cos b+|sin b|)/2,

    X=(6−C/2+g, C/2−1−g−max(0,sin b))
    Y=X+(cos b,sin b).

X registers on the neighbor bank #100. Require Y tangent to the old
wing #19. Solve the signed SAT contact over |b|∈[0,.11] once per
hand. Both solutions clear all 185 retained squares. The bridge
**changes the roof contact**:

* At −4.025235133° the left post #102 bears on X. Y clears #30 by .07020.
* At +2.244645673° the right post #30 bears on Y. X clears #102 by .03917.

The old #20 moved by over .49; the old #103 is now oblique, not an
upright wall stop. Reinstall the three real outer posts #102,#30,#29.
This pays **five**, not six. In particular leaving old #23 in place
intersects Y by .25294 or .24930 as well as both old roof contacts.

| Layout | Paid inventory | Count |
|---|---:|---:|
| Unchanged candidate seats, conflicts removed | 112 upright + 89 tilted | 201 |
| Straight exchange, b=0 | 116 upright + 89 tilted | 205 |
| Same exchange, all negative | 108 upright + 97 tilted | 205 |
| Same exchange, all positive | 108 upright + 97 tilted | 205 |
| Cyclic exchange, alternating −,+,−,+ | 108 upright + 97 tilted | 205 |

All cases use the identical 185 and same two hand solutions. The new
charge moves one whole sector's shoulder support onto the next sector;
alternation gives no further advantage. Every real 205 goes through
20,910 pair tests plus walls and all four parser routes. For every
saved layout only centers get the serialization dilation 1.0000002
and translation .000001 on each axis after conversion to lower-left
coordinates. The padded donor and reconstruction measure about
14.941325229524. Their unpadded reference side is L.

## Why the paid pair cannot be completed

Take the upper wedge y≥|x|. Hold only the 185 and the paid pair in
this wedge (no other seam placements). A conservative 1/64 center
cover with 96 orientation bins bounds every possible further center
below the wall and above y=6.5943425, with x in [−.983783,1.984968].
The same bound works on either hand and on the straight exchange.
The wall itself gives y≤C/2−.5. At y=C/2−1/√2, therefore, every such
square cuts a horizontal chord of length ≥1: distance from its center
is at most (√2−1)/2. Indeed at folded bearing f with c=cos f,s=sin f
the unit-chord half-band is (c+s)/2−cs, minimized at 45°.

Posts #99 and #28 enclose that chord inside [6−C/2,C/2−5]. The centers
are between the inner faces and the test line intersects the interior
of each post. Each square's chord contains its center's vertical
projection (inscribed disk), so no chord can pass through a post. The
available width is **3.936315**, not four. The three returned posts
saturate this upper bound. In particular moving only the roof roles
will not work, even with arbitrary bearings.

## Stronger check: the pair need not be held

The second guard removes **all** six roles in each quarter, including
the two bridge seats. Through side 14.941323 keep only the reconstructed
185 around their C-centered positions, allowing each independently
±.001 per coordinate and ±.001 radians. No C4 restriction on any actual
movement or additional square. Since the guarded domains are rotational
copies, it suffices to bound the number of free centers in one wedge.
Assign any boundary center to either incident wedge.

1. Initial cell side 1/16, angle period π/2 split into 48. Include every
   cell touching the wedge. Each held square contains the nominal square
   of halfside .497 because .497(1+.001)+√2·.001<.5. The free square
   contains its bin's centered proxy of side
   1/(cos ε+sin ε)−1e−8, ε=π/192. Filter only by necessary disk, wall,
   and separating-axis conditions with favorable center-cell error.
2. Keep a possible edge between center cells if two units can reach
   center distance ≥1 and a proxy face can separate for some allowed
   angular choice on one side and the most favorable opponent. Repeated
   open-neighborhood domination gives 735→266→40→9→6 classes. The
   script also explicitly checks **no same-class edge** on the original
   graph, and maps each five-seat construction to five distinct classes.
3. Six returns require one seat in each class. Remove cells without a
   possible neighbor in every other class (735→440→320→308), then
   retain the full x,y,angle boxes. For center-difference components
   X,Y along a nominal face frame, angular radius r, and summed center
   error w per coordinate, a favorable absolute projection is at most
   |X|+r|Y|+w(|cos t|+|sin t|+2r); use both axes of both squares.
   With δ the folded bearing difference reduced by both angular radii,
   floored at zero, a separation needs ≥(1+cos δ+sin δ)/2. Also apply
   the distance-one test. Bounds use outward 1e−8 tolerances.
4. Iterate these necessary pair checks against the held tiles and every
   mandatory opposite class until stable. Split survivors in half in
   both coordinates and angle; repeat. The final population trace for
   the six classes is [86,140,1018,1082,489,817] → [86,0,1018,1082,489,817].
   One class has no viable angular cell. Thus six anywhere in the wedge
   are impossible, not just six at the proposed poses.

The result is a tight **185+4·5=205** in the stated register. It does
not preclude changing the central grain/wing register, the retained
posts outside that guard, or an unrelated 209 architecture.

