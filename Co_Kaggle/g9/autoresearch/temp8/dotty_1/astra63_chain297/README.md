# n297: paired terminal capacity and a separate spine-only inventory gate

**No score offer.** The pinned n296 layout has 274 upright units and 22 diagonal units. All four v20 parses give 17.707106781186564. The n297 material target is 17.734455512004056, incumbent 17.739455512004056. Both exclusions use the larger width **17.740000000** in a specified registered frame. Neither is an unrestricted upper on n297.

1. Free both terminal groups of five, including both caps, four shoulder seats and four diamonds. With the 286-role chart below, any unlabelled replacement population has capacity **5+5**, even if every entrant rotates freely. The known n296 attains 286+5+5, so this is a sharp chart cap.
2. Separately, retain only the footprint of 20 inner diagonal units. Even after discarding all restrictions on positions of the other units, a 297 must have **at most 273 near-axis units outside the footprint**, hence at least four more genuinely non-axis units there. In particular 274 uprights + three arbitrary squares will not work. The two results have different hypotheses and should not be combined into an unconditional impossibility claim.

## Chord fact used in both checks

For any folded bearing write c=cos θ, s=sin θ, 0≤θ≤π/4, and h=(c+s)/2. A vertical slice of a unit square at distance d from its center has length 1/c in the middle |d|≤(c−s)/2, otherwise max(0,h−|d|)/(cs) when s>0. For two probe lines bracketing the center and separated by b≤1, either the middle gives at least 1, or the chord sum is at least (c+s−b)/(cs). Thus:

* At b≤1 the sum is ≥2/(1+√2)>0.828.
* At b≤0.9142 it is ≥1 because min(c+s−cs)=√2−1/2>0.9142.

For upright units the probe spacings used are strictly below 1, so at least one counted line crosses the interior, contributing 1. Wall lines bounding a tilted unit have at most point contact. Only interior sections are counted, so overlapping boundaries cannot falsely consume line capacity.

## A. Two fully reassignable five-unit tips

All labels below are n296 square_id. Free #135,152,273,294,295 at the lower left and #15,136,272,274,275 at the upper right. No position, bearing or identity constraints apply to replacements. In particular the proof does not require the two ends to make the same choice, preserve order, or even keep the old counts. All possible newcomer centers in the box are tested, including the center of the layout.

The 286 retained references are listed in trial/proof.json. Each upright staircase site is the source half-integer grid registered to its pair of opposing outer walls: upper-left uses left and top, lower-right uses right and bottom. The 18 central diamond sites use centered S13 coordinates. Allow **independent Euclidean motion ≤0.10** from each reference. All but eight may take **arbitrary new bearings**. The eight guards, in local coordinates measured from the corresponding lower-left or reflected upper-right corner, are:

| Role | Lower left | Upper right | Nominal local center |
|---|---|---|---|
| Two vertical stops | 133,134 | 270,271 | (0.50 or 1.50, 3.24) |
| Two horizontal stops | 151,167 | 14,30 | (3.24, 0.50 or 1.50) |

For these eight only, keep the 3.24 coordinate ≤3.24 and the square within 0.004 rad of upright. The latter ensures a concentric upright inner square of side 0.996, since cos δ+|sin δ|≤1+|δ|. All eight guards may shift simultaneously. In particular, measured from the **centered actual S13**, the other 278 roles may move by radius .075 and the eight by .015 without violating the positional requirements. This follows from reference offsets <.024 and guard outward clearance >.015; the angle restrictions still apply. The 18 retained diamond references are defined by rounding to 10⁻⁹. No turn beyond 0.004 is assumed for the eight guards, nor is the one-sided stop bound dropped.

**Center cover.** Every unit contains a disk of radius 1/2. If a potential center is less than .90 from a retained reference it cannot fit, even after that center moves .10 away. chain.py starts with the entire allowable [0.5,17.24]² domain and bisects the longer dimension. The farthest box corner checks each disk exclusion in squared integer units, allowing an extra 10⁻⁸ guard. The 1,360 leaves consist of 1,245 strict exclusions and 56+59 leaves lying inside the two [0.5,2.52]² local tip regions. The receipt includes blocker IDs or terminal flags for every leaf. Consequently every possible newcomer is in one of those two regions and its full extent lies in [0,3.23]², since 2.52+1/√2<3.23.

**Probe capacity.** Use the three local vertical lines x=0.9142, 1.8284, 2.7426. They are the interior lines of four equal intervals from 0 to 3.6568, safely beyond every tip square's extent. Every tip square contributes at least one total unit of chord on them by the fact above.

* Each of the first two lines passes strictly through its respective vertical stop's inner square. The stop begins no later than 3.24−.498=2.742 and ends after 3.23. The two lines therefore have ≤2.742 available each.
* The third line crosses both horizontal stops' inner squares, giving two disjoint sections of length ≥.996 below y=2.48. The disk of the nearest central spine role, #293 or #276, covers the line segment y∈[2.48,3.23], even after the full movement radius .10. Indeed that segment is strictly within radius .40 of the nominal center near (2.859592,2.859592), checked at both endpoints. Thus the third line has ≤2.48−2(.996)=.488 left.

Total available length ≤**5.972<6**. Each end holds at most five. The proof uses all-angle chord capacity and a global center-domain cover, not a local solver or an assumption that entrants stay in their former tip slots.

## B. If the staircase banks are rebuilt completely

Instead keep only 20 unit squares covering the following very small set of probe intersections. All other centers and orientations are free. The registered S13 #275–294 verify the footprint, with 242 containment tests including the segment endpoints. The check is sufficient, not necessary. It uses no retained wall seating from A.

Use these 17 vertical probe positions and their horizontal transposes:

    0.995, 1.990, 2.900, then step 0.995 to 14.840, then 15.750, 16.745.

The largest gap including both walls is .995. Require the reserved 20 squares to occupy:

* On the 13 middle lines x=p, the nine points y=p+offset, with offsets −.68, −.51, −.34, −.17, .021, .17, .34, .51, .68, and their transposes. No unoccupied interval between those points exceeds .191.
* On x=1.990 the entire segment y∈[1.75,2.69], its transpose, and both reflections through the box center. The inherited stop squares #294 and #275 each contain their two segments. A 45° stop with center (a,a) in the corresponding local corner does this for **any a∈[2.00,2.22]**, independently at either end. The stop must also be physically compatible with the rest of the spine; the whole parameter rectangle is not claimed feasible. The proof permits different bearings too if the segment conditions still hold.

Call an additional square near-axis if its absolute folded bearing is ≤.001 rad. Each contains an upright square of side .999, so each crosses at least one vertical and one horizontal probe through its interior. Count the .999 sections in each unblocked interval. The two outside lines each have room for 17, the other 15 each have room for 16 (floor sums), hence ≤274 near-axis units. If 274 are present, every available integer slot must be used on both axes. No such inner square can cross a second line in either direction. The longest remaining intervals available to any additional unit are bounded by:

* .757 on line 0 or 16;
* .751 on the terminal part and .065 on the opposite part of line 1 or 15;
* .234 on all middle lines, including any gaps between the occupied points.

An extra square needs ≥.828 chord on its bracketing probe pair, including when a wall is one of the pair. Every pair fails except possibly (0,1) and (15,16). In particular (1,2) and its reflection have gap .910 so they need ≥1, but only .751+.234=.985 is available. The outer pair can succeed only using the near-tip part of the second line, since .757+.065=.822<.828. The square must therefore hit **both** terminal lines with positive chords. The same holds horizontally. Opposite choices in the two directions cannot occur: a lower terminal chord reaches y≤1.75 and its center is no higher than 1.75+1/√2. Hence every extra center lies in one of two local boxes [1.282893,1.702107]². Each has diameter <.60, admitting only one center by the unit-disk obstruction. Thus at 274 near-axis seats this second chart also holds at most 20+274+2=296.

## Replay

From the G9 directory containing submission_13.csv and autoresearch, with assertions enabled:

    D=autoresearch/temp8/dotty_1/astra63_chain297
    python -B "$D/chain.py" "$D/trial"
    python -B -m autoresearch.temp8.dotty_1.astra63_chain297.audit "$D/trial"

The geometry replay is standard-library integer/rational arithmetic. Marker containment uses the diamond L1 distance with two nanounits of reserve for position rounding and the <10⁻¹⁶ rad difference of the recorded angle from π/4. The second command replays only the admitted donor through decimal, Python repr, pandas default and pandas round-trip v20 paths. To regenerate, use a fresh output directory and append --write to both commands. The archived proof digest is 7594845e0bb20711fb0466eac6e5df7e845989867f20525293e50bb32503cd28. No outside packings, whole-packing solver, publication or upload.

