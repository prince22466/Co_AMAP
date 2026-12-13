# n190: paired threshold pressure before any placement decisions

**No score gain.** For a strict sub-14 box, the following bounds apply to
arbitrary subsets and arrangements from a mixed occupancy menu. Neither the
number of sites of each kind nor a topology, symmetry or vacancy pattern
is specified. Even an asymmetric, non-guillotine selection is covered.
Only the *marker weights* have reflection/transposition symmetry.

    tilted menu                         motion   budget          cap   outside needed for 190
    ±3/4 and centered diamonds          tight    183.186461850   183             ≥7
    ±3/4,±5/12,±8/15,±7/24 and diamonds tight    185.959646768   185             ≥5
    same four signed slopes + diamonds  wide     189.266508984   189             ≥1

* Free axial roles: upright, **any continuous centers**. No label count
  or registered wall phases are assumed.
* Signed slopes are tangents of the orientation (modulo a quarter turn).
  Nominal center (i/5,j/5) for arbitrary integers i,j. Opposite signs and
  different slopes may be mixed at will.
* Diamond: 45° at (i/√2,j/√2) with i and j of matching parity.
* Tight: allow **each tilted seat** to move independently ±.00045 in
  x and y and spin ±.00065 radians. Wide: ±.002 xy and ±.004 radians.
  The allowed movements include both rational and diamond roles.
* Optional stretch extension at W≤13.992: allow the freely placed
  axial roles also to spin ±.00004 rad, using slightly smaller oblique
  tubes: tight ±.0002 xy and ±.0002 rad; wide ±.0015 xy and ±.004 rad.

The last column counts whole roles outside the menu, not a sufficient
recipe: remove any exceptions to leave an in-class packing and apply the
cap. A new phase, a different bearing or a large enough displacement might
each take a role outside. These are **not** unrestricted-center bounds for
the tilted layers, nor claims that these upper counts are attainable.

## Replay

From Co_Kaggle/g9:

    python -B autoresearch/temp8/dotty_1/astra63_skeletonbound190/replay.py /tmp/check190.json
    cmp /tmp/check190.json autoresearch/temp8/dotty_1/astra63_skeletonbound190/proof.json

The replay needs no optimizer. It checks all marker costs by integer
arithmetic and validates the control layouts using directed intervals and
the four pinned v20 routes. The optional find.py uses a linear program to
propose pressures (supply a different output filename); the certificate
is cost.json, not solver status. No outside layout or n190 coordinates.

## A two-dimensional occupancy invariant

The pressure marks are confined to the union of the 13 integer vertical
and 13 integer horizontal lines through −6,…,6. The weight at (i,j+t) need
not equal the one at (i,j+1+t), and a horizontal and vertical claim on a
shared integer crossing costs only **one** marker. This differs from
summing independent axis profiles or charging one interchangeable phase
across the whole box.

The sparse certificate stores [i,j,10000 t,weight] for one representative.
Expand signs and transposition, deduplicating the same coordinate, even
on an axis. Weights are nonnegative multiples of 10^−9. A marker strictly
inside one unit cannot be inside another in a legal packing. We directly
show that every in-menu unit contains total weight at least 1. Hence the
sum of all weights is an upper bound.

**Upright cost, without choosing its center.** Translate the entire finite
pressure pattern by the same arbitrarily small generic vector so no marker
falls on an upright boundary, and work in the translated frame. Any finite
strict sub-14 packing has room for this argument: the outer square can be
enlarged to the open (−7,7)² before choosing the vector. All guaranteed
tilted hits are strict and persist. Every axial unit then contains exactly
one integer crossing (i,j). Its vertical share consists of the suffix of
the preceding cell plus the prefix of this cell. As its upper endpoint
moves from j to j+1, the cost changes precisely at the sorted phase events.
At a shared event, remove the preceding weight and add the following
weight at once. Let V(i,j) be the minimum over this one threshold.
The exact required inequality is

    weight(i,j) + V(i,j) + V(j,i) ≥ 1  for each of the 169 crossings.

This allows any threshold in both directions. Each cost refers to the
same crossing; no choice of marginal loads or independent anonymous banks
can avoid it. A common generic perturbation handles all upright contacts
simultaneously. The smallest verified integer sum for the first packet
is 1,000,000,034 against a requirement of 1,000,000,000.

**Oblique cost.** For a rational tilt with direction (c,s)/d test both
absolute projections on (c,s) and (−s,c) against d times the reduced
half-side r=.499 or .495, using integer coordinates of scale 10,000.
Both signs are checked at every nominal site up to symmetry. The next
coordinate 6.4 cannot fit: even the narrowest projected half-width .62,
less maximum movement and spin, takes it past 7. For diamonds, use the
same two tests on x+y and x−y with the √2 threshold compared by exact
signed integer squaring. All 145 same-parity slots with coordinates up to
8/√2 are checked individually. The next coordinate 9/√2 is too far.
Even though the discovery relaxation allowed optional per-diamond
shortfalls, in the verified packets **none** are needed.

With independent shift q in each coordinate and angular radius a, a
counted marker has both perturbed projections strictly bounded above by

    (r + √2 q)(1+a) < .5.

For the stretch extension, scale the entire marker cloud by σ=.99996,
charging 7(1−σ) additional shift in this formula. An upright perturbed by
±.00004 still contains a concentric axial square of side σ. Dividing by
σ returns the same integer event test because 13.992 / σ < 14. These
inequalities are checked in replay.

## Calibration and matched negative

These are tests of the *pressure*, not an assertion that the reference
packings use the rational menu. The only source layouts read are the
owned n182 and n183. All 16,471 / 16,653 pairs and walls and four pinned
metric paths pass at 13.97091643621474 and 13.99958017873628 rounded up.
The latter is below 14 but is not a 13.992 witness.

Use the first pressure, budget 183.186461850. Keep only the actual
oblique labels as small occupancy boxes, ±.00004 in each coordinate and
±.0002 radians; free every upright center. For each non-register oblique
count the marks with both projections strictly less than .4998 at the
nominal record, enough to protect every placement in the box. Charge
one for each unrestricted upright. The replay then constructs two
negative controls. First keep centers and unsigned angles unchanged and
change only the handedness of those roles that would raise the guaranteed
cost. Second, cyclically advance the y registration *once* among records
of exactly the same angle in input order and apply the same sign rule.
These controls preserve all nominal x and y chord loads at every probe,
including probes not used to derive this certificate: for a square each
coordinate's chord profile depends only on that coordinate and unsigned
angle. They also preserve the number and magnitudes of tilted roles.

    source     actual sign   sign only   shifted, signs held   shifted + sign
    n182        180.525883   183.206958       182.542118        186.487626
    n183        180.733852   184.848999       181.601576        185.327000

Both chosen-sign cases exceed the same marker budget, even with free
upright centers. The unaltered positive cases are real layouts; the
shift-only cases passing the relaxed pressure are **not** certified
feasible. The intentionally adverse signs are a falsification check, not
a representative random sample. No 190 placement or score is claimed.

