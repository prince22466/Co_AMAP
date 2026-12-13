# n131 → n132: an all-bearing bound on the opposite-grain junction

**Capacity in this chart is exactly 131, not 132.** The contact switch in
the sibling arm is real, but it fills the last possible seat. Even removing
the tenth role (#117) and reassigning it freely cannot create a net gain.

From the G9 directory, run:

    python -B autoresearch/temp8/dotty_1/astra63_junctionbound132/replay.py /tmp/check132.json
    cmp /tmp/check132.json autoresearch/temp8/dotty_1/astra63_junctionbound132/proof.json

This needs C++17, pandas, the pinned v20 readers, S13, and the sibling
`astra63_junction132/loop/assembly_131_11.97105.csv` (see hashes in proof).
It uses no n132 coordinates or external coordinates, and no fit or LP.

## Chart and calibration

Use S13 n131 literal coordinates with zero-based IDs. Add
11.971042 − 11.949659588035882 to each x > 7.01 and each y > 4.99
independently. In the box [0,W]²:

* Remove #112,113,114,57,130,33,36,107,98 **and #117**. The first nine
  match the sibling arm; the last is a further shoulder at ≈(9.471,4.5).
* For each of the 121 remaining units allow independent ±.010 in each
  coordinate **and** ±.010 rad about its reference orientation modulo π/2.
* Any replacement and any entrant may have **any center and angle**.
  No contact register, angle family, side, order or identity is imposed.
  An n132 would require eleven of these new units.

The exclusion uses W=11.976049, which exceeds both the material gate
11.97104838 and the incumbent n132 side ≈11.97604838. Smaller boxes with
the same reference chart are included. This is not a universal bound:
a solution outside the chart need not preserve any of these 121 roles.
In particular, improving n132 via this junction requires breaking at least
one additional reference neighborhood, not just changing #117.

The sibling's 131 loop passes the replay's interval wall and 8,515 pair
checks and all four v20 readers at 11.971044194208398. Each matched held
center differs from the literal reference by <.000004 per coordinate;
the bearing errors are <.000001 rad. The ten free roles actually occur
as one per left pocket (#112 and #113) and eight to their right. This
matches the upper bound without inferring feasibility from any relaxation.

## How the cap is verified

All unit squares contain a radius-.5 disk, so any two centers must be at
least 1 apart. Split the whole [0.5,W−0.5]² center domain at x=5.3,6.4.
Cover both left strips with closed cells of side ≤.02, and prune by walls,
held disks and separating-axis tests. All surviving centers there lie in:

    [4.489132,4.780000] × [4.260000,4.483498]
    [5.660000,6.400000] × [4.160000,4.660000].

Both diameters are strictly <1. Thus even if those two pockets are both
credited without checking their interactions, nine more units are needed
at x≥6.4. Cover that whole strip with closed cells of side ≤.05 grouped
in 8×8 blocks. No block can contain two centers (diameter ≤.4√2).
Boundary duplication is safe, e.g. assign centers exactly at x=6.4 to
the second left strip. After held-unit pruning there are 1,950 candidate
cells grouped into 43 nonempty blocks.

For distinct blocks, test each pair of cells for possible simultaneous
occupancy. Keep an edge unless the disk or angle test rules the pair
out. The DFS enumerates each prospective nine-block set in descending
order. Keep a mask of allowed cells for each chosen block, repeatedly
removing cells with no supported mate in any one other chosen block.
The same necessary compatibility test prunes as-yet unchosen options.
A real arrangement can never lose any of its cells under this rule.

For each of 997 complete block sets that survive this screen, take the
enclosing Cartesian box and union of possible bearings for each block.
Reapply held and pair constraints. If still unresolved, bisect a mask
into two disjoint nonempty subsets and try both. There were 77,848
block DFS calls and 174,169 full-set mask checks. No unresolved tuple
remained. The search budgets are failure exits; neither a timeout nor a
surviving tuple counts as a proof. Thus the right cap is 8, giving
121 + 1 + 1 + 8 = 131. Because #117 was free too, the original
nine-role release has cap 9 as an immediate restriction.

## Test details and rounding

`verifier.py` encloses trig using integer intervals at scale 10^24.
Machin's formula and alternating arctan remainders enclose π/2. For
cos through degree 24 and sin through 25 on [−1,1], the first omitted
term is below 10^−24. Angles of every free unit use all 64 closed bins
modulo π/2 with half-width π/256 < .012272. Nominal poses and bin
centers are **not** assumed to be the actual poses.

The SAT threshold on either unit's normal is .5 + H(Δ), with
H(z)=(|cos z|+|sin z|)/2. Fold the nominal bearing difference into
[0,π/4], subtract both angular radii and clamp to zero. This lower
distance gives a valid lower support since H is increasing on that
interval. For free pairs, `arc` retains all circular bin distances not
ruled out. For walls use H at the bin center minus .013 (H is
.5-Lipschitz). Held-held collisions are ignored in the upper bound,
a relaxation only.

`verify.cpp` uses integer microunits. On each nominal normal, `maxp`
takes the maximum absolute midpoint projection plus coordinate half-width
contributions. For bounds A,B on two perpendicular axes and turn radius
t≤.012272, the larger possible projection is bounded by
max(A,B)+t min(A,B), by |sin t|≤t. The SAT lower thresholds are weakened
by 48 microunits beyond flooring. Each normal component and reference
coordinate is rounded within 1 microunit; relative coordinates are <15
units each, costing <30 from normal error and <2 from center rounding.
The two projection floors and rotation correction are covered by the
remaining slack. Disk tests add 2 microunits to held center radii;
they use a downward-checked integer square root of the squared distance
still required on one axis given the maximum possible separation on the
other axis. They contract a coordinate only if the opposite ordering
cannot work. These are necessary tests with outward slack, never
assumptions of contact or of a predetermined separating face.

