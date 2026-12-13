# n259 → n260: two paid relay tips (board 69c2fee)

**Stop at 259.** Both arms fit the requested 16.628520939839933 box. Neither
admits a full extra. S13 n259 itself is narrower (16.59001643923007); the two
witnesses are diagnostics, not improvements. S13 n260 is used as a scalar
16.633520939839933 only. No n260 poses, outside positions, upload or score.

From the Co_Kaggle/g9 directory, with the pinned files on disk and scipy/numpy/pandas and
the usual v20 dependencies available:

    python -B -Wignore -m autoresearch.temp8.dotty_1.astra63_relay260.run /tmp/replay260
    cmp autoresearch/temp8/dotty_1/astra63_relay260/receipt.json /tmp/replay260/receipt.json

The receipt also pins all three physical CSV hashes. One thread. The code
regenerates the geometry, not just its verification. Omitting the output path
writes into this directory. The CSV and official evaluator digests are checked.
Board reference for provenance only.

## One exchange, both seats billed

The n259 donor has 200 nearly axial tiles and two different tilted grains,
40 positive and 19 negative. Local labels are zero-based in donor order.
The matched held control pads donor centers by 1.0000002 about the lower
left, opens both grain ends by the remaining side slack and resets the
outer axial bank phases at coordinate 11.2. It retains all source bearings.

In diagonal coordinates u=(x+y)/sqrt(2), v=(x-y)/sqrt(2), the opposing
tip triples 37–39 and 40–42 each start by a nominally upright square
(165, 111). Transfer both posts into the respective grains as fourth teeth.
The intent is to shorten their transverse projections, move the resulting
teeth towards the three existing ones and free a common pocket on the low-v
side. This is not a free pair of new poses: 200+59 becomes 198+61, and
a net gain still needs a ninth local square. The raw proposal intersects
five pairs including 34/165 and 43/111. A signed separating-face LP first
retains 257 hard tiles plus two jointly admissible .9672 diagnostics. Its
objective for the selected faces is not a global bound.

Seven deterministic restricted angle steps, each followed by a fixed-angle
signed-support LP for both paid units together, restore the two squares
to full size. The linearized steps are proposals, not feasibility tests.
Only 31–48 and the named shoulders in walk() can steer, by <=.015 radians
per step. All centers can translate, including remote bank slack; 236
poses differ from held by >1e-4 in at least one component. Eighteen
bearings actually change by >1e-4 radians. In particular 165 goes from
0 to +36.8567 degrees; 111 from +.1862 to -35.9191 degrees. Both tips
advance ~.256 along v. This is a new hard junction, not a local-only
perturbation of two centers. There is one trajectory, no angle sweep.

All nominal hosts pass every wall, all pairs and four pinned v20 routes.
The first 257's two gauges are checked against the host and one another;
neither is counted. For each of the 259 arms the unrestricted extra-square
side is bracketed separately, using a real smaller witness (not counted)
and a conservative upper cover:

* held [0.568,0.569)
* paid [0.5596,0.560)

The paid aperture is worse. The upper cover uses integer scaled coordinates
(1e15), 24th-order Taylor rounding of the host axes for angles <0.8 rad,
and a 2.5e-12 guard. Disk rejection is followed by all four axes of the
separating-axis test (SAT). For t=tan(theta/2) in an interval of width d,
the central angle differs by at most d, so a square at that central bearing
with side divided by 1+d is contained in every represented square.
[-.5,.5] covers all needed t modulo a quarter turn. The search covers a
slightly larger side 16.62852093984; it asserts no survivor. Nearest-host
lists only select obstructions: omitting a host cannot exclude a solution.

## Releasing all eight: why a ninth still fails

This is stronger than insertion into a fixed host. Remove all of
{165,37,38,39,111,40,41,42} simultaneously from each arm. Give the
replacements arbitrary centers and bearings; no labels, mounting,
contact ordering or relation to the old teeth. Even allow the other 251
poses to erode to centered squares of side .99 in their current frames.
This covers independent center drift of ±.002 on *each* Cartesian
coordinate and angular changes of ±.2 degrees together:
.495(1+.2*pi/180) + sqrt(2)*.002 < .5. The square box is expanded at
top/right to 16.63353, just past S13 n260. This is a scoped, guarded
floating-point outer bound, not a formal exact-arithmetic proof.

1. Trap all possible replacement centers by an inradius .5 disk against
   the 251 and the four walls on a 384x384 outer cover. Distance to the
   original obstacle is 1-Lipschitz; allow sqrt(2)*.005 for erosion and
   the cell circumradius. Every survivor is within the finer u,v cover.
2. On .015 center cells each possible bearing lies in one of 36 bins of
   half-width h=pi/144. The midpoint square of side z=1/(1+h)=.978649...
   is inside every unit represented. Reject cells only if this proxy is
   blocked for all centers by a retained .99 square. The initial quick
   pass uses the still smaller universal .70 diagonal proxy. Double
   projection changes are bounded by 1.415 times cell width. Group
   surviving v intervals by (u cell, bearing bin), retaining all gaps.
3. Split at u=15.29. The full u span in each lane is <z. Two centers
   in one lane therefore have strict v order. For an ordered adjacent
   pair of proxy states i,j, let d be the difference of u cell centers,
   e=.015 and beta their relative angle. Every signed face normal (c,s)
   has required support b=z(1+|cos beta|+|sin beta|)/2. Since |d|+e<z,
   only normals with s>0 can separate the pair, and at least one must
   do so. The required v pitch is at least the minimum over those normals
   of (b-c*d-|c|*e)/s. Take the max with sqrt(1-(|d|+e)^2), using the
   two full unit inradii. Axes in the reflected chart have angle pi/4-theta.
4. Initialize each state to the lowest v in its allowed intervals.
   The lowest possible kth arrival in state j is bounded below by the
   minimum over predecessor i of its previous arrival plus this pitch,
   rounded UP to the next surviving interval in j. Ignore nonadjacent
   pairs, cross-lane contacts and consistency of the shared u and angle
   within each cell. Each relaxation can only help packing. Small outer
   guards (1e-8) are applied to the comparisons/pitches. All four lanes
   still run out of states at k=5, before needing any cross-lane test.

The least fifth-position overruns are .04691 and .01661 held, .02482
and .05041 paid, in v units, not box-width estimates. Each lane holds
four because the actual 259 layouts attain 4+4. Thus the scoped total is
251+8=259. A further attempt would have to move supporting material
outside the stated tube (or otherwise change the 251-seat host).

