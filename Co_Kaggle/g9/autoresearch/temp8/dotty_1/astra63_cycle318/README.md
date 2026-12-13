# n318 | Can a closed transverse-slip loop pay for its four turns?

**Yes at motif scale; no at target scale.** This donor-free cycle holds
286 actual units at 17.9919953983984. Four disconnected copies of the same
strips hold 277 under the matched interior and wall rules. Both are well
below 318. The +9 is a matched packing-count difference, not a score gain
or evidence that corner contact *alone* explains the increase. No broad
fit, frame projection, external poses, donor poses or submission.

From the G9 directory:

    python -B -m autoresearch.temp8.dotty_1.astra63_cycle318.run
    python -B -m autoresearch.temp8.dotty_1.astra63_cycle318.run --verify

The first command rebuilds two 64-unit controls, the two full assemblies,
the inside covers and the receipt; the second uses no optimizer. It checks
nominal placements, file hashes, the integer bounds and exterior calculation.

## A physical loop before any filling

Use axes (u,v) rotated by −atan(1/9) from the box axes. Thus
(x,y)=(9u+v,9v−u)/sqrt(82) relative to the center. For i=0..15 put one
unit parallel to these axes at

    (−7.5+i−d, −8.5+S_i)
    S = [0,0,.5,.5,1,1,1,1,1.5,1.5,1.5,1.5,1.5,1,1,1].

Take its three quarter-turn images. Consecutive steps within the arm have
first coordinate 1 and transverse slips 0, +.5, or −.5. The three inward
half-steps and one outward half-step give exactly one rank of net transverse
motion. The back-step was included to keep the opposite end clear.
At d=0 the extrapolated next center at (8.5,−7.5) is **the first center
of the next arm**, not another square. A full face closes each turn.
The cycle has 4×16=64 distinct units, 60 same-arm edge contacts, four
inter-arm full edges and four additional inter-arm point contacts. Its
span is 162/sqrt(82)=17.88990722412514 before parser padding.

Control: keep the inventory, shape, bearings, work box and registration
budget, retreat each strip by d=1/32 along its own first axis. At **each**
turn the last-to-next step becomes (1+d,−d) instead of (1,0): a normal
gap d and transverse error −d. No inter-arm contacts remain. Another four
end tiles would double-count the shared boundary budget. The maximum span
is now (162+18d)/sqrt(82)=17.95202495754224. Both motifs are physically
inside the same C=17.991992.

## Paying the rest of the box

| Nominal chart | Ring | Interior | Exterior | Hard total | Missing |
|---|---:|---:|---:|---:|---:|
| Closed | 64 | 186 | 36 | 286 | 32 |
| Disconnected | 64 | 177 | 36 | 277 | 41 |

The closed cavity has area 194 by connected empty half-cells. Even
granting perfect area filling inside, 318 requires 60 exterior units.
The wall registration returns only nine per arm. The outer debt is thus
24; another eight are lost fitting actual parallel units in the cavity.

**Where the nine came from.** In the saved closed witness the disconnected
shift collides with exactly three interior seats per arm. In the first
arm these are (−6.5,−7.5), (−4.5,−7), (−.5,−6.5), against steps 2,4,8.
Each used to be separated by exactly one longitudinal pitch while offset
by .5 transversely. All three are cut by moving the arm back. Simply
dropping the twelve conflicts would leave 174 inside. Retiling gets to 177
but cannot recover the other nine. The critical change is where the
inward ledges land, not the area of the corner cracks.

### Why the interior comparison is not a sampling artifact

The inside rule permits any unit parallel to (u,v), with center anywhere
in [−7.5,7.5]^2 in that frame. The construction packs 2×2 half-cell tiles
inside the closed silhouette, discarding conflicts with the selected
arm positions before the integer solve. The **upper** check does not
require that restricted grid or even that silhouette.

For any continuously positioned feasible set, choose one true signed
separating direction for each pair and each carrier obstacle. In each
coordinate the requirements now consist of lower and upper anchors and
differences of at least one, in a directed graph without positive cycles.
Set every coordinate to its longest path from a lower anchor, using the
chart minimum or a carrier coordinate plus one. This can only decrease each
coordinate, preserves the chosen separations and respects the old upper
anchors. Thus an equal-count set exists using coordinates k/2, k/2+d or
k/2−d for integer k. This yields 709 legal centers for d=0, 5,965 for
d=1/32. The enlarged set ignores exterior posts and the world walls, so
can only overestimate the true capacity.

Partition the interior frame by every possible candidate edge. Positive
weights on open elementary cells cost at least 10,000,000 per candidate,
and disjoint squares cannot share an open cell. The saved covers have
total weights 1,860,000,372 and 1,770,001,220. Integer division gives
186 and 177 exactly as attained. The optimizer proposes weights; every
column is checked in integer arithmetic. For 0<d<1/4 the order and
coincidences among k/2+sigma*d, sigma in {−1,0,1}, cannot change. The same
177 upper certificate applies to the **nominal inner chart** for this
entire interval, even as the arm retreat tends to zero from above. This
does not assert that every retreat fits the world box.

### Exterior registration and wall interval

Every exterior post is upright and flush to a wall. Center the bottom
strip at y=.5−C/2 with x=−6 and x=−4.25+j, j=0..7, and use its C4 images.
For a post displacement (X,Y) relative to a carrier, overlap requires
|X|, |Y|, |cX−sY|, |sX+cY| all strictly below (1+c+s)/2 with c=9/sqrt(82),
s=1/sqrt(82). Intersect these inequalities over the entire range of
bottom-wall heights from the motif's minimum feasible box up to side 18.
They are affine in Y, so testing both endpoints suffices. Shrink the
forbidden intervals by 1e-9 and merge. The remaining possible x intervals
have lengths at most .955039 and 7.998116 closed, or .986481 and 7.999855
disconnected. Unit pitch permits at most 1+8 per wall for either. This
floating-point guarded calculation is independent of the interior solve.
Other exterior bearings or off-wall rails are outside this bound.

### Verification and scope

Nominal touching arrangements are represented by the analytic schedule
and receipt's inner center integers divided by two. For saved CSVs expand
centers by 1.0000002 about the box's lower-left and add 1e-6 to both
coordinates without altering any square's side. This replaces exact
contacts by strict clearance. Both full assemblies have measured side
17.9919953983984. All 40,755 / 38,226 pairs and walls and four pinned v20
reader paths pass, as do the two 64-unit controls. Neither S13 donor,
n307 or n308, is read. The new motif is already more than 20 units behind
those scalar reference inventories and cannot meet n318 in the stated
template. No claim about unrestricted packings follows.

