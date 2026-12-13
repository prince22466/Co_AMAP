# n73: two remote returns paid against the same shelves

**Scope.** W ≤ 8.995, centered box. Retain 23 distinct roles with the x and y
of each within d of its own S13 n71 center (#48…70, numbering from zero).
All 23 may turn through arbitrary angles independently. Nothing else is
position-registered. A “near-axis” is within 0.0001 rad of a multiple of π/2.
“Free” means an additional full unit anywhere, any orientation. All counts
are for hard disjoint interiors, **not** universal bounds for n73.

| d | Other near-axes | Free | Target | Marker choices | Reach angular test | Possible |
|---|---:|---:|---:|---:|---:|---:|
| .20 | 48 | 1 | 72 | 1 | 0 | 0 |
| .20 | 47 | 3 | 73 | 48 | 0 | 0 |
| .12 | 47 | 2 | 72 | 48 | 2 | 0 |
| .12 | 46 | 4 | 73 | 1,128 | 3 | 0 |

An n73 keeping this last center chart needs at least **five** non-near-axis
roles beyond the 23, or must break the center chart. At d=.20 the necessary
extra count is four. These are prerequisites, not sufficient conditions.
They apply at 8.980 as well. A legal n71 with two additional non-near-axes at
8.9599597007 is a positive control, not a score change. No n72 or n73 claim.

## Why non-neighbor port credits do not pay for both units

Use 64 markers indexed k=8j+i at .9998(i−3.5,j−3.5) for 0≤i,j<8.
Padded n71 assigns all 64 once. #51 and #70 own k=12,33. Move them by
(.095,−.095) and its negative and place new uprights (.01,−2.04) and
(−2.04,.01). Every marker still has exactly one owner; marker-free roles
rise from seven to nine. Yet the positions have 12 genuine SAT clashes:
five at the moved roles, seven at the new returns, with 12 distinct
neighbors. Keeping all four changed positions and deleting every conflicting
neighbor gives a hard 61. This is a fixed example, not a cap from the clashes.

The check below does not condition on this candidate. All translations and
rotations within the stated chart and all assignments of the **remaining**
marker owners are considered jointly. For d=.12, 46 paid near-axes and four
returns, all 1,128 marker omissions leave at least four coarse center boxes
before joining. That count is not feasibility. Only three omissions with
30 terminal tuples survive interval propagation and pair separation; the
angular check and further center splitting eliminate them all.

## Conservative verifier

1. An inscribed axis square of side Z=.9999 is inside every near-axis
   (.9999 × 1.0001 < 1). Its open interior contains a marker: interior
   spacings .9998 and terminal gaps .9982 are both smaller than Z.
   Different near-axes cannot claim the same marker. Assign just one to
   each, without assuming that each has a unique option.
2. Each assigned center must lie in the closed Z-box about its marker
   intersected with its Z wall limits. In replay.py, centercheck bisects
   that rectangle against the 23 center windows, each rounded outward past
   d=.20. For a given retained role its radius-.5 disk must miss the paid
   insquare. If the maximum possible disk-center to insquare distance is
   strictly less than .5, the entire sub-box fails. The maximum uses the
   farthest allowed displacement independently on each axis. These tests
   exclude 16 named markers completely; the receipt lists the cover
   node counts. Hence all assignments of 48,47,46 owners reduce to omissions
   of zero, one or two of the other 48. No labels are pinned to markers.
3. cross.cpp works in integer micro-units bounding *continuous* coordinates.
   For a pair with h paid axes, write u=hZ/2 and r=1−h/2. Their center
   separation must lie outside the open rounded box formed by half-side u
   plus a disk of radius r (insquares and in-disks). If the maximum |dy|
   is below u+r, then
   |dx| ≥ u + sqrt(r² − max(0, max|dy|−u)²);
   when r=0 this means |dx|≥u. Use integer floor with corrected square
   checks. Also apply the transposed rule. Reject only if both signs fail;
   propagate a directed inequality only when its opposite is impossible.
4. Subdivide all possible free centers, applying that propagation, to
   boxes at most .22 × .22. Diameter <1 precludes two free centers in one
   box. Keep all distinct subsets that can meet the free-pair distance
   and impose all candidates on the **same** partially narrowed center
   windows. Covered cells can overlap; allowing that does not remove any
   legal tuple. Further bisection and spin checks use only necessary tests.
   Resource/depth cutoffs over-retain, never certify rejection.
5. The quarter-turn circle is covered by 32 closed arcs, half-width π/128.
   In each, a true centered square contains an arc-center bearing square
   of half-width .5−ceil(394000/32)×10^−6: cos δ+|sin δ| ≤ 1+|δ| and
   π/8<.394. Test its wall support, all four separating axes against each
   paid insquare and nearest distances to the other in-disks. The interval
   trig routine in the pinned verifier supplies coefficients within 2
   micro-units; subtract 4 from their absolute sum for lower support.
   For |dx|,|dy|≤2.8 the projection upper adds 16 micro-units, covering
   2×2.8×2 plus truncation. Farther pairs are skipped, not rejected.
   A missing possible arc is required to reject the whole center box.
   No fixed-orientation samples stand for unsampled orientations.

## Calibration and replay

Padded n71 and a true two-return n71 (centers expanded by 1.002, #34 and
#15 tilted by ±.0015 rad) are checked directly. The latter skips marker
owners 21 and 34 and the corresponding relaxed test remains open. As an
independent marker-change control, padded n70 translated by (+.04,+.04)
changes its unmarked set (#21 replaced by #13), keeping all 64 claimed.
All five legal controls, including the 61, pass directed interval all-pair
SAT, wall checks, and four local pinned v20 readers. Width and min
slacks are in proof.json, slacks in 10^−24. Rebuild from Co_Kaggle/g9:

    D=dotty_1/astra63_crossbound73
    python -B "$D/replay.py" /tmp/crossbound73.json
    cmp /tmp/crossbound73.json "$D/proof.json"

No random seed (deterministic). One worker, native signed-overflow checks.
Reference run including compilation: 2.71 CPU seconds, peak individual RSS
65,984 KiB. No external layouts or target poses used.

