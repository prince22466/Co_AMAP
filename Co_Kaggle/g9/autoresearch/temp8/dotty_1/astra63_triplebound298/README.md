# n299 → n298: matched triple release, simultaneous two-return audit

No benchmark gain. No n298 source layout, external pose, or remote worker used.
Run from Co_Kaggle/g9; uses local astra63_recoverbound298 modules and pinned owned n299
+ v20 files. No optimizer is called by the verifier.

```
python -B autoresearch/temp8/dotty_1/astra63_triplebound298/check.py /tmp/triple298.json
xz -dc autoresearch/temp8/dotty_1/astra63_triplebound298/proof.json.xz | cmp /tmp/triple298.json -
```

Discovery, if desired: `python -B autoresearch/temp8/dotty_1/astra63_triplebound298/generate.py /tmp/tree.json`.
Single worker, no random choices (seed none). Discovery via HiGHS dual simplex
10.66 process s, 114,868 KiB peak; final checker 8.72 process s, 89,620 KiB
peak. Discovery variations cannot affect the committed certificate's validity.
A session limit of 240 process seconds includes exploratory tests; no scale-up.
Certificate SHA256 740b892306b0e68d2a2a1e4cab1078c05d7d0116fa3fe2d3f6377ee1aee1f93e.
Proof SHA256 0bebbff6df093788e438eb8f4216b6bce83db9fc544fcf1fcd9931dda2d1a2d8.

## Paired design

Recover the preceding 33 guarded proof packets. Each fixed single or double
erasure leaves at least one such packet intact: 44,551/44,551 doubles fail at
17.7776. Among 4,410,549 triples, 35,004 hit every packet (incidence is
necessary only). All 15 of these containing #127 are used. Replace #127 with
#126, the closest among 14 other roles with the identical 33-bit involvement
vector; both are +26.77° family. Every control keeps the exact same partners.
Aperture was sent the list before fitting. IDs refer to zero-based owned S13
n299 order, box centered at zero with donor x,y decreased by 8.89681849 and
bearings reduced modulo π/2. Tests are independent: no match result is fed to
the other arm.

A triple removes three donor roles, retaining 296 individually movable
squares. A full endpoint must pay back two complete units somewhere. We use
two tests with different scopes:

* Narrow: center guards ±.120 **per coordinate**, independent spin ±.0005
  radians on 296 held roles. Neither branch can even keep all 296 at the
  material width 17.7776 or at 17.7780. No restrictions on possible new
  units are required for that conclusion.
* Broad, nonvacuously calibrated: ±.135 each coordinate, ±.015 radians,
  width through **17.793642**, and arbitrary full size/angle/center for
  both return roles (unit squares). All possible returns fall into three
  labeled pockets. No two may use one pocket, even #127. This rule leaves
  different-pocket returns possible; it is **not** a 296-host exclusion
  under the wider movement limits.

## Narrow chart: shared seam choices, not individually plausible openings

An axis used to separate i,j is one of their eight signed normals. The
imported replay.options enumerates every choice not ruled out by the motion
and projection enclosure; replay.row lower bounds any rational signed
projection of the relative displacement over all the surviving choices,
or over the exact chosen branch when one is specified. The certificate
arithmetic and bound derivation are in the prior recovery packet. At
each split the checker requires a complete list of possible signed axes;
a single feasible axis is enough in geometry, so **all** must fail.
For each leaf, nonnegative integer weights multiply necessary inequalities;
their residual coefficients are paid by the full motion box on each role.
The strictly positive remainder divided by half the wall price gives
the declared increment from 17.7776, rounded down to picounits.

Discovery uses identical per-triple limits, LP discrepancy ordering,
same priority list and depth bound 13 for both arms. Branch repricing
uses additional pairs (259,261), (22,38) and (201,212) outside the
previous seven. After deleting unnecessary splits the exact trees are
at most six deep: 87 leaves #127 vs 83 #126. These are counts of proof
branches, not successful candidate fits. Arm-wise minimum lower bounds
are 17.778999081366 and 17.779378441851, respectively. Their difference
does not measure comparative optimum quality. The 30 packet unions
incidentally refute 864 of the old list by disjointness of touched labels.

### Reusable filter: join conditional witnesses, not packet unions

The label union loses information: e.g. deleting a role used only on
face A of one fork doesn't invalidate its proof on face B. For each
potential erased triple keep every leaf not charging a removed role
(every dual row endpoint counts). A leaf is a forbidden partial truth
assignment: its weighted contradiction applies whenever each of its
explicit conditional pairs uses the selected separating face. Forget
path pivots whose selected pair has no row at that leaf, since no
inequality depends on them. If a pair actually has two true separators,
one can be picked arbitrarily and consistently throughout. If a removed
endpoint makes the pair absent, its bit can be set arbitrarily because
none of the retained witnesses can depend on that pair.

Therefore OR all forbidden assignments as bitsets over the common
pivot table. A full bitset excludes the triple. Uncovered assignments
are an optimistic relaxation, not proof of feasibility. This performs
no new fit or LP search on any extra triple.

| Leaves | Binary pairs | Assignments | Excluded, among the same 35,004 |
|---|---:|---:|---:|
| old 72 | 7 | 128 | 8,477 |
| new 170 | 8 | 256 | 1,056 |
| combined 242 (135 distinct predicates with support) | 10 | 1,024 | 9,362 |

253 excluded triples are common to old and new; 82 close **only** after
combining conditional leaves across generations. The combined result
leaves 25,642 undecided in this test. Only the new individual leaves
are all certified through 17.7780. The baseline incidence universe
itself and any use of old leaves are for 17.7776 only.

For comparison only, checker copies the 54-role list from the sibling
astra63_triple298/receipt.json, guards/.0005/check/active, SHA256
86ec69233accc4aa470c730a6f0ad9c74bef50fffe29d1ffd2d27e8966872b13.
This is an incidence comparison, **conditional on the independent sibling
proof**, not its independent re-verification. Of that tape's 18,311
and our 9,362, the union excludes 21,960 at 17.7776; 3,649 additions
and **13,044 undecided**, not proof for all triples. To extract those
as a prospective next set after verifying both packets, use Python from
temp8 with PYTHONPATH=dotty_1/astra63_triplebound298:

```python
from check import *
B,U=selected()
summary,blocked=joint(U,'all')
active=set(json.load(open('dotty_1/astra63_triple298/receipt.json'))['guards']['.0005']['check']['active'])
remaining=sorted(t for t in U if t not in blocked and not active.isdisjoint(t))
assert len(remaining)==13044
assert hashlib.sha256(json.dumps(remaining,separators=(',',':')).encode()).hexdigest()==summary['if_other54']['remaining_sha']
```

## Broad chart: independent simultaneous pair admission

This search allows the whole center domain. We do not assume retained
separators are fixed, return near old sites, or ignore overlap across
the released pair. The enlarged bound uses its own ±.135/.015 normals.
Integer details for occupancy.py (world scale M=1,000,000):

1. A true signed normal at the rotated angle implies
   n·d ≥ h − .015(|n⊥·D| + .270 ||n||₁) − n·D
   for nominal normal n, nominal relative vector D and relative
   displacement d. Here h lower bounds required projection using the
   folded relative angle minus both spin allowances, truncated at zero.
   This follows by separating the rotating normal's sine and cosine;
   the numerator is positive for these nearby pairs so division by
   cosine cannot weaken it. Outward-rounded normal error ≤2/M per
   component times at most .270 relative motion in both coordinates
   costs at most 8×135000 in the scaled dot product. For up to 20
   simultaneous tightening rounds, project each possible such
   half-plane onto each individual coordinate using the other three
   bounds, take the hull over disjunctive choices, then intersect over
   neighbors and walls. Dropping far pairs is only a relaxation.
2. Free-center square starts with radius 8.404992, safely enclosing
   17.793642/2 − .5. Nine bisections on both axes. Discard a cell by
   radius-.5 disk overlap, or disk overlap against an inscribed
   nominal square for a retained role. Its half-size .4925 is safe
   because (1−.015)(1+.015)<1. Squared distance to that convex square
   is convex, hence bounded above by its maximum on the four corners
   of the relative displacement rectangle. Only compute close-range
   tests with coordinate magnitudes ≤1.8: projection error ≤7.2/M
   before integer flooring. We use .492480 so distance rounds outward.
3. Assign surviving cells to the nearest removed-site label by cell
   center (a partition, not a closeness assumption). If two cells in
   a pocket cannot exceed a center separation of one, use the disk
   test, retaining equality. All but #127 close by strict diameter.
   #126's largest certified diameter bound is .794101. The analogous
   #127 disk cover has diameter bound 1.132110. After independent
   square/neighbor projection pruning, 5,786 same-pocket #127 cell
   pairs across 15 triples still exceed or meet the separation test.
   These are potential pairs, not literal physical dual occupancy.
4. For m=64 angular buckets modulo π/2, angular error ≤π/(4m).
   Each free square contains a bucket-aligned square of half-size
   .5−ceil(394000/m)/M; compare 1/(1+π/(4m)). Use retained
   .492490 inner half-size. For each bucket keep all cells whose
   worst-case x/y projection allows at least one of the four true
   signed-axis absolute separations against every retained neighbor.
   Test the remaining two bucket sets **jointly** against each other.
   Cross-normal absolute dot plus absolute determinant costs ≤16/M
   plus negligible second-order terms; round down by another 20/M.
   Relative direction projections have 7.2/M error, rounded up by
   10/M. All scaled products in these tests fit signed 64 bits.
   No one of the 5,786 cell pairs passes. Three at-most-one pockets
   mean two different paid pockets are obligatory, not guaranteed.

Positive payments: at wider width, drop #63, retain #126 or #127 as a
free return and translate free #296 by +.15 or +.30 in y *before*
1.0000002 dilation of every center. Both legal outputs, each using 298
full squares, pass all 44,253 pairs, all walls, and decimal/Python repr/
pandas default/pandas round-trip v20 routes at 17.793640350470519.
This tests genuine free re-entry outside the held tube. Instead use
the two versions of #296 on that identical 296-host: they each fit
alone but overlap with signed SAT gap < −.8499. Thus neither two
individually legal returns nor the large #127 chamber is sufficient.
No claim outside these tested inventory, width and motion sets.


Large JSON evidence is stored with .xz suffix; the replay checks the original decompressed bytes.
