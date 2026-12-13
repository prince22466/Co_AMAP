# n84: one and two arbitrary-bearing role replacements

**At least three changed upright roles are necessary in the audited old
band motion tube. No new layout or score offer.** This does not claim
that three roles suffice, or rule out fewer after a larger deformation
or change to the original 37 tilted roles.

## Material scope

Conditional on side **9.692934799**, retain the old 37 tilted pieces as
in the audited co-moving three-column family `ultra_84_tracking`. The
common translation is in [−.012,.045]² relative to the target-centered
donor, each original tilted piece can independently jitter by .0004 in
x/y and .05° in angle, and the designated three contact-connected
columns can **simultaneously and independently** slide by ±.045
tangentially. Old-piece nonoverlap is not assumed in the capacity
upper, making it more permissive. For a test with one or two new roles
the other 46 or 45 pieces may be any continuously placed **upright**
squares. The new roles themselves have completely unrestricted bearing
and center within the physical walls, not an angle catalogue.

The previously audited chart cover already rules seven leaves out:
even when one ignores both new pieces' physical occupancy, their
upright cap is at most 44. The two remaining charts are intersected
with a **necessary actual-wall condition** from the old pieces' most
favorable supports (computed at the two variation endpoints, since
support is concave in that angular sector). In particular the
un-slippable bottom tilted tile makes common y displacement at least
about .0019192068. This shrinks the old chart rather than taking any
old degrees of freedom away that could physically fit.

## Mixed-role proof

Cover all possible newcomer centers on these two charts by closed
rectangles; start at at most .16 side, and bisect both coordinates
twice when needed. This is a conservative continuous cover, not a
sampled pose feasibility claim. Each new unit contains its radius-1/2
incircle at *every* bearing. A full center box is impossible if its
every corner is closer than .5 to the same guaranteed old inner
rectangle (distance to a convex rectangle is convex). A pair of
new center boxes is impossible if their farthest center separation
is strictly less than 1. Both tests work at arbitrary bearings.

An entrant also spends real chord capacity. For a vertical strike x,
let D be its maximum horizontal distance to a candidate center box
and [a,b] the box's vertical bounds. Every entrant incircle contains
the chord packet [b−sqrt(r²−D²), a+sqrt(r²−D²)] when this interval is
nonempty (with conservative inward guards and r < 1/2). Use the
analogous horizontal packets. These guaranteed occupied intervals
can split a physical old chord compartment and reduce its floor
budget for ordinary uprights. Use both same-side and far-wall
co-moving stripe phase choices. For pairs, each old compartment's
forced debit is at least the maximum of the two individual debits,
not their sum; disjoint compartments do add. Representing those
prefix losses as integer bitsets lets their union give a valid paired
debit. Recheck actual merged chord packets if this cheap bound does
not close. The final bipartite flow restricts each split component
**and its original parent compartment**; count capacity via a cut,
not a floating-point integer solver's status.

## Results and independent replay

Primary cover enumerates **6,512 final center leaves** across the two
nontrivial charts. Every admissible leaf is capped at ≤45 uprights,
so one newcomer cannot allow 46. Only 181 boxes are eligible for
the two-new-role test, all in one chart. Among **16,471** unordered
box pairs (including a box paired with itself), the primary replay
closes 3,481 by overlapping incircles, 8,305 by union debit, 1,728
by explicit merged chords, and 2,957 by integer Hall cuts. No pair is
left unresolved. These are geometric upper tests, not optimized
neighbor placements.

The independent replay recomputes supporting distances, old-wall
necessity, every co-moving chord from Decimal geometry, all center
box coverage and paired cut capacities. A second independently
validated integer cut is checked against its actual crossing arc
capacity. Primary geometry has explicit inward guards; replay may
be tighter at a counting breakpoint, but must still fully close
both roles to certify this result.

Positive control is the team's padded, physically legal n84 at
side 9.697936973498626, with all four parser/resave routes verified.
The same physical layout is correctly recognized when one and two
of its actual unit tiles are relabeled as arbitrary-bearing roles;
the accompanying known upright counts 46 and 45 are not falsely
excluded. Those labels use their real poses, not a new improvement.

Only the original owned n84 coordinates and previously verified
support tube are used. No pose fitting, other-n work, or upload.

From the G9 project root, after unpacking both n84 evidence archives into `autoresearch/temp8`:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.
d=autoresearch/temp8/dotty_1/ultra_84_roles
M=autoresearch.temp8.dotty_1.ultra_84_roles
python -m "$M.roles" "$d"
python -m "$M.audit" "$d"
```

The two files use the existing audited `ultra_84_tracking` source
ledger and actual n84 control, explicitly pinned by hashes in the
receipt.

Independent parent replay recomputed the Decimal/flow audit from the saved cover byte-for-byte.
