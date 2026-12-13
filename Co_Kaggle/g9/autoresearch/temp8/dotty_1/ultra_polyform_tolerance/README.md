# Tolerant polyform recut: bounded center-motion gate

**Constructive extension, not an owned-layout or score gain.** These
fixtures perturb the protected-area pocket independently in x and y,
move its old centers and posts, and tilt nearby immovable squares.
They are not exact-alpha instances of the earlier stencil. The exact
stencil checker rejects all five actually legal predecessor fixtures;
the safe inequality recut below produces four real additions without
using any exposed wall or displacing held material. No S13 layouts were
scanned, reserved or fitted.

## Candidate gate and exact displacement

Given a caller-supplied local frame, the nine identified old squares,
five near-matching posts, and the unchanged local/outer material, the
replacement keeps the old nominal recut structure but treats the ten
new upright centers as individual variables. Predeclare **0.040** in
local L-infinity distance for all three checks:

1. Old donor centers and held-post centers must match their respective
   rough phase stencil to within this motion budget. Other held tiles
   need not match a stencil; use their actual oriented supports.
2. The 10 replacement centers must lie within the same budget of their
   reference recut centers, and all their actual unit tiles remain
   inside the predecessor's original extents.
3. Before calling the +1 a recut recovery, independently rule out
   appending one unit of **any bearing** to the old arrangement while
   retaining the enclosing side. Then verify all 25 protected rows
   unchanged, 9 removed, 10 added, and all physical parser routes.

For known protected support geometry, `robust_recut` is a pure
fixed-branch predicate. It takes actual protected poses, a bounding
box, and the new nominal centers; it does not search for a motif in
any file. Choose each signed separating axis from the dominant
reference offset. The two coordinate systems reduce to directed
unit+guard separation inequalities, plus individual intervals from
the held squares' **projected support**, walls and preserved extents.
A tilted held tile contributes its actual support in the new axes,
not a fictitious upright unit of equal width.

For a longest forced chain of width `d_ij` from item i to item j,
write individual bounds Lᵢ,Uᵢ, and reference centers cᵢ. We must have
Lᵢ+d_ij ≤ Uⱼ; the required coordinate radius r is at least the maximum
of

```
cᵢ + d_ij − Uⱼ
Lᵢ + d_ij − cⱼ
(cᵢ + d_ij − cⱼ) / 2
0
```

over all ordered reachable pairs. This is also sufficient: propagate
all lower bounds max(Lᵢ,cᵢ−r) along their longest paths and choose the
resulting earliest coordinates. No iterative fit, and the exact
radius is certified by an attained forcing path. This optimizes
translations only for the chosen safe face branches. Infeasibility
of that graph alone does not reject another branch or another topology.

## Old no-append and the independent narrowed check

If the predecessor bbox limits are lo, hi and its enclosing-square
side is L, any same-side append lies in the generous envelope
`[hi−L, lo+L]` in each coordinate. This includes extensions along
the old shorter axis, not only appends inside the former bbox.
For each horizontal strike with every free connected interval at
most g, any proposed center less than D from it is impossible if
`g²+4D²<1`: the inscribed 1/2-radius disk already has a longer chord.
Exact rational free intervals at the registered strikes give a
complete covering of the possible center-y strip in all five
valid predecessors. The proof does not depend on appended bearing.

The valid narrowed variant has a shared strand through all four
intended bottom-row centers. Within the .040 movement allowance
their four inscribed disks need at least 3.984 horizontal units
even at arbitrary new bearings, but the only protected-free connected
interval containing all the nominal center ranges has length
3.9194666667. That negative result is independent of the selected
separating-face graph.

## Verified controls and scope

Eight frozen generator settings: three yield invalid predecessors
and are excluded rather than called negative. Five are legal. Four
meet every precondition and physically recut 34 → 35 with the same
enclosing side, its extrema unchanged. Every pair retains 25 actual
protected pose rows exactly. The motion numbers below are conditional
optima over the specified branches, not measured S13 clearances.

| Fixture | New motion | Maximum held bearing | Same pinned side, old → new |
| --- | ---: | ---: | ---: |
| 0 | 0.010059 | 0.409° | 6.0586 |
| 2 | 0.008684 | 0.458° | 6.0541959920 |
| 4 | 0.015225 | 0.637° | 6.0905700404 |
| 5 | 0.011849 | 0.790° | 6.1048363444 |

All four have five genuinely non-axis held units. None is an exact
match for the old geometric stencil. A separate rational support
implementation checks 1,514 no-append slices, each active displacement
certificate, the narrowed result, and all four parser/resave routes
on each old/new pair. Real source dimensions and tilts must be
checked on their actual poses; conservative support intervals may
reject viable alternatives. The proof and controls show graded
tolerance, not that any such S13 pocket exists, nor a new score
or active count.

## Replay

From the G9 project root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.
d=autoresearch/temp8/dotty_1/ultra_polyform_tolerance
M=autoresearch.temp8.dotty_1.ultra_polyform_tolerance
python -m "$M.tolerance" "$d"
python -m "$M.audit" "$d"
```

Final fixture files are `controls/{0,2,4,5}/{unchanged,recut}/*.csv`.

Parent independently reproduced both receipts and all eight final physical control CSVs byte-for-byte. Unpack `../polyform_correspondence/transfer-evidence.tar.gz` into `autoresearch/temp8` for archived controls and receipts.
