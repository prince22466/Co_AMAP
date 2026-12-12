# Dense, exact nonconvex polyform exchange in a protected pocket

**Actual +1 local unit, not an S13 gain.** A synthetic internal 4×4
pocket contains the same five protected posts. Two unchanged rigid
nonconvex polyforms pack at most 14 including the posts, even when
allowed all continuous translations in the declared bearing portfolio
and an independently rotated extra unit. Coordinately recutting both
modules packs 15, the unrestricted area-optimal count for these fixed
posts. Nothing touches an exposed enclosing wall; the retained outer
upright collar remains unchanged.

## Why the finite rectangle-translation test is exact

Use grid-aligned nonconvex polyforms composed of fixed offsets of
whole unit cells. Allow their quarter-turn/reflection forms and all
real translations simultaneously. For one feasible branch of pairwise
nonpenetration, select one signed separating face for every pair of
component squares across different modules and protected posts.
The translations then satisfy two independent systems of integer
difference constraints, except for individual bounds anchored to
the world wall or a protected post phase. In a vertex of either
compact system, every component of the tight difference graph must
touch an anchor: otherwise that component can jointly drift, violating
extremality. Each coordinate is therefore an anchor phase plus an
integer. The complete finite residue atlas is exact for this
continuous-translation problem, not an assumption that all motion
happens on the grid. If a fixed orientation tuple has only one
feasible residue pose, every branch polytope must be that one point
(all its vertices come from the atlas).

The bounded geometric menu is a 4×4 pocket, five fixed upright posts,
and a single row containing one to three half-shifted posts. Other
posts are on ordinary cells. Old shapes are selected nonconvex
tetrominoes and the complete nonconvex pentomino family; the recut
can carry 10 true units in a matched 5+5 or 6+4 connected pair. This
uses no stand-alone append in either recut module, and the gate is
15 material units including posts (at most one unit of empty area).

Of 4,147 protected footprints, 9,835 footprint/old-form cases admit the
old pair. In 9,759 of these an extra upright already fits, so they
are not counted as recut gains. In all 76 remaining cases, each
fixed orientation tuple has a unique residue registration, and the
free row strips after registering the old modules are all narrower
than one. Thus even a genuinely rotated separate entrant is impossible:
its central horizontal chord is at least one, or use an arbitrarily
nearby slice if its center falls exactly on a row boundary. The
one-module recut with the other module's form retained did not close
any of the 76 deficits, even allowing that unchanged module to move.
The simultaneous 5+5 / 6+4 recut closes 30 of the 76.

## Exact transfer stencil

Use aperture coordinates on [0,4]², up to D4 or rigid placement in a
matching local frame. Ordinary post centers stay at
(0.5,2.5), (0.5,3.5), (1.5,2.5), (2.5,2.5).
The fifth post is at (1.5+α,1.5), with **any 0<α<1**.

* Old L4 centers: (1.5,3.5), (2.5,3.5), (3.5,2.5), (3.5,3.5).
  Old U5 centers: (0.5+α,0.5), (1.5+α,0.5), (2.5+α,0.5),
  (0.5+α,1.5), (2.5+α,1.5).
* Recut L5 centers: all four ordinary centers of the bottom row plus
  (0.5,1.5). Recut V5 centers: x=3.5 at y=1.5,2.5,3.5,
  plus (1.5,3.5), (2.5,3.5).

The old arrangement leaves two slits of widths α and 1−α in each of
the bottom two rows. The new arrangement leaves those slits in just
one row. This is a true +1 by redistributing fractional residue,
not by taking slack from a different pocket or wall. Varying α
merely shifts the fifth post and the old U5 horizontally. The new
modules, four other posts, and collar do not move. Membership and
overlap inequalities in the residue atlas compare integer ± α
differences with integers; the truth of every comparison is constant
throughout the open interval. Thus uniqueness of the selected old
pose extends to the full interval (the audit also tests 5 fractions).
This is not a tolerance for independent vertical motion or arbitrary
changes of angle/outer geometry.

The unobstructed pocket area is 16. A complete equality tiling
would force all unit edges parallel to its sides: any different
orientation class has a finite positive-area union with an oblique
boundary segment that cannot be covered from outside by any other
bearing along positive length, and cannot lie on the orthogonal
enclosure. All axis tiles in such an exact tiling must then start at
integer edge coordinates by tracing generic horizontal and vertical
slices as partitions into length-one intervals. The protected shifted
post precludes this. Therefore 15 is a genuine unrestricted optimum
for the fixed pocket geometry, even though old rigid-module rotations
were restricted to the specified portfolio.

## Verification and optional exact-pattern use

The two padded pinned-v20 controls verify 34 → 35 at **the same measured
side 6.0000015**, with all four parser/resave routes. The 25 protected
post and ring rows are exactly identical between files. No exposed
outer wall changes. Formula controls are not count reservations,
and nothing here asserts a new S13 width or Kaggle score.

`transfer.py::correspondence(rows, origin=..., alpha=..., bearing=...,
spacing=..., reflected=..., require_collar=...)` is a pure check on an
explicitly supplied aperture in arbitrary input poses. It identifies
the 5 posts, the 9 old units and optionally the same 20 ring units,
then checks proposed actual unit squares against every unchanged
nearby input square and strictly inside the original global extrema.
It returns removed indices and added poses without changing the
input, scanning the archive, or doing any fit. Identification
tolerance never substitutes snapped values for unchanged real poses.
A positive match still needs the ordinary pinned full-release gate.
In the guarded fixture it reproduces the saved candidate exactly,
with SAT separation margin around 3e−7; a wrong origin is rejected.
Raw exact contacts require zero or one-sided compatible motions;
the numerical guard used to save the fixtures is not an allowance
for broad off-stencil displacement.

From the G9 project root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.
d=autoresearch/temp8/dotty_1/ultra_polyform
M=autoresearch.temp8.dotty_1.ultra_polyform
python -m "$M.exchange" "$d"
python -m "$M.audit" "$d"
```

Parent independently reproduced both receipts and both physical control CSVs byte-for-byte. Unpack `polyform-evidence.tar.gz` into `autoresearch/temp8` for archived controls and receipts.
