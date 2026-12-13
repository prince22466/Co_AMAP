# n101 at 10.530533906: whole-corner replacement

This takes whole squares out of at least two corners of the saturated
5-by-5 nominal 45° core. It is not a rigid diamond translation, a
two-rectangle bend, or a local pose optimizer. No candidate was created
or anything submitted.

A mask writes 0, 1 or 3 at each corner in cyclic order: intact; delete the
vertex unit tile; delete it and its two edge-neighbor units. The remainder
is a fixed-internal-spacing **nonrectangular clipped backbone**, with a
common translation independently in [-.025,.025] along both world axes
and a common spin of at most .06°. The other inventory is exactly 76
uprights and as many whole mobile replacement tiles as removed
(2 to 12). The 18 masks are representatives of all such masks modulo
the symmetry of the square. Four masks --- two opposite or adjacent
one-cell tips, three one-cell tips, and four one-cell tips --- are fully
closed throughout the backbone-pose box regardless of **all** mobile
positions or bearings. No bound on the total number of oblique tiles in
an unrestricted n101 layout follows.

## Continuous, independently checked pruning

For a common-pose region, all actual backbone tiles contain smaller
nominal diamonds, obtained by subtracting a translation/spin Hausdorff
bound from their half support. For every chosen vertical/horizontal
family of ten interior strikes the maximum gap, including wall gaps, is
strictly less than one. Each upright must own a distinct intersection
marker. The fixed inner diamonds carve a strike into open compartments;
each can accommodate at most the floor of its length many upright
chords. A bipartite capacitated flow over the allowed marker arcs bounds
the number of uprights. Marker center envelopes additionally come from
intersecting the half-unit marker box with the two chord compartments
shrunk by half a unit. A marker can be blocked if each quadrant of this
envelope is inside the upright collision C-space of some inner diamond.
Both conditions are necessary, never actual seat constructions.

Audit regenerates the geometry with rational conservative diamond
radii (rational bounds on 1/sqrt(2), rotation and numerical padding),
verifies the strike-gap property, rebuilds exact integer min-cuts, and
checks cover of the continuous backbone translation square. It
independently certifies 114 closed leaves: 6 at cap 73, 51 at cap 74,
57 at cap 75. Four whole masks closed, 515 leaves across the remaining
14 masks not closed by this stage. The pinned owned n101 at
10.535535097874506 (tiny padded control, not an improvement) passes all
four parse paths and the physical limits.

## Further optimistic mixed-role diagnostic

The secondary finite model covers **independent** mobile tile centers
within world max-norm .56 of any removed site, allowing unrestricted
bearings mod 90°, arbitrary re-registration between those sites, and
the same backbone motion. Each continuous pose box contributes a
guaranteed inner square. Summed chords yield a necessary unit-upright
capacity constraint (mobile terms rounded down and available lengths up
at 4096 subdivisions of the unit); center-window cliques use the unit
inscribed disks. A marker that is necessarily blocked by a selected
mobile pose box cannot be used. This model deliberately ignores many
compatibility conditions. A feasible relaxed assignment is not a
physical packing, and a budget result is unresolved.

**Exclude all default-presolve statuses from pruning.** At a wider
owned-control side, one frozen integer matrix has an explicit feasible
integer vector even though the local SciPy-bundled HiGHS 1.8.0 returned
infeasible when presolve was enabled. The standalone replay checks the
assignment against *all* integral rows and bounds; it needs no source
packing. This is a discrepancy on this matrix/solver setup, not a claim
about other instances/versions. Retain only the rational Hall closures
as proved; the production-side guarded numerical diagnostic disables
presolve. All 18 mixed-role calls reached their 2.5 s limit, so no
extra mixed-role pruning was retained.

## Replay

From the G9 project root, with one numerical thread per library. Unpack both `n101-first-receipts.tar.gz` and `n101-final-receipts.tar.gz` into `autoresearch/temp8` for the archived assets:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.
d=autoresearch/temp8/dotty_1/ultra_101_tips
M=autoresearch.temp8.dotty_1.ultra_101_tips
python -m "$M.tips" "$d/replay"
python -m "$M.audit" "$d/replay/report.json"
python -m "$M.positive" --reproduce-presolve-defect --matrix "$d/replay/planted.npz"
python -m "$M.matrix_replay" "$d/replay/planted.npz" --disp
```

The diagnostic consumes the pinned S13 and v20 notebook and the prior
n101 padded physical control `ultra_101_chambers/run/assembly_101_10.53554.csv`.
A finite non-presolve time budget can return different unresolved statuses
across machines. Integer Hall closures and the explicit positive row
check do not depend on that budget.

Parent reran the independent audit on the saved report byte-for-byte, and checked the frozen integer assignment exactly. The parent replay returned infeasible with presolve on, and found the feasible optimum with presolve off; see `matrix_parent.json`. Timed solver outputs are not used as proofs.
