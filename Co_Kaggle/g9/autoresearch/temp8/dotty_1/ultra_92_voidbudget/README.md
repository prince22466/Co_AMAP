# n92 gate: recyclable void around owned n90/n89 material

**No score offer.** This is a true-unit geometric preflight for replacing a
specified set of donor tiles, with **continuous positions and all possible
bearings** for the replacements. The complement retains the donor positions and
bearings up to one common **translation**, not a common rotation or deformation.
Never treat a relaxed surviving clique as a packing.

## Verified gate results

**Strict first gate, n91 at side ≤10 from owned n90 at 9.9940387666** (testing
10 also covers every width strictly below 10):

- No single additional tile can be inserted without releasing donor material.
  Every one of the 90 possible single-label releases is also excluded.
  The latter can reclaim at most **0.95933872** unit of old vacant area, even
  with the whole donor frame freely translated subject to wall constraints.
- Excluded **all 4,005 arbitrary two-label releases**, including disconnected
  pairs: 3,798 by exact area, 12 by geometric grid cliques, and 195 by exact
  center-distance cliques. A separate direct triple enumerator independently
  replayed all 195 non-grid/non-area cases with zero surviving triangles.
- Excluded all **772 near-contact-connected three-label releases** (667
  area, 3 grid-clique, 94 disk-clique, 8 bearing-aware SAT-clique).
- Excluded all **2,809 near-contact-connected four-label releases** (2,266
  area, 13 grid-clique, 457 disk-clique, 70 28-bin bearing-aware SAT-clique,
  3 refined at .020 × 56 bearing bins).
- Excluded all **10,693 near-contact-connected five-label releases** (7,940
  area, 67 grid, 2,250 disk, 410 angle-aware at .040 × 28, and all 26
  remaining at .020 × 56). No node limits remain.
- The separate wider pass excludes **all 117,480 arbitrary three-label
  releases**, not merely near-contact triples. The 7,294 connected in a
  conservative 2√2 interaction graph close by 6,368 area, 160 grid,
  758 disk, and the final eight angle-aware certificates. Other triples
  reduce to already closed components of size ≤2.

The near-contact graph is explicit in the receipt: original SAT clearance
<.065 and center distance ≤1.5. Claims about connection are only for that
chosen graph; the arbitrary two-/three-label theorems do not depend on it.
For the arbitrary-three decomposition, an entrant overlapping two old
unit squares must have center within √2 of each old center, hence the
old pair is within 2√2. Compute adjacency with exact conservative center
errors. Every admissible entrant overlaps only released labels in a single
component. A replacement touching none is already excluded by the empty
release preflight. If the total count increases, some component must gain
over its own labels; for a disconnected triple that component has ≤2.
The same conservative common wall envelope is used throughout all tests.

**Stretch n92 at side ≤9.980:** for n90, an exact rational two-axis wall-depth
calculation across every common translation retains at most **74 of 90**
rigid donor labels before checking additions: at least **16** must change.
At the conditional solo benchmark 9.93152 the same necessary minimum holds.
This wall result still forces ≥16 centers outside independent ±.006 per
world coordinate at 9.980, or ±.030 at 9.93152, even allowing every tile
to rotate independently. For the smaller n89 donor (9.9497474683), target 92
is excluded after any near-contact-connected release of size ≤5: **23,353**
tested incl. no release, max recyclable old void **2.14415523** for the
needed +3. Its strict n91 route at L≤10 also closes the same 23,353 subsets
(40 of the five-label cases need a disk certificate beyond area). None
of these bounds rules out unrelated source geometries, motion of fixed
complements beyond stated guards, or untested larger/differently connected
substitutions.

**Positive and negative controls.** A planted legal eight-tile 3×3 bay with
two staggered bottom tiles has exactly one connected two-label aperture that
survives the analysis. Replacing that pair by the planted three legal bottom
tiles recovers n9. All 8 single releases and the other 15 connected pairs
close. Both planted CSVs and both original S13 donor groups pass four pinned
v20 parser routes: raw decimal, Python float strings, pandas default,
pandas round-trip (pandas_None in the receipt means the default mode).
The n9 is a calibration, not a held-out improvement or score offer.

## Why this is a capacity proof

1. Original source decimal centers are rounded outward-guarded to integer
   micro-units with ≤.501e-6 error per axis. The orientations have exact
   rational normals using t = tan(θ/2). An independent alternating
   Taylor bound confirms ≤1.001e-6 component error for each actual angle.
   Thus the rational side-.999995 inset polygons lie strictly inside their
   real tiles. Their nonoverlap is checked separately by rational SAT.
2. Every true new tile has an orientation modulo a square's 90° symmetry
   with t ∈ [−.415,.415]. Each interval's midpoint is rationalized exactly.
   If a bearing differs from the midpoint by ≤d, the side-(1−d) square
   at the midpoint lies inside the actual tile, since
   |cos Δ|+|sin Δ|≤1+|Δ|. The arc generator uses
   |dθ/dt|≤2 and an additional two micro-unit shrink.
   For every potential center cell and continuous angle bin, integer
   signed SAT over the entire box certifies the retained obstacles that
   a tile must hit. Every physical pose lies in at least one admitted
   cell/arc. An admitted cell is merely possible in that relaxation.
3. For each atlas option, conservatively shadow where any of its full unit
   square could occupy the box. Both radial and bearing-specific outer
   shadows are valid; the tighter two upper budgets may be used. Exact
   rational clipping subtracts only inner donor polygons from each box
   pixel, then rounds the remaining area outward. For a released set of
   size k, entrant material can occupy at most k area inside the old
   released tiles. All other entrant material must draw on the reachable
   old void. If k + reachable_void < required replacement count, the
   branch is impossible. The independent audit reconstructs the complete
   macro-area by a different exact polygon method.
4. Any entrant contains an open inscribed disk of radius .5. For each pair
   of admissible center boxes, if the largest possible center distance is
   strictly <1, two entrants cannot both fit there even with different
   bearings. A clique in the complementary optimistic graph is necessary.
   Refined bearing graphs require each otherwise compatible center pair
   to have at least one angular-subarc pairing that is not proven to
   overlap by exact integer SAT. Actual placements need a common coherent
   clique; degree pruning, true twin compression (identical open
   neighborhoods), and color pruning are exact, and node-limit hits
   explicitly stay open.
5. The common-translation wall envelope for count ≤5 is based on the
   sixth greatest/least donor support. The independent stretch calculation
   instead computes full 2D interval-rectangle depth for every possible
   translation. If the **inner** tile AABB can't be contained, neither
   can its original source tile. Closed wall intervals are used generously.

The two original packing plots in void_map.png visualize why gross vacant
area is not insertion capacity. In the optimistic n90 superbox the old
void upper is 10.12035415; roughly half is concentrated in four macro cells
(1.504 upper-left cap, 1.357 right mid, 1.138 left mid, 1.060 lower-left)
but dispersed as attenuated material seams. In n89 the 45° central material
is tight: the four center panels collectively contribute only ~.01655
generous void area, while almost all useful void lies at eight peripheral
seams.

## Replay

Run from the G9 project root with the shared pinned evaluator available. If the two pin
sources have different local paths, add --baseline PATH --notebook PATH;
both hashes remain hard-checked. Requirements are Python, NumPy, pandas,
SciPy, and a C++17 compiler. Only the optional diagnostic plot needs Matplotlib.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    P=/tmp/void92-primary
    Q=/tmp/void92-arbitrary2
    R=/tmp/void92-refined
    mkdir -p "$R"
    python -m autoresearch.temp8.dotty_1.ultra_92_voidbudget.voidbudget "$P" --k 5 --step 40000 --bins 28 --weight --detail --clique 4000
    python -m autoresearch.temp8.dotty_1.ultra_92_voidbudget.voidbudget "$Q" --k 5 --step 40000 --bins 28 --weight --detail --clique 4000 --allpairs --case n90 --reuse "$P"
    python -m autoresearch.temp8.dotty_1.ultra_92_voidbudget.refit_gate "$P/n90.in" "$P/receipt.json" "$P/angles34.json" --per-layer 100 --kmin 3 --kmax 4 --nodes 10000
    python -m autoresearch.temp8.dotty_1.ultra_92_voidbudget.tight "$P/n90.in" "$P/angles34.json" "$R/receipt.json" --step 20000 --bins 56
    python -m autoresearch.temp8.dotty_1.ultra_92_voidbudget.audit "$P" "$P/audit.json" --arbitrary2 "$Q/receipt.json"

Retain primary/*.in, primary/*.csv, summary.json, and the small receipts
when archiving. The bulky text atlases and executable files are **derived
scratch** and can be dropped; the commands regenerate them. No outside
coordinate data, GitHub writes, submissions, or Kaggle upload.

For the wider interaction proof, n89 strict alternative, and five-label angular pass:

    S=/tmp/void92-radial3
    T=/tmp/void92-strict89
    U=/tmp/void92-refined-k5
    mkdir -p "$U"
    python -m autoresearch.temp8.dotty_1.ultra_92_voidbudget.voidbudget "$S" --k 5 --step 40000 --bins 28 --weight --detail --clique 4000 --radial3 --case n90 --reuse "$P"
    python -m autoresearch.temp8.dotty_1.ultra_92_voidbudget.refit_gate "$P/n90.in" "$S/receipt.json" "$S/angles.json" --per-layer 1000 --kmin 3 --kmax 3 --nodes 3000
    python -m autoresearch.temp8.dotty_1.ultra_92_voidbudget.voidbudget "$T" --k 5 --step 40000 --bins 28 --weight --detail --clique 4000 --case n89 --n89-strict
    python -m autoresearch.temp8.dotty_1.ultra_92_voidbudget.refit_gate "$P/n90.in" "$P/receipt.json" "$P/angles5.json" --per-layer 500 --kmin 5 --kmax 5 --nodes 20000
    python -m autoresearch.temp8.dotty_1.ultra_92_voidbudget.tight "$P/n90.in" "$P/angles5.json" "$U/receipt.json" --step 20000 --bins 56 --layer 5
    python -m autoresearch.temp8.dotty_1.ultra_92_voidbudget.audit "$P" "$P/audit.json" --arbitrary2 "$Q/receipt.json" --wall-motion-output "$P/wall_robust.json"

Large archived JSON receipts are stored as `*.json.gz`; decompress with `gzip -dk` or regenerate the derived receipts with the commands above. Archived `audit.json` and `wall_robust.json` are uncompressed. The optional plot can be regenerated with `plot.py`.
