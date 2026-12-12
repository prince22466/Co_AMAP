# n146: release both offending tips and their pressure shoulders

**Stop: 144 real squares, not the 145 gate.** The paired move changes
seven poses. It removes two genuine clashes but produces no new unit.
Even allowing a 16-piece recut at arbitrary angles and centers, with
the other 128 units of the join held fixed, the guarded geometric upper
is 144. This is *not* an upper bound on the problem generally.

## Physical transfer

Inputs are only the saved join and rewrite from astra63_slats146,
hash checked and reloaded. Use their local, zero-based indices T (50
original tilted positions) and V (94 original upright seats).
The null counterfactual 146 of the prior checkpoint has two clashes:
T24 against the (4,7) corner and T25 against (7,3). These become
the new role switches rather than two fixed obstructions.

On the first side, advance V37 to the rewrite's upper phase and lower
the adjacent post V31 by .47; replace the original T24 by a shallow
4.6° notch unit. Its y is fixed by V37's lower support; x clears V31
using the exposed oblique separating face. At the second side the
corresponding roles are V55/V54, V61, T25. Turn the first notch around
the common off-center half-turn; use the two staggered upright phases
from the actual transfer. Real units only, no overlap objective or fit.

| Arm | Changed shoulders and tips | Count | Worst of four v20 widths |
|---|---|---:|---:|
| First only | V31, V37, T24 | 144 | 12.57878009015 |
| Second only | V61, V54, V55, T25 | 144 | 12.57878009015 |
| Both | all seven above | 144 | 12.57878009015 |

Each saved layout checks all 10,296 pairs and all wall vertices.
Minimum signed pair separation >9.99e−8. The matched frozen-post
control uses the identical 4.6° construction and other phases, but
does not lower/raise V31/V61. Its two failed pairs are T24 versus T29
and T25 versus T20, minimum separation −.021576147. This failed arm
is not a physical packing and is not included as a CSV.

## Count blocker: free sixteen, fixed 128, no angle or slat restrictions

Free both tips together with all six adjoining slat contacts and
the matched upright shoulders. Left T24,19,23,29 and V31,37,38,43;
right T25,30,26,20 and V61,55,54,49. The whole box at width
12.57878219015 is available, not only local windows. No unit retains
an identity or assigned orientation. The certificate is conservative
floating-point geometry with 1e−8 guards, not directed interval arithmetic.

1. Cover the box with center cells of side 1/40. A radius-.5 disk
   must fit. Use the cell circumradius to guard the center prefilter
   against walls and fixed polygons. Split orientations modulo π/2
   into 64 bins. A true square contains the midpoint-oriented inner
   square of side p=1/(cos δ+sin δ)−1e−8 with δ=π/(4·64).
   If a fixed unit and this proxy overlap for every center in the
   cell, the hypothesis cannot be used. For each SAT normal n add
   (|n_x|+|n_y|)/80 to the absolute projected midpoint displacement.
   Rejection needs all four guarded face tests to fail. The angular
   proxies are for necessary tests only; none is a physical entrant.
2. All 10,977 surviving cells are partitioned by *midpoint*
   x−y<.5 versus the rest (5,491 and 5,486). No cross-side
   constraint is needed for an upper. Within each set, a graph edge
   is necessary for two center cells to coexist. For a face of angle a
   in one cell, use full projection slack (|n_x|+|n_y|)/40 and the
   lowest support p(1+ρ(a−b))/2 over surviving angles b of the
   opposite cell, ρ(t)=|cos t|+|sin t|. Include the reverse face test.
   Distant pairs are kept conservatively. Any actual placement must
   be a clique, because every pair must admit a separating face.
3. Fold vertices whose open neighborhoods are contained in another's.
   This maps every original edge to an edge. Verify the lifted label
   classes *directly* on the original graph: there are nine classes
   on each side and no edge inside any class. This **only proves nine**
   at the coarse level. Nine units would require one in each class.
   Remove a cell if it lacks any neighbor in a different mandatory
   class, repeatedly. This leaves 540 and 556 center cells.
4. Test this saturation requirement again on actual center-angle
   hypotheses. Discard a hypothesis lacking *any* possible SAT partner
   in another required class. The fast support computation is independently
   checked for every discarded hypothesis by the direct four-axis test
   against **all** current hypotheses in the failing class. The two
   coarse stages remove 15,620 and 16,157 hypotheses; the least
   negative recheck gap is below −.00001398.
5. Split every surviving center cell into four and each remaining
   angular interval into three. Circular wrapping at zero is included.
   Recheck the host and the required partner tests at 1/80 and 192
   angle bins. One required class on each side empties (14 and 23
   final exclusions, least negative recheck gap below −.008434).
   Thus nine are impossible on each side. The two-sided upper is
   128+8+8=144, attained by all three saved physical transfers.

labels.json stores each coarse surviving cell as
(i*1024+j)*32+label; labels 0…8 and 9…17 denote separate sides.
bound.json includes each graph size, saturation count trace and
support audit margins. A future count gain must alter additional
seats outside these 16 or change the overall architecture.

## Replay

From `Co_Kaggle/g9`:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    D=autoresearch/temp8/dotty_1/astra63_notches146
    python -m autoresearch.temp8.dotty_1.astra63_notches146.exchange "$D"
    python -m autoresearch.temp8.dotty_1.astra63_notches146.coverage "$D"

No incumbent fit, external poses, upload, or board publication.


## Archived evidence

From `Co_Kaggle/g9`, with the pinned Submission 13 bytes at `submission_13.csv`, extract `tar -xJf autoresearch/temp8/dotty_1/check_1113/n146-reseat-evidence.tar.xz -C autoresearch/temp8`. Archive SHA-256 `09b5babc853cb11a1883334cc732f89390e1114acce448e6aaa8f2cd3b059383`. For the notch replay also extract `check_1043/n146-slats-wings-evidence.tar.xz` into the same Temp 8 directory.
